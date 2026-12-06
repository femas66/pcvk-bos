import argparse
from collections import Counter
import json
from pathlib import Path
import random
import cv2
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from ml.features import FEATURE_NAMES, extract_features

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SCENARIOS = [
    ("S1 (80:20 Linear)", 0.20, "linear"),
    ("S2 (80:20 RBF)", 0.20, "rbf"),
    ("S3 (70:30 Linear)", 0.30, "linear"),
    ("S4 (70:30 RBF)", 0.30, "rbf"),
]


def discover_dataset(data_dir: Path) -> tuple[list[Path], list[str], list[str]]:
    if not data_dir.is_dir():
        raise ValueError(f"Direktori dataset tidak ditemukan: {data_dir}")

    paths: list[Path] = []
    labels: list[str] = []
    for item in sorted(data_dir.rglob("*")):
        if not item.is_file():
            continue
        rel_parts = item.relative_to(data_dir).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if item.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = item.parent.name.strip().lower()
        if not label or item.parent == data_dir:
            continue
        paths.append(item)
        labels.append(label)

    classes = sorted(set(labels))
    if len(classes) < 2:
        raise ValueError("Dataset harus memiliki minimal 2 kelas gambar.")
    return paths, labels, classes


def _extract_dataset_features(
    paths: list[Path], labels: list[str]
) -> tuple[np.ndarray, np.ndarray, int]:
    features_list: list[np.ndarray] = []
    valid_labels: list[str] = []
    object_hits = 0

    for path, label in zip(paths, labels):
        img = cv2.imread(str(path))
        if img is None:
            continue
        vec, _, detected = extract_features(img)
        features_list.append(vec)
        valid_labels.append(label)
        if detected:
            object_hits += 1

    if not features_list:
        raise ValueError("Tidak ada berkas citra valid yang dapat dibaca.")
    return np.vstack(features_list), np.array(valid_labels), object_hits


def _build_svm_search(
    kernel: str,
    cv: StratifiedKFold,
    calib_cv: int,
    random_state: int,
) -> GridSearchCV:
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        (
            "clf",
            CalibratedClassifierCV(
                SVC(kernel=kernel, class_weight="balanced", random_state=random_state),
                cv=calib_cv,
                ensemble=False,
            ),
        ),
    ])
    param_grid: dict[str, list] = {"clf__estimator__C": [0.5, 1.0, 10.0, 50.0, 100.0]}
    if kernel == "rbf":
        param_grid["clf__estimator__gamma"] = ["scale", 0.01, 0.1, 0.5]
    return GridSearchCV(pipeline, param_grid, scoring="f1_macro", cv=cv, n_jobs=-1)


def _evaluate_split(
    estimator: Pipeline, X_split: np.ndarray, y_split: np.ndarray, classes: list[str]
) -> dict:
    y_pred = estimator.predict(X_split)
    probs = estimator.predict_proba(X_split)

    acc = float(accuracy_score(y_split, y_pred))
    prec = float(precision_score(y_split, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_split, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_split, y_pred, average="macro", zero_division=0))

    if len(set(y_split.tolist())) < 2:
        auc = 0.0
    elif len(classes) == 2:
        auc = float(roc_auc_score(y_split, probs[:, 1]))
    else:
        auc = float(roc_auc_score(y_split, probs, multi_class="ovr", average="macro", labels=classes))

    cm = confusion_matrix(y_split, y_pred, labels=classes).tolist()
    cls_report = classification_report(y_split, y_pred, labels=classes, output_dict=True, zero_division=0)
    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(prec, 4),
        "recall_macro": round(rec, 4),
        "f1_macro": round(f1, 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": cm,
        "classification_report": cls_report,
    }


def train_and_evaluate(
    data_dir: Path,
    output_dir: Path,
    cv_folds: int = 5,
    random_state: int = 42,
) -> dict:
    random.seed(random_state)
    np.random.seed(random_state)

    paths, labels, _ = discover_dataset(data_dir)
    X, y, object_hits = _extract_dataset_features(paths, labels)

    counts = Counter(y.tolist())
    classes = sorted(counts.keys())
    if len(classes) < 2 or min(counts.values()) < 6:
        raise ValueError("Setiap kelas harus memiliki minimal 6 citra valid untuk split 70:30 dan CV.")

    model_results: dict[str, dict] = {}
    trained_estimators: dict[str, Pipeline] = {}

    for scenario_name, test_ratio, kernel in SCENARIOS:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_ratio, stratify=y, random_state=random_state
        )

        min_train_class = min(Counter(y_train.tolist()).values())
        effective_cv = max(2, min(cv_folds, min_train_class))
        min_fold_class = max(2, min_train_class - max(1, min_train_class // effective_cv))
        calib_cv = max(2, min(3, min_fold_class))
        cv = StratifiedKFold(n_splits=effective_cv, shuffle=True, random_state=random_state)

        search = _build_svm_search(kernel, cv, calib_cv, random_state)
        search.fit(X_train, y_train)
        estimator = search.best_estimator_

        train_eval = _evaluate_split(estimator, X_train, y_train, classes)
        test_eval = _evaluate_split(estimator, X_test, y_test, classes)
        cv_f1 = round(float(search.best_score_), 4)
        overfitting_gap = round(train_eval["f1_macro"] - cv_f1, 4)

        split_label = "80:20" if test_ratio == 0.20 else "70:30"
        kernel_label = "Linear" if kernel == "linear" else "RBF"

        trained_estimators[scenario_name] = estimator
        model_results[scenario_name] = {
            "split_ratio": split_label,
            "kernel": kernel_label,
            "train_count": int(len(y_train)),
            "test_count": int(len(y_test)),
            "accuracy": test_eval["accuracy"],
            "precision_macro": test_eval["precision_macro"],
            "recall_macro": test_eval["recall_macro"],
            "f1_macro": test_eval["f1_macro"],
            "roc_auc": test_eval["roc_auc"],
            "train_accuracy": train_eval["accuracy"],
            "train_f1_macro": train_eval["f1_macro"],
            "cv_f1_macro": cv_f1,
            "overfitting_gap": overfitting_gap,
            "best_params": search.best_params_,
            "confusion_matrix": test_eval["confusion_matrix"],
            "classification_report": test_eval["classification_report"],
        }

    # Select winning scenario strictly by CV F1-macro without using test metrics.
    best_name = max(
        model_results.keys(),
        key=lambda k: (
            model_results[k]["cv_f1_macro"],
            -abs(model_results[k]["overfitting_gap"]),
        ),
    )
    best_metrics = model_results[best_name]

    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": trained_estimators[best_name],
        "classes": classes,
        "feature_names": FEATURE_NAMES,
        "best_model_name": best_name,
    }
    joblib.dump(bundle, output_dir / "coffee_model.joblib")

    report = {
        "best_model": best_name,
        "accuracy": best_metrics["accuracy"],
        "precision_macro": best_metrics["precision_macro"],
        "recall_macro": best_metrics["recall_macro"],
        "f1_macro": best_metrics["f1_macro"],
        "roc_auc": best_metrics["roc_auc"],
        "cv_f1_macro": best_metrics["cv_f1_macro"],
        "overfitting_gap": best_metrics["overfitting_gap"],
        "classes": classes,
        "sample_count": int(len(y)),
        "train_count": best_metrics["train_count"],
        "test_count": best_metrics["test_count"],
        "contour_detection_rate": round(object_hits / float(len(y)), 4),
        "class_counts": dict(sorted(counts.items())),
        "confusion_matrix": best_metrics["confusion_matrix"],
        "classification_report": best_metrics["classification_report"],
        "models": {
            name: {
                "split_ratio": info["split_ratio"],
                "kernel": info["kernel"],
                "accuracy": info["accuracy"],
                "precision_macro": info["precision_macro"],
                "recall_macro": info["recall_macro"],
                "f1_macro": info["f1_macro"],
                "roc_auc": info["roc_auc"],
                "train_accuracy": info["train_accuracy"],
                "train_f1_macro": info["train_f1_macro"],
                "cv_f1_macro": info["cv_f1_macro"],
                "overfitting_gap": info["overfitting_gap"],
                "best_params": info["best_params"],
            }
            for name, info in model_results.items()
        },
    }
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Latih model SVM klasifikasi citra biji kopi berbasis fitur statistik RGB.")
    parser.add_argument("--data-dir", type=Path, default=Path("archive"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    report = train_and_evaluate(args.data_dir, args.output_dir)
    print(json.dumps({
        "best_model": report["best_model"],
        "accuracy": report["accuracy"],
        "precision_macro": report["precision_macro"],
        "recall_macro": report["recall_macro"],
        "f1_macro": report["f1_macro"],
        "roc_auc": report["roc_auc"],
        "cv_f1_macro": report["cv_f1_macro"],
        "overfitting_gap": report["overfitting_gap"],
        "models": report["models"],
    }, indent=2))


if __name__ == "__main__":
    main()
