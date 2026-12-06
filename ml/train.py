import argparse
from collections import Counter
import json
from pathlib import Path
import random
import cv2
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from ml.features import FEATURE_NAMES, extract_features

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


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
    contour_hits = 0

    for path, label in zip(paths, labels):
        img = cv2.imread(str(path))
        if img is None:
            continue
        vec, _, detected = extract_features(img)
        features_list.append(vec)
        valid_labels.append(label)
        if detected:
            contour_hits += 1

    if not features_list:
        raise ValueError("Tidak ada berkas citra valid yang dapat dibaca.")
    return np.vstack(features_list), np.array(valid_labels), contour_hits


def _build_candidates(max_k: int, calib_cv: int, random_state: int) -> dict[str, tuple[Pipeline, dict]]:
    k_values = [k for k in (3, 5, 9) if k <= max_k] or [max(1, max_k)]
    return {
        "SVM": (
            Pipeline([
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        SVC(kernel="rbf", class_weight="balanced", random_state=random_state),
                        cv=calib_cv,
                        ensemble=False,
                    ),
                ),
            ]),
            {"clf__estimator__C": [0.5, 1.0, 10.0, 50.0], "clf__estimator__gamma": ["scale", 0.01, 0.1]},
        ),
        "RandomForest": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(class_weight="balanced", random_state=random_state)),
            ]),
            {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [8, 14, None],
                "clf__min_samples_split": [2, 10],
                "clf__min_samples_leaf": [1, 3],
            },
        ),
        "KNN": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier()),
            ]),
            {"clf__n_neighbors": k_values, "clf__weights": ["uniform", "distance"]},
        ),
    }


def _evaluate_split(
    estimator: Pipeline, X_split: np.ndarray, y_split: np.ndarray, classes: list[str]
) -> dict:
    y_pred = estimator.predict(X_split)
    probs = estimator.predict_proba(X_split)

    acc = float(accuracy_score(y_split, y_pred))
    f1 = float(f1_score(y_split, y_pred, average="macro"))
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
        "f1_macro": round(f1, 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": cm,
        "classification_report": cls_report,
    }


def train_and_evaluate(
    data_dir: Path,
    output_dir: Path,
    cv_folds: int = 5,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> dict:
    if val_size <= 0.0 or test_size <= 0.0 or (val_size + test_size) >= 1.0:
        raise ValueError("Proporsi val_size dan test_size harus positif dan totalnya < 1.0.")

    random.seed(random_state)
    np.random.seed(random_state)

    paths, labels, _ = discover_dataset(data_dir)
    X, y, contour_hits = _extract_dataset_features(paths, labels)

    counts = Counter(y.tolist())
    classes = sorted(counts.keys())
    if len(classes) < 2 or min(counts.values()) < 7:
        raise ValueError("Setiap kelas harus memiliki minimal 7 citra valid untuk split train/val/test.")

    holdout_size = val_size + test_size
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=holdout_size, stratify=y, random_state=random_state
    )
    relative_test = test_size / holdout_size
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=relative_test, stratify=y_temp, random_state=random_state
    )

    min_train_class = min(Counter(y_train.tolist()).values())
    effective_cv = max(2, min(cv_folds, min_train_class))
    min_fold_class = max(2, min_train_class - max(1, min_train_class // effective_cv))
    calib_cv = max(2, min(3, min_fold_class))
    # Limit KNN k below the smallest CV training fold to avoid out-of-range neighbor queries.
    max_k = max(1, len(y_train) - (len(y_train) // effective_cv) - 1)
    cv = StratifiedKFold(n_splits=effective_cv, shuffle=True, random_state=random_state)

    model_results: dict[str, dict] = {}
    trained_estimators: dict[str, Pipeline] = {}

    for name, (pipeline, param_grid) in _build_candidates(max_k, calib_cv, random_state).items():
        search = GridSearchCV(pipeline, param_grid, scoring="f1_macro", cv=cv, n_jobs=-1)
        search.fit(X_train, y_train)
        estimator = search.best_estimator_

        train_eval = _evaluate_split(estimator, X_train, y_train, classes)
        val_eval = _evaluate_split(estimator, X_val, y_val, classes)
        test_eval = _evaluate_split(estimator, X_test, y_test, classes)
        overfitting_gap = round(train_eval["f1_macro"] - val_eval["f1_macro"], 4)

        trained_estimators[name] = estimator
        model_results[name] = {
            "accuracy": test_eval["accuracy"],
            "f1_macro": test_eval["f1_macro"],
            "roc_auc": test_eval["roc_auc"],
            "train_accuracy": train_eval["accuracy"],
            "train_f1_macro": train_eval["f1_macro"],
            "val_accuracy": val_eval["accuracy"],
            "val_f1_macro": val_eval["f1_macro"],
            "val_roc_auc": val_eval["roc_auc"],
            "cv_f1_macro": round(float(search.best_score_), 4),
            "overfitting_gap": overfitting_gap,
            "best_params": search.best_params_,
            "confusion_matrix": test_eval["confusion_matrix"],
            "classification_report": test_eval["classification_report"],
        }

    # Select winning model strictly on validation + CV scores, keeping test set held out.
    best_name = max(
        model_results.keys(),
        key=lambda k: (
            model_results[k]["val_f1_macro"],
            model_results[k]["val_accuracy"],
            model_results[k]["cv_f1_macro"],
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
        "f1_macro": best_metrics["f1_macro"],
        "roc_auc": best_metrics["roc_auc"],
        "val_accuracy": best_metrics["val_accuracy"],
        "val_f1_macro": best_metrics["val_f1_macro"],
        "val_roc_auc": best_metrics["val_roc_auc"],
        "overfitting_gap": best_metrics["overfitting_gap"],
        "classes": classes,
        "sample_count": int(len(y)),
        "train_count": int(len(y_train)),
        "val_count": int(len(y_val)),
        "test_count": int(len(y_test)),
        "contour_detection_rate": round(contour_hits / float(len(y)), 4),
        "class_counts": dict(sorted(counts.items())),
        "confusion_matrix": best_metrics["confusion_matrix"],
        "classification_report": best_metrics["classification_report"],
        "models": {
            name: {
                "accuracy": info["accuracy"],
                "f1_macro": info["f1_macro"],
                "roc_auc": info["roc_auc"],
                "train_accuracy": info["train_accuracy"],
                "train_f1_macro": info["train_f1_macro"],
                "val_accuracy": info["val_accuracy"],
                "val_f1_macro": info["val_f1_macro"],
                "val_roc_auc": info["val_roc_auc"],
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
    parser = argparse.ArgumentParser(description="Latih model ML klasik klasifikasi biji kopi.")
    parser.add_argument("--data-dir", type=Path, default=Path("archive"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    report = train_and_evaluate(args.data_dir, args.output_dir)
    print(json.dumps({
        "best_model": report["best_model"],
        "accuracy": report["accuracy"],
        "f1_macro": report["f1_macro"],
        "roc_auc": report["roc_auc"],
        "val_accuracy": report["val_accuracy"],
        "val_f1_macro": report["val_f1_macro"],
        "overfitting_gap": report["overfitting_gap"],
        "contour_detection_rate": report["contour_detection_rate"],
        "models": report["models"],
    }, indent=2))


if __name__ == "__main__":
    main()
