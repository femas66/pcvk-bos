import argparse
from collections import Counter
import json
from pathlib import Path
import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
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


def _build_candidates(max_k: int, random_state: int) -> dict[str, tuple[Pipeline, dict]]:
    k_values = [k for k in (3, 5, 9) if k <= max_k] or [max(1, max_k)]
    return {
        "SVM": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=random_state)),
            ]),
            {"clf__C": [1.0, 10.0, 50.0], "clf__gamma": ["scale", 0.01, 0.1]},
        ),
        "RandomForest": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(class_weight="balanced", random_state=random_state)),
            ]),
            {"clf__n_estimators": [100, 200], "clf__max_depth": [None, 12, 24]},
        ),
        "KNN": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier()),
            ]),
            {"clf__n_neighbors": k_values, "clf__weights": ["uniform", "distance"]},
        ),
    }


def train_and_evaluate(
    data_dir: Path,
    output_dir: Path,
    cv_folds: int = 5,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    paths, labels, _ = discover_dataset(data_dir)
    X, y, contour_hits = _extract_dataset_features(paths, labels)

    counts = Counter(y.tolist())
    classes = sorted(counts.keys())
    if len(classes) < 2 or min(counts.values()) < 4:
        raise ValueError("Setiap kelas harus memiliki minimal 4 citra valid.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    min_train_class = min(Counter(y_train.tolist()).values())
    effective_cv = max(2, min(cv_folds, min_train_class))
    # Limit KNN k below the smallest CV training fold to avoid out-of-range neighbor queries.
    max_k = max(1, len(y_train) - (len(y_train) // effective_cv) - 1)
    cv = StratifiedKFold(n_splits=effective_cv, shuffle=True, random_state=random_state)

    model_results: dict[str, dict] = {}
    trained_estimators: dict[str, Pipeline] = {}

    for name, (pipeline, param_grid) in _build_candidates(max_k, random_state).items():
        search = GridSearchCV(pipeline, param_grid, scoring="f1_macro", cv=cv, n_jobs=-1)
        search.fit(X_train, y_train)
        estimator = search.best_estimator_
        y_pred = estimator.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred, average="macro"))
        cm = confusion_matrix(y_test, y_pred, labels=classes).tolist()
        cls_report = classification_report(y_test, y_pred, labels=classes, output_dict=True, zero_division=0)

        trained_estimators[name] = estimator
        model_results[name] = {
            "accuracy": round(acc, 4),
            "f1_macro": round(f1, 4),
            "cv_f1_macro": round(float(search.best_score_), 4),
            "best_params": search.best_params_,
            "confusion_matrix": cm,
            "classification_report": cls_report,
        }

    best_name = max(
        model_results.keys(),
        key=lambda k: (model_results[k]["f1_macro"], model_results[k]["accuracy"]),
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
        "classes": classes,
        "sample_count": int(len(y)),
        "train_count": int(len(y_train)),
        "test_count": int(len(y_test)),
        "contour_detection_rate": round(contour_hits / float(len(y)), 4),
        "class_counts": dict(sorted(counts.items())),
        "confusion_matrix": best_metrics["confusion_matrix"],
        "classification_report": best_metrics["classification_report"],
        "models": {
            name: {
                "accuracy": info["accuracy"],
                "f1_macro": info["f1_macro"],
                "cv_f1_macro": info["cv_f1_macro"],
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
        "contour_detection_rate": report["contour_detection_rate"],
        "models": report["models"],
    }, indent=2))


if __name__ == "__main__":
    main()
