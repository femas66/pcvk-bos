import json
import sys
from pathlib import Path
import cv2
import joblib
import numpy as np
import pytest
from ml.train import discover_dataset, train_and_evaluate


def _make_synthetic_dataset(root: Path, nested: bool = False, count_per_class: int = 12) -> None:
    specs = {
        "Arabika": ((35, 65, 110), (34, 16)),
        "Liberika": ((55, 85, 130), (46, 26)),
        "Robusta": ((25, 40, 70), (22, 20)),
    }
    base = root / "train" if nested else root
    rng = np.random.default_rng(42)
    for cls_name, (color, axes) in specs.items():
        cls_dir = base / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(count_per_class):
            img = np.full((256, 256, 3), 240, dtype=np.uint8)
            jitter = rng.integers(-6, 7, size=3)
            c = tuple(int(np.clip(color[i] + jitter[i], 0, 255)) for i in range(3))
            cv2.ellipse(img, (128, 128), axes, int(idx * 10), 0, 360, c, -1)
            cv2.imwrite(str(cls_dir / f"sample_{idx}.jpg"), img)
    (root / ".DS_Store").write_bytes(b"ignored")


def test_discover_dataset_supports_flat_and_nested_splits(tmp_path: Path):
    flat_dir = tmp_path / "flat"
    _make_synthetic_dataset(flat_dir, nested=False, count_per_class=4)
    paths, labels, classes = discover_dataset(flat_dir)
    assert len(paths) == 12
    assert classes == ["arabika", "liberika", "robusta"]
    assert set(labels) == set(classes)

    nested_dir = tmp_path / "nested"
    _make_synthetic_dataset(nested_dir, nested=True, count_per_class=4)
    paths_n, _, classes_n = discover_dataset(nested_dir)
    assert len(paths_n) == 12
    assert classes_n == ["arabika", "liberika", "robusta"]


def test_train_pipeline_compares_four_svm_scenarios_and_saves_artifacts(tmp_path: Path):
    data_dir = tmp_path / "dataset"
    out_dir = tmp_path / "artifacts"
    _make_synthetic_dataset(data_dir, nested=False, count_per_class=15)

    report = train_and_evaluate(data_dir, out_dir, cv_folds=3)

    expected_scenarios = {
        "S1 (80:20 Linear)",
        "S2 (80:20 RBF)",
        "S3 (70:30 Linear)",
        "S4 (70:30 RBF)",
    }
    assert set(report["models"].keys()) == expected_scenarios
    assert report["best_model"] in expected_scenarios
    assert report["train_count"] + report["test_count"] == report["sample_count"]
    assert report["test_count"] > 0
    assert 0.0 <= report["accuracy"] <= 1.0
    assert 0.0 <= report["precision_macro"] <= 1.0
    assert 0.0 <= report["recall_macro"] <= 1.0
    assert 0.0 <= report["f1_macro"] <= 1.0
    assert 0.0 <= report["roc_auc"] <= 1.0
    assert "overfitting_gap" in report
    assert len(report["confusion_matrix"]) == 3

    expected_best = max(
        report["models"].keys(),
        key=lambda k: (
            report["models"][k]["cv_f1_macro"],
            -abs(report["models"][k]["overfitting_gap"]),
        ),
    )
    assert report["best_model"] == expected_best
    for metrics in report["models"].values():
        assert "split_ratio" in metrics
        assert "kernel" in metrics
        assert "train_f1_macro" in metrics
        assert "cv_f1_macro" in metrics
        assert "precision_macro" in metrics
        assert "recall_macro" in metrics
        assert "roc_auc" in metrics
        assert "overfitting_gap" in metrics

    model_path = out_dir / "coffee_model.joblib"
    metrics_path = out_dir / "metrics.json"
    assert model_path.exists()
    assert metrics_path.exists()

    bundle = joblib.load(model_path)
    assert bundle["classes"] == ["arabika", "liberika", "robusta"]
    assert len(bundle["feature_names"]) == 9
    probs = bundle["pipeline"].predict_proba(np.zeros((1, 9)))
    assert probs.shape == (1, 3)
    assert np.isclose(probs.sum(), 1.0)

    loaded_json = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert loaded_json["best_model"] == report["best_model"]

    forbidden = {
        "tensorflow",
        "torch",
        "keras",
        "ultralytics",
        "sklearn.neural_network",
        "skimage",
    }
    assert forbidden.isdisjoint(sys.modules.keys())

    report_repeat = train_and_evaluate(data_dir, out_dir / "repeat", cv_folds=3)
    assert report_repeat["models"] == report["models"]


def test_train_raises_on_insufficient_classes(tmp_path: Path):
    only_one = tmp_path / "single" / "arabika"
    only_one.mkdir(parents=True)
    img = np.full((128, 128, 3), 200, dtype=np.uint8)
    cv2.imwrite(str(only_one / "a.jpg"), img)
    with pytest.raises(ValueError):
        train_and_evaluate(tmp_path / "single", tmp_path / "out", cv_folds=2)


def test_train_skips_corrupt_class_without_misaligning_classes(tmp_path: Path):
    data_dir = tmp_path / "mixed"
    out_dir = tmp_path / "artifacts"
    _make_synthetic_dataset(data_dir, nested=False, count_per_class=10)
    for p in (data_dir / "Liberika").glob("*.jpg"):
        p.write_bytes(b"corrupt-image-bytes")

    report = train_and_evaluate(data_dir, out_dir, cv_folds=3)

    assert report["classes"] == ["arabika", "robusta"]
    assert len(report["confusion_matrix"]) == 2
    bundle = joblib.load(out_dir / "coffee_model.joblib")
    assert bundle["classes"] == list(bundle["pipeline"].classes_) == ["arabika", "robusta"]
    probs = bundle["pipeline"].predict_proba(np.zeros((1, 9)))
    assert probs.shape == (1, 2)
