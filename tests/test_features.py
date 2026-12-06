import cv2
import numpy as np
import pytest
from ml.features import FEATURE_NAMES, extract_features


def test_feature_names_count_and_rgb_order():
    assert FEATURE_NAMES == [
        "R_mean",
        "R_std",
        "R_skew",
        "G_mean",
        "G_std",
        "G_skew",
        "B_mean",
        "B_std",
        "B_skew",
    ]
    img = np.full((256, 256, 3), (20, 40, 210), dtype=np.uint8)
    img[100:156, 100:156] = (10, 20, 120)
    vec, summary, detected = extract_features(img)
    assert vec.shape == (9,)
    assert vec.dtype == np.float64
    assert np.all(np.isfinite(vec))
    assert detected is True
    assert summary["R_mean"] > summary["G_mean"] > summary["B_mean"]
    assert set(summary.keys()) == set(FEATURE_NAMES)


def test_extract_features_small_dark_bean_on_white_bg():
    img = np.full((640, 640, 3), 245, dtype=np.uint8)
    cv2.ellipse(img, (320, 320), (26, 14), 15, 0, 360, (35, 50, 75), -1)
    vec, summary, detected = extract_features(img)
    assert detected is True
    assert vec.shape == (9,)
    assert summary["R_skew"] < 0.0
    assert np.all(np.isfinite(vec))


def test_extract_features_light_bean_on_dark_bg():
    img = np.full((640, 640, 3), 20, dtype=np.uint8)
    cv2.ellipse(img, (300, 340), (45, 25), 0, 0, 360, (170, 185, 200), -1)
    vec, summary, detected = extract_features(img)
    assert detected is True
    assert summary["B_skew"] > 0.0
    assert np.all(np.isfinite(vec))


@pytest.mark.parametrize("fill_value", [0, 128, 255])
def test_extract_features_uniform_images_fallback(fill_value: int):
    img = np.full((256, 256, 3), fill_value, dtype=np.uint8)
    vec, _, detected = extract_features(img)
    assert detected is False
    assert vec.shape == (9,)
    assert np.allclose(vec, [fill_value, 0.0, 0.0] * 3)


def test_extract_features_low_contrast_gradient_fallback():
    rng = np.random.default_rng(7)
    grad = np.linspace(185, 200, 256, dtype=np.float32)
    base = np.broadcast_to(grad[None, :], (256, 256))
    noise = rng.normal(0.0, 2.5, size=(256, 256))
    channel = np.clip(base + noise, 0, 255).astype(np.uint8)
    img = np.stack([channel, channel, channel], axis=-1)
    vec, _, detected = extract_features(img)
    assert detected is False
    assert vec.shape == (9,)
    assert np.all(np.isfinite(vec))


def test_extract_features_rejects_empty_array():
    with pytest.raises(ValueError):
        extract_features(np.empty((0, 0, 3), dtype=np.uint8))
