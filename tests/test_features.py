import cv2
import numpy as np
import pytest
from ml.features import FEATURE_NAMES, extract_features


def test_feature_names_count_and_shape():
    assert len(FEATURE_NAMES) == 23
    img = np.full((640, 640, 3), 240, dtype=np.uint8)
    img[290:350, 270:370] = (40, 60, 90)
    vec, summary, detected = extract_features(img)
    assert vec.shape == (23,)
    assert vec.dtype == np.float64
    assert np.all(np.isfinite(vec))
    assert detected is True
    assert set(summary.keys()) == {
        "hue_mean",
        "saturation_mean",
        "glcm_contrast",
        "glcm_homogeneity",
        "aspect_ratio",
        "circularity",
    }


def test_extract_features_small_dark_bean_on_white_bg():
    img = np.full((640, 640, 3), 245, dtype=np.uint8)
    cv2.ellipse(img, (320, 320), (26, 14), 15, 0, 360, (35, 50, 75), -1)
    vec, summary, detected = extract_features(img)
    assert detected is True
    assert summary["aspect_ratio"] > 1.3
    assert np.all(np.isfinite(vec))


def test_extract_features_light_bean_on_dark_bg():
    img = np.full((640, 640, 3), 20, dtype=np.uint8)
    cv2.ellipse(img, (300, 340), (45, 25), 0, 0, 360, (170, 185, 200), -1)
    vec, _, detected = extract_features(img)
    assert detected is True
    assert vec.shape == (23,)
    assert np.all(np.isfinite(vec))


@pytest.mark.parametrize("fill_value", [0, 128, 255])
def test_extract_features_uniform_images_fallback(fill_value: int):
    img = np.full((256, 256, 3), fill_value, dtype=np.uint8)
    vec, _, detected = extract_features(img)
    assert detected is False
    assert vec.shape == (23,)
    assert np.all(np.isfinite(vec))


def test_extract_features_rejects_empty_array():
    with pytest.raises(ValueError):
        extract_features(np.empty((0, 0, 3), dtype=np.uint8))


def test_extract_features_low_contrast_gradient_fallback():
    rng = np.random.default_rng(7)
    grad = np.linspace(185, 200, 512, dtype=np.float32)
    base = np.broadcast_to(grad[None, :], (512, 512))
    noise = rng.normal(0.0, 2.5, size=(512, 512))
    channel = np.clip(base + noise, 0, 255).astype(np.uint8)
    img = np.stack([channel, channel, channel], axis=-1)
    vec, _, detected = extract_features(img)
    assert detected is False
    assert vec.shape == (23,)
    assert np.all(np.isfinite(vec))


def test_extract_features_off_center_small_bean():
    img = np.full((640, 640, 3), 245, dtype=np.uint8)
    cv2.ellipse(img, (95, 110), (24, 15), 20, 0, 360, (35, 50, 75), -1)
    vec, summary, detected = extract_features(img)
    assert detected is True
    assert summary["aspect_ratio"] > 1.2
    assert np.all(np.isfinite(vec))
