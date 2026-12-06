import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

WORK_SIZE = 512
GLCM_ROI_SIZE = 128
MIN_AREA_RATIO = 0.0015
MAX_AREA_RATIO = 0.90

FEATURE_NAMES: list[str] = [
    "hue_mean",
    "hue_std",
    "saturation_mean",
    "saturation_std",
    "value_mean",
    "value_std",
    "lab_l_mean",
    "lab_l_std",
    "lab_a_mean",
    "lab_a_std",
    "lab_b_mean",
    "lab_b_std",
    "glcm_contrast",
    "glcm_dissimilarity",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
    "glcm_asm",
    "aspect_ratio",
    "circularity",
    "solidity",
    "eccentricity",
    "extent",
]

_GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")


def _normalize_bgr(image_bgr: np.ndarray) -> np.ndarray:
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        raise ValueError("Citra tidak boleh kosong.")
    if image_bgr.ndim == 2:
        bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    elif image_bgr.ndim == 3 and image_bgr.shape[2] == 3:
        bgr = image_bgr
    elif image_bgr.ndim == 3 and image_bgr.shape[2] == 4:
        bgr = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)
    else:
        raise ValueError("Format dimensi citra tidak didukung.")
    return cv2.resize(bgr, (WORK_SIZE, WORK_SIZE), interpolation=cv2.INTER_AREA)


def _fallback_mask(size: int) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)
    center = size // 2
    axis = int(size * 0.30)
    cv2.ellipse(mask, (center, center), (axis, axis), 0, 0, 360, 255, -1)
    return mask


def _segment_bean(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, bool]:
    size = gray.shape[0]
    if float(gray.std()) < 2.0:
        return _fallback_mask(size), None, False

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    margin = 10
    border_pixels = np.concatenate([
        thresh[:margin, :].ravel(),
        thresh[-margin:, :].ravel(),
        thresh[:, :margin].ravel(),
        thresh[:, -margin:].ravel(),
    ])
    # Invert when Otsu highlights a bright paper background instead of the bean.
    if float(border_pixels.mean()) > 127.0:
        thresh = cv2.bitwise_not(thresh)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return _fallback_mask(size), None, False

    largest = max(contours, key=cv2.contourArea)
    area_ratio = cv2.contourArea(largest) / float(size * size)
    if not (MIN_AREA_RATIO <= area_ratio <= MAX_AREA_RATIO):
        return _fallback_mask(size), None, False

    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.drawContours(mask, [largest], -1, 255, -1)

    fg_pixels = gray[mask > 0]
    bg_pixels = gray[mask == 0]
    if fg_pixels.size == 0 or bg_pixels.size == 0:
        return _fallback_mask(size), None, False
    if abs(float(fg_pixels.mean()) - float(bg_pixels.mean())) < 15.0:
        return _fallback_mask(size), None, False

    return mask, largest, True


def _extract_color_features(bgr: np.ndarray, mask: np.ndarray) -> list[float]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    active = mask > 0
    if not np.any(active):
        active = np.ones(mask.shape, dtype=bool)

    features: list[float] = []
    for space in (hsv, lab):
        pixels = space[active]
        for ch in range(3):
            vals = pixels[:, ch].astype(np.float64)
            features.append(float(vals.mean()))
            features.append(float(vals.std()))
    return features


def _extract_glcm_features(gray: np.ndarray, mask: np.ndarray) -> list[float]:
    x, y, w, h = cv2.boundingRect(mask)
    if w <= 1 or h <= 1:
        roi = gray
    else:
        pad = max(4, int(0.10 * max(w, h)))
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(gray.shape[1], x + w + pad)
        y1 = min(gray.shape[0], y + h + pad)
        roi = gray[y0:y1, x0:x1]

    roi_resized = cv2.resize(roi, (GLCM_ROI_SIZE, GLCM_ROI_SIZE), interpolation=cv2.INTER_AREA)
    quantized = (roi_resized // 4).astype(np.uint8)
    glcm = graycomatrix(
        quantized,
        distances=[1, 3],
        angles=[0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0],
        levels=64,
        symmetric=True,
        normed=True,
    )
    return [float(graycoprops(glcm, prop).mean()) for prop in _GLCM_PROPS]


def _contour_eccentricity(contour: np.ndarray) -> float:
    if len(contour) >= 5:
        _, (axis_a, axis_b), _ = cv2.fitEllipse(contour)
        major = max(axis_a, axis_b)
        minor = min(axis_a, axis_b)
        if major > 1e-6:
            return float(np.sqrt(max(0.0, 1.0 - (minor / major) ** 2)))
    m = cv2.moments(contour)
    denom = m["mu20"] + m["mu02"]
    if denom <= 1e-6:
        return 0.0
    common = np.sqrt(4.0 * m["mu11"] ** 2 + (m["mu20"] - m["mu02"]) ** 2)
    lambda_max = (denom + common) / 2.0
    lambda_min = max(0.0, (denom - common) / 2.0)
    if lambda_max <= 1e-6:
        return 0.0
    return float(np.sqrt(max(0.0, 1.0 - lambda_min / lambda_max)))


def _extract_shape_features(mask: np.ndarray, contour: np.ndarray | None) -> list[float]:
    if contour is None:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return [1.0, 1.0, 1.0, 0.0, 0.785]
        contour = max(contours, key=cv2.contourArea)

    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    _, (rw, rh), _ = cv2.minAreaRect(contour)
    short_side = max(min(rw, rh), 1e-6)
    aspect_ratio = float(max(rw, rh) / short_side)
    circularity = float((4.0 * np.pi * area) / max(perimeter ** 2, 1e-6))

    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = float(area / max(hull_area, 1e-6))
    eccentricity = _contour_eccentricity(contour)

    _, _, bw, bh = cv2.boundingRect(contour)
    extent = float(area / max(float(bw * bh), 1e-6))
    return [aspect_ratio, circularity, solidity, eccentricity, extent]


def extract_features(image_bgr: np.ndarray) -> tuple[np.ndarray, dict[str, float], bool]:
    bgr = _normalize_bgr(image_bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask, contour, detected = _segment_bean(gray)

    color_feats = _extract_color_features(bgr, mask)
    glcm_feats = _extract_glcm_features(gray, mask)
    shape_feats = _extract_shape_features(mask, contour)

    raw_vector = np.array(color_feats + glcm_feats + shape_feats, dtype=np.float64)
    vector = np.nan_to_num(raw_vector, nan=0.0, posinf=0.0, neginf=0.0)

    summary = {
        "hue_mean": round(float(vector[0]), 2),
        "saturation_mean": round(float(vector[2]), 2),
        "glcm_contrast": round(float(vector[12]), 2),
        "glcm_homogeneity": round(float(vector[14]), 4),
        "aspect_ratio": round(float(vector[18]), 3),
        "circularity": round(float(vector[19]), 3),
    }
    return vector, summary, detected
