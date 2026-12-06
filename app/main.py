import json
from pathlib import Path
import cv2
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import joblib
import numpy as np
from ml.features import extract_features

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp", "image/bmp"}
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

DEFAULT_MODEL_PATH = Path("artifacts/coffee_model.joblib")
DEFAULT_METRICS_PATH = Path("artifacts/metrics.json")
DEFAULT_STATIC_DIR = Path(__file__).resolve().parent / "static"


def _read_artifacts(model_path: Path, metrics_path: Path) -> tuple[dict | None, dict | None]:
    bundle = joblib.load(model_path) if model_path.is_file() else None
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else None
    return bundle, metrics


def _is_valid_image_upload(file: UploadFile) -> bool:
    ctype = (file.content_type or "").lower().split(";")[0].strip()
    if ctype in ALLOWED_CONTENT_TYPES:
        return True
    suffix = Path(file.filename or "").suffix.lower()
    return ctype in {"", "application/octet-stream"} and suffix in ALLOWED_SUFFIXES


def _resolve_classes(loaded: dict) -> list[str]:
    pipeline = loaded.get("pipeline")
    pipeline_classes = getattr(pipeline, "classes_", None)
    if pipeline_classes is not None:
        return [str(c) for c in pipeline_classes]
    return [str(c) for c in loaded.get("classes", [])]


def create_app(
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    static_dir: Path = DEFAULT_STATIC_DIR,
) -> FastAPI:
    api = FastAPI(title="Klasifikasi Jenis Biji Kopi", version="0.1.0")
    bundle, metrics = _read_artifacts(model_path, metrics_path)
    state = {"bundle": bundle, "metrics": metrics}

    def _ensure_loaded() -> dict | None:
        if state["bundle"] is None and model_path.is_file():
            state["bundle"], state["metrics"] = _read_artifacts(model_path, metrics_path)
        return state["bundle"]

    if static_dir.is_dir():
        api.mount("/static", StaticFiles(directory=static_dir), name="static")

    @api.middleware("http")
    async def no_cache_frontend(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @api.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @api.get("/api/health")
    def health() -> dict:
        loaded = _ensure_loaded()
        if loaded is None:
            return {
                "status": "ok",
                "model_loaded": False,
                "best_model_name": None,
                "classes": [],
                "metrics": None,
            }
        return {
            "status": "ok",
            "model_loaded": True,
            "best_model_name": loaded.get("best_model_name"),
            "classes": _resolve_classes(loaded),
            "metrics": state["metrics"],
        }

    @api.post("/api/predict")
    async def predict(file: UploadFile = File(...)) -> dict:
        loaded = _ensure_loaded()
        if loaded is None:
            raise HTTPException(status_code=503, detail="Model belum tersedia. Jalankan pelatihan terlebih dahulu.")

        if not _is_valid_image_upload(file):
            raise HTTPException(status_code=415, detail="Format file harus berupa gambar (JPG, PNG, WEBP, atau BMP).")

        raw = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Ukuran gambar melebihi batas 10 MB.")
        if not raw:
            raise HTTPException(status_code=400, detail="File gambar kosong.")

        image_bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise HTTPException(status_code=400, detail="File gambar tidak dapat dibaca atau rusak.")

        features, summary, contour_detected = extract_features(image_bgr)
        pipeline = loaded["pipeline"]
        classes = _resolve_classes(loaded)
        probs = pipeline.predict_proba(features.reshape(1, -1))[0]

        best_idx = int(np.argmax(probs))
        probabilities = {cls_name: round(float(prob), 4) for cls_name, prob in zip(classes, probs)}
        return {
            "predicted_class": classes[best_idx],
            "confidence": round(float(probs[best_idx]), 4),
            "probabilities": probabilities,
            "contour_detected": contour_detected,
            "feature_summary": summary,
            "model_name": loaded.get("best_model_name"),
        }

    return api


app = create_app()
