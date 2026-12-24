import io
import os
import threading
from functools import lru_cache

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image
from rembg import new_session, remove

APP_NAME = "HORJE AI Background Remover"
ALLOWED_MODELS = {"u2net_human_seg", "isnet-general-use", "u2net"}
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "u2net_human_seg")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "15"))
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", "25000000"))
API_KEY = os.getenv("HORJE_API_KEY", "").strip()

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
app = FastAPI(title=APP_NAME, version="0.1.0")
_model_lock = threading.Lock()


@lru_cache(maxsize=3)
def get_session(model_name: str):
    if model_name not in ALLOWED_MODELS:
        raise ValueError("Unsupported model")
    return new_session(model_name)


def check_key(provided: str | None):
    if API_KEY and provided != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


@app.get("/")
def root():
    return {"service": APP_NAME, "health": "/health", "docs": "/docs"}


@app.get("/health")
def health():
    return {
        "ok": True,
        "service": APP_NAME,
        "default_model": DEFAULT_MODEL if DEFAULT_MODEL in ALLOWED_MODELS else "u2net_human_seg",
        "available_models": sorted(ALLOWED_MODELS),
    }


@app.post("/v1/remove")
async def remove_background(
    image: UploadFile = File(...),
    model: str = Form("u2net_human_seg"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    check_key(x_api_key)
    if model not in ALLOWED_MODELS:
        raise HTTPException(status_code=400, detail=f"model must be one of {sorted(ALLOWED_MODELS)}")
    if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Upload JPEG, PNG, or WebP")

    raw = await image.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Image exceeds {MAX_UPLOAD_MB} MB")

    try:
        with Image.open(io.BytesIO(raw)) as opened:
            opened.verify()
        with Image.open(io.BytesIO(raw)) as opened:
            source = opened.convert("RGBA")
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="Image dimensions exceed pixel limit")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid or unsafe image") from exc

    try:
        # Single inference at a time helps avoid memory spikes on small hosts.
        with _model_lock:
            session = get_session(model)
            result = remove(source, session=session)
        output = io.BytesIO()
        result.save(output, format="PNG", optimize=True)
        return Response(
            output.getvalue(),
            media_type="image/png",
            headers={
                "Content-Disposition": 'attachment; filename="horje-removed-background.png"',
                "X-HORJE-Model": model,
                "Cache-Control": "no-store",
            },
        )
    except Exception as exc:
        # Do not expose filesystem paths or stack traces to public callers.
        raise HTTPException(status_code=503, detail="Image processing failed; retry later") from exc
