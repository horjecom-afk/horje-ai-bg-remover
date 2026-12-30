#!/usr/bin/env python3
"""
HORJE AI Background Removal
Subject-first segmentation:
- If people are detected, keep every detected person and suppress detected furniture/support objects.
- Otherwise keep detected COCO foreground objects except common furniture/support classes.
- If detector finds no reliable target, fall back to BiRefNet's general foreground mask.
BiRefNet alpha is used to refine the coarse YOLO segmentation boundary.
"""
import io
import os
import sys
import urllib.request
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/horje-yolo")
os.environ.setdefault("ULTRALYTICS_SETTINGS", "/tmp/horje-yolo/settings.json")

from PIL import Image, ImageFilter, ImageOps
import numpy as np
import onnxruntime as ort
from rembg import remove, new_session
from ultralytics import YOLO

MAX_BYTES = 30 * 1024 * 1024
MAX_PIXELS = 50_000_000
MAX_SIDE = 2048
OUT = Path("output/horje-result.png")
OUT.parent.mkdir(parents=True, exist_ok=True)

MODEL_MAP = {
    "birefnet-general": "birefnet-general",
    "birefnet-portrait": "birefnet-portrait",
    "birefnet-general-lite": "birefnet-general-lite",
}
REFINEMENTS = {"fine", "balanced", "off"}

# COCO class IDs that are usually supports/background props, not the intended
# subject in a product/portrait cutout. Person is handled separately.
SUPPORT_CLASSES = {13, 56, 57, 58, 59, 60}  # bench, chair, couch, potted plant, bed, dining table

def download_input(url: str) -> bytes:
    if not url.startswith("https://"):
        raise ValueError("The input image URL must use HTTPS.")
    req = urllib.request.Request(url, headers={"User-Agent": "HORJE-AI-Background-Remover/2.0"})
    with urllib.request.urlopen(req, timeout=35) as response:
        data = response.read(MAX_BYTES + 1)
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Image is empty or exceeds the 30 MB limit.")
    return data

def prepare_image(data: bytes):
    with Image.open(io.BytesIO(data)) as im:
        im = ImageOps.exif_transpose(im)
        if im.width * im.height > MAX_PIXELS:
            raise ValueError("Image exceeds 50 megapixels.")
        im.load()
        original = im.convert("RGB")
    original_size = original.size
    if max(original.size) > MAX_SIDE:
        ratio = MAX_SIDE / max(original.size)
        original = original.resize(
            (max(1, round(original.width * ratio)), max(1, round(original.height * ratio))),
            Image.Resampling.LANCZOS
        )
    return original, original_size

def get_birefnet_mask(image: Image.Image, model_name: str) -> Image.Image:
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session_options.inter_op_num_threads = 1
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    session_options.log_severity_level = 3
    session = new_session(
        model_name,
        providers=["CPUExecutionProvider"],
        sess_options=session_options
    )
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    result = remove(buf.getvalue(), session=session)
    with Image.open(io.BytesIO(result)) as cutout:
        rgba = cutout.convert("RGBA")
        return rgba.getchannel("A").copy()

def get_subject_mask(image: Image.Image) -> tuple[Image.Image | None, str]:
    """Return union of target instance masks; all people take priority."""
    detector = YOLO("yolov8n-seg.pt")
    result = detector.predict(
        source=image,
        imgsz=640,
        conf=0.28,
        iou=0.50,
        device="cpu",
        verbose=False,
        retina_masks=True,
        max_det=100
    )[0]
    if result.masks is None or result.boxes is None or len(result.boxes) == 0:
        return None, "birefnet-fallback"

    names = result.names
    cls_ids = result.boxes.cls.cpu().numpy().astype(int)
    confs = result.boxes.conf.cpu().numpy()
    masks = result.masks.data.cpu().numpy()
    h, w = image.height, image.width

    person_indices = [i for i, c in enumerate(cls_ids) if c == 0 and confs[i] >= 0.25]
    if person_indices:
        selected = person_indices
        mode = "all-people"
    else:
        selected = [
            i for i, c in enumerate(cls_ids)
            if c not in SUPPORT_CLASSES and confs[i] >= 0.30
        ]
        mode = "detected-objects"

    if not selected:
        return None, "birefnet-fallback"

    union = np.zeros((h, w), dtype=np.uint8)
    for i in selected:
        m = Image.fromarray((masks[i] > 0.45).astype(np.uint8) * 255).resize(
            (w, h), Image.Resampling.NEAREST
        )
        arr = np.asarray(m, dtype=np.uint8)
        # Ignore tiny accidental detections; retain all reasonable people/products.
        if int((arr > 0).sum()) < max(100, int(w * h * 0.0005)):
            continue
        union = np.maximum(union, arr)

    if not np.any(union):
        return None, "birefnet-fallback"
    return Image.fromarray(union, mode="L"), mode

def make_output(image: Image.Image, original_size, model_name: str, refinement: str):
    alpha = get_birefnet_mask(image, model_name)
    target_mask, mode = get_subject_mask(image)

    if target_mask is None:
        final_alpha = alpha
    else:
        # Expand the detector mask slightly so wispy hair and soft edges can be
        # recovered from BiRefNet, while preventing tables/chairs outside the
        # target instance mask from leaking into the final cutout.
        radius = 9 if refinement == "fine" else (7 if refinement == "balanced" else 5)
        allowed = target_mask.filter(ImageFilter.MaxFilter(radius))
        # YOLO gives the semantic object boundary; BiRefNet provides alpha detail.
        a = np.asarray(alpha, dtype=np.float32) / 255.0
        m = np.asarray(allowed, dtype=np.float32) / 255.0
        final = np.clip(a * m, 0.0, 1.0)
        # Where the instance mask is confidently inside the subject, avoid
        # transparent holes caused by BiRefNet under-segmentation.
        core = np.asarray(target_mask, dtype=np.float32) / 255.0
        final = np.maximum(final, core * 0.92)
        final_alpha = Image.fromarray(np.uint8(np.clip(final * 255, 0, 255)), "L")

    if refinement != "off":
        blur = 0.35 if refinement == "fine" else 0.55
        final_alpha = final_alpha.filter(ImageFilter.GaussianBlur(blur))

    rgba = image.convert("RGBA")
    rgba.putalpha(final_alpha)
    if rgba.size != original_size:
        rgba = rgba.resize(original_size, Image.Resampling.LANCZOS)
    rgba.save(OUT, format="PNG", optimize=True)
    return mode

def main():
    url = os.environ.get("INPUT_IMAGE_URL", "").strip()
    request_id = os.environ.get("REQUEST_ID", "unknown").strip()
    model = os.environ.get("MODEL_NAME", "birefnet-general").strip()
    refinement = os.environ.get("REFINEMENT", "fine").strip().lower()
    if model not in MODEL_MAP:
        raise ValueError("Unsupported BiRefNet model.")
    if refinement not in REFINEMENTS:
        raise ValueError("Unsupported refinement value.")
    if not url:
        raise ValueError("INPUT_IMAGE_URL is missing.")

    print(f"HORJE subject extraction starting; request={request_id}")
    data = download_input(url)
    image, original_size = prepare_image(data)
    mode = make_output(image, original_size, MODEL_MAP[model], refinement)
    print(f"Extraction mode: {mode}")
    print(f"Input dimensions: {original_size[0]}x{original_size[1]}")
    print(f"Output: {OUT} ({OUT.stat().st_size} bytes)")
    print("Completed.")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
