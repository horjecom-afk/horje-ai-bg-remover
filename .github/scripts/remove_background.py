#!/usr/bin/env python3
"""
HORJE AI Background Removal — subject-first, BiRefNet-refined extraction.

People mode: retain substantial, confidently detected people; discard tiny
distant person fragments. Object mode: retain detected COCO objects except
common support/furniture classes. BiRefNet supplies soft edge alpha; YOLO
instance masks constrain which pixels may remain.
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

# COCO support objects commonly mistaken for the subject in cutout photos.
SUPPORT_CLASSES = {13, 56, 57, 58, 59, 60}  # bench, chair, couch, plant, bed, dining table


def download_input(url: str) -> bytes:
    if not url.startswith("https://"):
        raise ValueError("The input image URL must use HTTPS.")
    req = urllib.request.Request(url, headers={"User-Agent": "HORJE-AI-Background-Remover/3.0"})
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
            Image.Resampling.LANCZOS,
        )
    return original, original_size


def get_birefnet_mask(image: Image.Image, model_name: str) -> Image.Image:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.log_severity_level = 3
    session = new_session(model_name, providers=["CPUExecutionProvider"], sess_options=opts)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    result = remove(buf.getvalue(), session=session)
    with Image.open(io.BytesIO(result)) as cutout:
        return cutout.convert("RGBA").getchannel("A").copy()


def _mask_array(mask_data, width, height):
    mask = Image.fromarray((mask_data > 0.45).astype(np.uint8) * 255, mode="L")
    if mask.size != (width, height):
        mask = mask.resize((width, height), Image.Resampling.NEAREST)
    return np.asarray(mask, dtype=np.uint8)


def get_subject_mask(image: Image.Image):
    """Return selected instance masks. Reject tiny distant people/noise."""
    detector = YOLO("yolov8n-seg.pt")
    result = detector.predict(
        source=image, imgsz=640, conf=0.28, iou=0.50, device="cpu",
        verbose=False, retina_masks=True, max_det=100,
    )[0]
    if result.masks is None or result.boxes is None or len(result.boxes) == 0:
        return None, "birefnet-fallback"

    classes = result.boxes.cls.cpu().numpy().astype(int)
    confidences = result.boxes.conf.cpu().numpy()
    masks = result.masks.data.cpu().numpy()
    h, w = image.height, image.width
    image_area = float(w * h)

    candidates = []
    for i, cls_id in enumerate(classes):
        area_mask = _mask_array(masks[i], w, h)
        area = int(np.count_nonzero(area_mask))
        if area < max(120, int(image_area * 0.001)):
            continue
        candidates.append((i, int(cls_id), float(confidences[i]), area, area_mask))

    people = [c for c in candidates if c[1] == 0 and c[2] >= 0.28]
    if people:
        # A very small distant person/isolated pair of legs should not be
        # treated as part of the foreground group. Keep smaller children too.
        largest = max(p[3] for p in people)
        selected = [p for p in people if p[3] >= max(image_area * 0.004, largest * 0.045)]
        mode = "all-people-filtered"
    else:
        objects = [c for c in candidates if c[1] not in SUPPORT_CLASSES and c[2] >= 0.30]
        if not objects:
            return None, "birefnet-fallback"
        # Keep multiple meaningful objects while excluding tiny detections.
        largest = max(o[3] for o in objects)
        selected = [o for o in objects if o[3] >= max(image_area * 0.0015, largest * 0.025)]
        mode = "detected-objects-filtered"

    if not selected:
        return None, "birefnet-fallback"

    union = np.zeros((h, w), dtype=np.uint8)
    for item in selected:
        union = np.maximum(union, item[4])
    mask = Image.fromarray(union, mode="L")

    # Close pinholes and smooth single-pixel segmentation defects without
    # expanding the mask enough to reintroduce furniture.
    mask = mask.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    return mask, mode


def make_output(image: Image.Image, original_size, model_name: str, refinement: str):
    birefnet_alpha = get_birefnet_mask(image, model_name)
    subject_mask, mode = get_subject_mask(image)

    if subject_mask is None:
        final_alpha = birefnet_alpha
    else:
        # Use instance masks as a strict subject boundary and BiRefNet for
        # soft edges. The previous max(core * 0.92) filled unwanted regions
        # and created leaks; only the eroded interior is forced opaque now.
        dilation = 5 if refinement == "fine" else (3 if refinement == "balanced" else 1)
        allowed = subject_mask.filter(ImageFilter.MaxFilter(dilation))
        interior = subject_mask.filter(ImageFilter.MinFilter(3))

        a = np.asarray(birefnet_alpha, dtype=np.float32) / 255.0
        gate = np.asarray(allowed, dtype=np.float32) / 255.0
        core = np.asarray(interior, dtype=np.float32) / 255.0

        final = a * gate
        final = np.maximum(final, core * 0.88)
        final = np.clip(final, 0.0, 1.0)
        final_alpha = Image.fromarray(np.uint8(np.round(final * 255)), mode="L")

    if refinement == "fine":
        final_alpha = final_alpha.filter(ImageFilter.GaussianBlur(0.30))
    elif refinement == "balanced":
        final_alpha = final_alpha.filter(ImageFilter.GaussianBlur(0.45))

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
