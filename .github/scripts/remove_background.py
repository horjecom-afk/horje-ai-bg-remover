import json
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

import time
import urllib.error
import numpy as np
from scipy import ndimage as nd
from PIL import Image, ImageOps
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

SUPPORT = {13, 56, 57, 59, 60}


def download_input(url):
    if not url.startswith("https://"):
        raise ValueError("Expected an HTTPS image URL.")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HORJE-AI/4"})
            with urllib.request.urlopen(req, timeout=35) as response:
                data = response.read(MAX_BYTES + 1)
            if not data or len(data) > MAX_BYTES:
                raise ValueError("Empty image or over 30 MB.")
            return data
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == 2 or getattr(exc, "code", 500) in (400,401,403,404):
                raise RuntimeError("Could not fetch signed image") from None
            time.sleep(2 ** attempt)


def prepare_image(data):
    with Image.open(io.BytesIO(data)) as im:
        if im.width * im.height > MAX_PIXELS:
            raise ValueError("Image exceeds 50 megapixels.")
        original = ImageOps.exif_transpose(im).convert("RGBA")
    small = original.copy()
    small.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    image = Image.new("RGB", small.size, "white")
    image.paste(small, mask=small.getchannel("A"))
    return image, original


def predict(image, name):
    from rembg import remove, new_session
    session = new_session(name, providers=["CPUExecutionProvider"])
    mask = remove(image, session=session, only_mask=True, post_process_mask=False)
    return np.asarray(mask.convert("L").resize(image.size), dtype=np.float32) / 255


def detect(image):
    from ultralytics import YOLO
    result = YOLO("yolov8s-seg.pt").predict(
        source=image, imgsz=1024, conf=.24, iou=.55, device="cpu",
        verbose=False, retina_masks=True, max_det=48)[0]
    if result.masks is None:
        return []
    return [(int(c), float(q), m.cpu().numpy() > .5)
            for c, q, m in zip(result.boxes.cls, result.boxes.conf, result.masks.data)]


def select(items, shape):
    h, w = shape
    candidates = [(c,q,m,int(m.sum())) for c,q,m in items if m.shape == shape]
    people = [v for v in candidates if v[0] == 0 and v[1] >= .29 and v[3] >= h*w*.001]
    chosen = []
    if people:
        largest = max(v[3] for v in people)
        for _, q, mask, size in people:
            rows = np.flatnonzero(mask.any(axis=1))
            # Suppress small cropped bystanders above a much larger group.
            if size < largest*.12 and rows[-1] < .22*h and rows[0] < .06*h:
                continue
            if size >= largest*.025 or q >= .77:
                chosen.append(mask)
    else:
        objects = [v for v in candidates if v[0] not in SUPPORT and v[1] >= .32 and v[3] >= h*w*.001]
        if objects:
            largest = max(v[3] for v in objects)
            chosen = [v[2] for v in objects if v[3] >= largest*.12]
    subject = np.logical_or.reduce(chosen) if chosen else None
    support = np.zeros(shape, bool)
    for c,q,m,size in candidates:
        if c in SUPPORT:
            support |= m
    if subject is None:
        return None, support, "general"
    print("Selected instances:", len(chosen))
    return subject, support, "people" if people else "objects"


def clean(alpha, people, refinement):
    # Label opaque regions and preserve feathering around retained regions.
    labels, count = nd.label(alpha > .12, np.ones((3,3)))
    if not count:
        return alpha
    sizes = np.bincount(labels.ravel())
    largest = sizes[1:].max()
    keep = sizes >= min(largest, max(3, largest*(.001 if people else .000025)))
    keep[0] = False
    if people:
        h = alpha.shape[0]
        for i, bounds in enumerate(nd.find_objects(labels), 1):
            if bounds[0].stop < .22*h and sizes[i] < largest*.03 and bounds[0].start < .06*h:
                keep[i] = False
    out = alpha * nd.binary_dilation(keep[labels], iterations=2)
    if refinement != "off":
        # Smooth only the transition, retaining partially transparent hair.
        out = nd.gaussian_filter(out, .55 if refinement == "fine" else .75)
    out[out < .022] = 0
    out[out > .985] = 1
    return out


def combine(base, subject, support, mode, refinement, portrait=None):
    if subject is None:
        # An unrecognised product may be sitting on a recognised table.
        # Keep furniture itself if it is the only salient object.
        if support is not None and support.any():
            visible = base > .55
            other = visible & ~nd.binary_dilation(support, iterations=3)
            if other.sum() > .35 * visible.sum() and visible[support].sum() > .04 * visible.sum():
                base = base * ~support
        return clean(base, False, refinement)
    radius = max(1, round(max(base.shape)/512))
    if refinement == "fine":
        radius *= 2
    elif refinement == "off":
        radius = 1
    core = nd.binary_erosion(subject, iterations=radius, border_value=1)
    allow = nd.binary_dilation(subject, iterations=radius)
    allow &= ~support | core
    if portrait is not None:
        # Independent portrait evidence can recover people missed by saliency.
        # Reduce uncertain outer pixels without forcing opaque interiors.
        base = np.maximum(portrait, base*np.where(core, .96, .38)).astype(np.float32)
        allow |= (portrait > .65) & ~support & nd.binary_dilation(subject, iterations=radius*3)
    mask = base * nd.gaussian_filter(allow.astype(np.float32), .8)
    if not (mask > .12).any():
        if mode == "objects":
            return clean(base, False, refinement)
        raise ValueError("No overlapping person pixels in segmentation masks.")
    return clean(mask, mode == "people", refinement)


def make_output(image, original, model_name, refinement):
    subject, support, mode = select(detect(image), (image.height, image.width))
    if mode != "people" and model_name == "birefnet-portrait":
        model_name = "birefnet-general"
    base = predict(image, model_name)
    portrait = None
    if mode == "people" and model_name != "birefnet-portrait":
        try:
            portrait = predict(image, "birefnet-portrait")
        except Exception as exc:
            print("Portrait pass unavailable, using general mask:", type(exc).__name__)
    alpha = combine(base, subject, support, mode, refinement, portrait)
    mask = Image.fromarray(np.uint8(np.rint(alpha*255))).resize(original.size, Image.Resampling.BICUBIC)
    from PIL import ImageChops
    mask = ImageChops.darker(mask, original.getchannel("A"))
    if not mask.getbbox():
        raise ValueError("No visible subject found.")
    original.putalpha(mask)
    # Do not leave the source background recoverable under fully clear pixels.
    original.paste((0,0,0,0), mask=mask.point(lambda a: 255 if a == 0 else 0))
    original.save(OUT, format="PNG", compress_level=5)
    return mode


def main():
    url = os.environ.get("INPUT_IMAGE_URL", "").strip()
    if not url and os.environ.get("GITHUB_EVENT_PATH"):
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        url = event["inputs"]["image_url"].strip()
    request_id = os.environ.get("REQUEST_ID", "unknown").strip()
    model = os.environ.get("MODEL_NAME", "birefnet-general").strip()
    refinement = os.environ.get("REFINEMENT", "fine").strip().lower()
    if model not in MODEL_MAP:
        raise ValueError("Unsupported BiRefNet model.")
    if refinement not in REFINEMENTS:
        raise ValueError("Unsupported refinement value.")
    if not url:
        raise ValueError("INPUT_IMAGE_URL is missing.")

    print(f"HORJE v4 subject extraction starting; request={request_id}")
    data = download_input(url)
    image, original = prepare_image(data)
    mode = make_output(image, original, MODEL_MAP[model], refinement)
    print(f"Extraction mode: {mode}")
    print(f"Input dimensions: {original.width}x{original.height}")
    print(f"Output: {OUT} ({OUT.stat().st_size} bytes)")
    print("Completed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
