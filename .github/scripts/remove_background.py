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


def refine_people(image, alpha, refinement, support=None):
    """Reclassify uncertain edges using nearby foreground/background samples."""
    from scipy.spatial import cKDTree
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    size = max(alpha.shape)
    unit = max(.35, size / 1024)
    strong = alpha > .68
    if min(alpha.shape) < 48 or not strong.any() or strong.all():
        return alpha
    inside = nd.distance_transform_edt(strong)
    outside = nd.distance_transform_edt(~strong)
    # Close only to identify narrow missing sections. Never paint a closing
    # directly into the output because real gaps must remain transparent.
    span = 2 * round(32*unit) + 1
    bridge = nd.minimum_filter(nd.maximum_filter(strong, span), span)
    repair = ~strong & (outside < 31*unit)
    # Furniture can overlap a real silhouette. Require stronger evidence there.
    fg = (inside > 13*unit) & (inside < 50*unit)
    bg = (outside > 32*unit) & (outside < 60*unit)

    if fg.sum() < 30 or bg.sum() < 30:
        return alpha
    band = ((alpha > .005) & (inside <= 14*unit)) | repair
    if not band.any():
        return alpha

    def features(mask):
        y,x = np.nonzero(mask)
        colors = rgb[y,x]
        # Chroma improves separation of coloured backgrounds in shadow.
        chroma = colors - colors.mean(axis=1,keepdims=True)
        return np.column_stack((colors + .55*chroma, y*.73/unit,x*.73/unit))

    samples = features(band)
    def nearest(mask):
        tree = cKDTree(features(mask)[::max(1,round(unit*9))])
        return tree.query(samples, k=1, eps=.08)[0]
    f, b = nearest(fg), nearest(bg)
    # Check for repeated background colours in the outer band.
    common = cKDTree(features(bg)[::7,:3]).query(samples[:,:3],eps=.1)[0]
    near = nearest((alpha>.87) & (inside > 2*unit) & (inside < 32*unit))
    old = alpha[band]
    new = old.copy()
    # Only suppress a pixel when the estimated background wins clearly.
    remove = np.clip((f - 1.35*b - 7)/14,0,1) * np.clip((60-b)/25,0,1)
    # Compare against an extended set of nearby person samples before removal.
    remove *= np.clip((near-12)/10,0,1) + (common < 10)
    remove = np.maximum(remove, np.clip((f-2*common-30)/20,0,1) * (common<12) * (b<54))
    remove = np.minimum(remove,1)
    new *= 1-remove
    f = near
    recover = np.clip((b - 1.25*f - 12)/16,0,1) * np.clip((48-f)/20,0,1)
    recover *= np.clip((common-8)/12,0,1)
    new = np.maximum(new, recover * repair[band])
    # Background colours repeated over a large surface may also show up in
    # tight gaps, where no local background seed was available.
    palette = features((outside > 5*unit) & (outside < 80*unit))[::6,:3]
    def frequency(colors):
        # Count support for each colour cell, including adjacent shades.
        ix = np.clip(np.floor((colors+128)/16).astype(int),0,31)
        return tuple(ix.T)
    hist = np.zeros((32,32,32))
    np.add.at(hist, frequency(palette), 1)
    counts = nd.uniform_filter(hist,3,mode="constant")[frequency(samples[:,:3])]*27
    repeated = (counts > len(palette)*.009) & (np.ptp(samples[:,:3],axis=1)>64)
    distant = nearest((inside>27*unit) & (inside<48*unit)) if inside.max()>28*unit else near
    # Restore compact breaks with foreground evidence from opposing sides.
    # Similar dark hair and fabric frequently have low global colour contrast.
    reach = round(48*unit)
    above = nd.maximum_filter1d(strong, 2*reach+1, axis=0, origin=reach,mode='constant')
    below = nd.maximum_filter1d(strong, 2*reach+1, axis=0, origin=-reach,mode='constant')
    left = nd.maximum_filter1d(strong, 2*reach+1, axis=1, origin=reach,mode='constant')
    right = nd.maximum_filter1d(strong, 2*reach+1, axis=1, origin=-reach,mode='constant')
    enclosed = ((above & below) | (left & right))[band]
    close = repair[band] & (enclosed | (bridge[band] & (b>30))) & (near < 28) & (b > near*.8)
    # Let matching fabric continue a short way past the end of a gap.
    anchor = np.zeros_like(strong)
    anchor[band] = close & enclosed & (outside[band] > 9*unit)
    continuation = nd.maximum_filter(anchor, 2*round(unit*20)+1)[band]
    close |= continuation & (near < 33) & (b > near*.72)
    new[close] = 1
    if support is not None:
        new[support[band] & ~close & (old < .5)] = 0
    new[repeated & (distant > 71)] = 0
    result = alpha.copy()
    result[band] = new
    tight = nd.minimum_filter(nd.maximum_filter(result,5),5)
    result = np.maximum(result, tight * repair)
    # Fill very small internal pinholes only.
    filled = nd.binary_fill_holes(result > .75)
    holes, n = nd.label(filled & (result <= .75))
    if n:
        counts = np.bincount(holes.ravel())
        result[(holes>0) & (counts[holes] <= 85*unit*unit)] = 1
    return clean(result, True, refinement)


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
    if mode == "people" and refinement != "off":
        print("HORJE v5: refining people with local colour samples", flush=True)
        enhanced = refine_people(image, alpha, refinement, support)
        ratio = float(enhanced.sum()) / max(float(alpha.sum()), 1)
        if .8 < ratio < 1.2:
            alpha = enhanced
        else:
            print("Keeping initial mask after unusually large change.")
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

    print(f"HORJE v5 subject extraction starting; request={request_id}")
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
