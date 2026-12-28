import io
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps, ImageFilter
from rembg import new_session, remove

ALLOWED_MODELS = {
    "birefnet-general",
    "birefnet-portrait",
    "birefnet-general-lite",
}
ALLOWED_REFINEMENT = {"fine", "balanced", "off"}
MAX_DOWNLOAD_BYTES = 30 * 1024 * 1024
MAX_PIXELS = 50_000_000
MAX_INFERENCE_SIDE = 2048

# Validate the file signature before Pillow attempts to decode it.
def detect_image_format(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if data.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "GIF"
    if data.startswith(b"BM"):
        return "BMP"
    if data.startswith((b"II*\x00", b"MM\x00*")):
        return "TIFF"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    raise ValueError(
        "Downloaded response is not a supported image. "
        "The website may have returned an HTML error page, access-denied page, or incomplete file."
    )


def download_source(url: str) -> bytes:
    if not url.startswith("https://"):
        raise ValueError("The temporary source URL must use HTTPS.")

    last_error = None
    for attempt in range(1, 7):
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; HORJE-AI-Background-Remover/2.0)",
                "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
                "Cache-Control": "no-cache",
                "Pragma": "no-cache",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=75) as response:
                status = getattr(response, "status", 200)
                content_type = (response.headers.get("Content-Type") or "").lower()
                data = response.read(MAX_DOWNLOAD_BYTES + 1)

                if status != 200:
                    raise ValueError(f"Temporary image endpoint returned HTTP {status}.")
                if not data:
                    raise ValueError("Temporary image endpoint returned an empty response.")
                if len(data) > MAX_DOWNLOAD_BYTES:
                    raise ValueError("Image exceeds the 30 MB processing limit.")

                image_format = detect_image_format(data)
                if content_type and not (
                    content_type.startswith("image/")
                    or content_type in ("application/octet-stream", "binary/octet-stream")
                ):
                    raise ValueError(
                        f"Expected an image response but received Content-Type: {content_type}."
                    )
                print(f"Downloaded and validated {image_format}: {len(data)} bytes.")
                return data

        except urllib.error.HTTPError as exc:
            # Do not print the signed URL (it contains a short-lived token).
            last_error = f"HTTP {exc.code}"
            print(f"Download attempt {attempt}/6 failed: HTTP {exc.code}", flush=True)
            if attempt < 6:
                time.sleep(min(3 * attempt, 15))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            # Keep signed query-string credentials out of public workflow logs.
            reason = getattr(exc, "reason", None)
            safe_error = str(reason) if reason is not None else str(exc)
            if "github-input.php" in safe_error:
                safe_error = "temporary image endpoint connection failed"
            last_error = safe_error
            print(f"Download attempt {attempt}/6 failed: {safe_error}", flush=True)
            if attempt < 6:
                time.sleep(min(3 * attempt, 15))

    raise RuntimeError(
        "Could not retrieve a valid source image after six attempts. "
        f"Last error: {last_error}"
    )


def open_source(data: bytes) -> Image.Image:
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    # Verify and reopen to catch truncated/corrupt image payloads.
    with Image.open(io.BytesIO(data)) as check:
        check.verify()
    with Image.open(io.BytesIO(data)) as opened:
        opened = ImageOps.exif_transpose(opened)
        if getattr(opened, "n_frames", 1) > 1:
            opened.seek(0)  # Use the first frame for animated GIF input.
        if opened.width < 2 or opened.height < 2:
            raise ValueError("Image dimensions are invalid.")
        if opened.width * opened.height > MAX_PIXELS:
            raise ValueError("Image exceeds the 50-megapixel safety limit.")
        # Composite transparent source pixels over white for stable model input.
        rgba = opened.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        background.alpha_composite(rgba)
        return background.convert("RGB")


def inference_image(source: Image.Image) -> Image.Image:
    longest = max(source.size)
    if longest <= MAX_INFERENCE_SIDE:
        return source.copy()
    ratio = MAX_INFERENCE_SIDE / float(longest)
    size = (
        max(1, round(source.width * ratio)),
        max(1, round(source.height * ratio)),
    )
    return source.resize(size, Image.Resampling.LANCZOS)


def make_mask(source: Image.Image, model: str, refinement: str) -> Image.Image:
    session = new_session(model, providers=["CPUExecutionProvider"])
    options = {"session": session, "post_process_mask": True}

    if refinement == "fine":
        options.update(
            alpha_matting=True,
            alpha_matting_foreground_threshold=240,
            alpha_matting_background_threshold=10,
            alpha_matting_erode_size=10,
        )
    elif refinement == "balanced":
        options.update(
            alpha_matting=True,
            alpha_matting_foreground_threshold=230,
            alpha_matting_background_threshold=15,
            alpha_matting_erode_size=6,
        )
    else:
        options.update(alpha_matting=False)

    # rembg returns an RGBA PIL image for PIL input.
    result = remove(source, **options)
    if not isinstance(result, Image.Image):
        result = Image.open(io.BytesIO(result))
    return result.convert("RGBA").getchannel("A")


def main() -> None:
    url = os.environ.get("INPUT_IMAGE_URL", "").strip()
    request_id = os.environ.get("REQUEST_ID", "unknown")
    model = os.environ.get("MODEL_NAME", "birefnet-general").strip()
    refinement = os.environ.get("REFINEMENT", "fine").strip()

    if model not in ALLOWED_MODELS:
        raise ValueError(f"Unsupported model: {model}")
    if refinement not in ALLOWED_REFINEMENT:
        raise ValueError(f"Unsupported refinement mode: {refinement}")

    print(f"HORJE request: {request_id}")
    print(f"Model: {model}; edge refinement: {refinement}")

    raw = download_source(url)
    original = open_source(raw)
    print(f"Original dimensions: {original.width}x{original.height}")

    reduced = inference_image(original)
    print(f"Inference dimensions: {reduced.width}x{reduced.height}")

    mask = make_mask(reduced, model, refinement)
    if mask.size != original.size:
        mask = mask.resize(original.size, Image.Resampling.LANCZOS)

    # Very light antialiasing avoids jagged enlarged mask edges without
    # noticeably blurring hair or thin object boundaries.
    mask = mask.filter(ImageFilter.GaussianBlur(radius=0.25))

    output = original.convert("RGBA")
    output.putalpha(mask)

    out_dir = Path("output")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "horje-result.png"
    output.save(out_path, format="PNG", optimize=True)

    # Re-open and validate the artifact before uploading it.
    with Image.open(out_path) as check:
        check.verify()

    print("SUCCESS: Transparent PNG created and verified.")
    print(f"Output dimensions: {output.width}x{output.height}")
    print(f"Output bytes: {out_path.stat().st_size}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"HORJE PROCESSING ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
