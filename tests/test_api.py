from fastapi.testclient import TestClient
from PIL import Image
import io

from app.main import app

client = TestClient(app)


def png_bytes():
    image = Image.new("RGB", (16, 16), (240, 30, 30))
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert "u2net_human_seg" in response.json()["available_models"]


def test_rejects_unknown_model():
    response = client.post(
        "/v1/remove",
        files={"image": ("tiny.png", png_bytes(), "image/png")},
        data={"model": "not-a-model"},
    )
    assert response.status_code == 400


def test_rejects_non_image():
    response = client.post(
        "/v1/remove",
        files={"image": ("bad.txt", b"not an image", "text/plain")},
        data={"model": "u2net_human_seg"},
    )
    assert response.status_code == 415
