import base64
import io

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

import main


@pytest.fixture
def client(monkeypatch):
    model = torch.nn.Conv2d(1, 1, 1).eval()
    loads = []

    def load(path, device):
        loads.append(path)
        return model

    monkeypatch.setattr(main, "load_model", load)
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("DETECTION_THRESHOLD", "0")
    monkeypatch.setenv("MIN_AREA_PX", "100")
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    with TestClient(main.app) as session:
        yield session
    assert len(loads) == 1


def upload(client, data):
    return client.post("/analyze", files={"file": ("scene.png", data, "image/png")})


def png(size):
    buf = io.BytesIO()
    Image.new("L", size).save(buf, "PNG")
    return buf.getvalue()


def test_invalid(client):
    assert upload(client, b"bad").status_code == 422
    assert upload(client, png((1, 10))).status_code == 422
    assert upload(client, bytes(1024**2 + 1)).status_code == 413


def test_api(client):
    assert client.get("/health").json() == {"device": "cpu", "model_loaded": True}
    for size, detected in [((9, 9), False), ((320, 40), True)]:
        response = upload(client, png(size))
        assert response.status_code == 200
        data = response.json()
        assert data["spill_detected"] is detected
        assert data["disclaimer"] and all(data["simulated_inputs"].values())
        assert data["processing_seconds"] >= 0
        raw = base64.b64decode(data["mask_png_base64"], validate=True)
        with Image.open(io.BytesIO(raw)) as mask:
            assert mask.format == "PNG"
            assert mask.mode == "1"
            assert mask.size == size
            mask.load()
            assert mask.getextrema() == (255, 255)
        if detected:
            assert {"area_km2", "centroid_latlon", "estimated_origin_latlon",
                    "drift_direction_deg", "distance_traveled_km", "ranked_vessels"} <= data.keys()
    metrics = client.get("/metrics").text
    for name in ("requests_total", "errors_total", "inference_seconds_sum", "inference_seconds_count"):
        assert name in metrics
