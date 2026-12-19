import numpy as np
import pytest
import torch
from PIL import Image

from dataset import OilSpillDataset
from evaluate import counts, detection_metrics, pixel_metrics, summarize


@pytest.mark.parametrize("truth,pred,expected", [
    ([1, 0], [1, 0], (1, 1, 1, 1, 1)),
    ([1, 0], [0, 1], (0, 0, 0, 0, 0)),
    ([0, 0], [1, 0], (0, 0, 0, 0, 0.5)),
    ([1, 0], [0, 0], (0, 0, 0, 0, 0.5)),
    ([0, 0], [0, 0], (1, 1, 0, 0, 1)),
    ([1, 1, 0], [1, 0, 0], (0.5, 2/3, 1, 0.5, 2/3)),
])
def test_pixels(truth, pred, expected):
    scores = pixel_metrics(*counts(truth, pred))
    assert scores == pytest.approx(dict(zip(
        ("iou", "dice", "precision", "recall", "accuracy"), expected)))


def test_pooling():
    rows = [counts([1, 1], [1, 1]), counts([0, 0], [1, 0])]
    result = summarize(rows, 0)
    assert result["pooled"]["dice"] == pytest.approx(0.8)
    assert result["per_image_mean"]["dice"] == 0.5


def test_detection_strict_area():
    rows = [counts(y, p) for y in ([1, 0], [0, 0]) for p in ([1, 1], [1, 0])]
    assert detection_metrics(rows, 1) == dict(
        tp=1, fp=1, fn=1, tn=1, clean=2, precision=0.5, recall=0.5,
        false_alarm_rate=0.5)
    assert detection_metrics(rows[:2], 1)["false_alarm_rate"] is None


def test_center_crop(tmp_path, monkeypatch):
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    image = np.arange(48, dtype=np.uint8).reshape(6, 8) ** 2
    mask = (image > 100).astype(np.uint8) * 255
    Image.fromarray(image).save(images / "sample.png")
    Image.fromarray(mask).save(masks / "sample.png")
    data = OilSpillDataset(images, masks, patch_size=4, augment=True, deterministic=True)
    for name in ("rand", "randint"):
        monkeypatch.setattr(np.random, name, lambda *args: pytest.fail("Unexpected randomness"))
    x, y = data[0]
    again_x, again_y = data[0]
    assert torch.equal(x, again_x) and torch.equal(y, again_y)
    center = image[1:5, 2:6].astype(np.float32)
    np.testing.assert_allclose(x[0].numpy(), (center - center.mean()) / (center.std() + 1e-6))
    np.testing.assert_array_equal(y[0].numpy(), mask[1:5, 2:6] > 127)
