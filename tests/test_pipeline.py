import numpy as np
import pandas as pd
import pytest
import torch

from ais_correlation import find_candidate_vessels
from benchmarks.ais_benchmark import old_candidates
from characterize_spill import characterize_spill
from drift_model import estimate_drift, move_point, backtrack_origin
from pipeline import predict_mask
from rank_vessels import score_vessels


def test_drift():
    assert estimate_drift(0, 0, 0, 0)[0] == 0
    assert estimate_drift(10, 0, 0, 0) == pytest.approx((0.3, 20))
    assert move_point(0, 0, 1, 0, 1) == pytest.approx((3600 / 111320, 0))
    observed = move_point(30, -95, 2, 90, 1)
    assert observed[1] > -95
    result = backtrack_origin(*observed, 0, 0, 2, 90, 1)
    assert result["estimated_origin"] == pytest.approx((30, -95))
    assert result["total_distance_traveled_km"] == pytest.approx(7.2)


def test_ranking():
    frame = pd.DataFrame(dict(id=["near", "far", "opposite", "unknown"],
                              closest_distance_km=[1, 40, 1, 1],
                              time_diff_hours=[1] * 4,
                              course_at_closest_deg=[90, 90, 270, np.nan]))
    result = score_vessels(frame, 90).set_index("id")
    for key in ("total_score", "course_score", "time_score", "proximity_score"):
        assert result[key].between(0, 1).all()
    assert result.loc["unknown", "course_score"] == 0.5
    scores = result.total_score
    assert scores.near > scores.far
    assert scores.near > scores.unknown > scores.opposite


def test_contours():
    mask = np.zeros((20, 20), np.uint8)
    assert characterize_spill(mask) == {"found": False}
    mask[2:8, 3:14] = 1  # OpenCV contour spans 5 by 10 between pixel centers.
    stats = characterize_spill(mask, pixel_size_m=2)
    assert stats["area_px"] == 50
    assert stats["area_m2"] == 200
    assert stats["elongation_ratio"] == pytest.approx(2)


def test_candidates():
    event = pd.Timestamp("2020-01-01")
    frame = pd.DataFrame(dict(MMSI=[1, 1, 2, 3, 4], LAT=[30.1, 30, 30.2, 45, 30],
                              LON=[-95, -95.01, -95.1, -95, -95],
                              BaseDateTime=[event] * 4 + [event + pd.Timedelta(days=2)]))
    args = frame, 30, -95, event
    pd.testing.assert_frame_equal(find_candidate_vessels(*args), old_candidates(*args),
                                  check_exact=False, atol=1e-10, rtol=1e-10)


def test_stitching():
    def edge_model(x):
        assert x.shape == (1, 1, 256, 256)
        logits = torch.full_like(x, -2)
        logits[..., :32] = 6
        return logits

    # Overlap probability is about 0.558. Averaging logits would exceed 0.7.
    for shape in [(12, 17), (481, 480)]:
        image = np.zeros(shape)
        expected = np.zeros(shape, np.uint8)
        expected[:, :32] = 1
        np.testing.assert_array_equal(predict_mask(edge_model, image, 0.7), expected)
        expected[:, 224:256] = 1
        np.testing.assert_array_equal(predict_mask(edge_model, image, 0.5), expected)
