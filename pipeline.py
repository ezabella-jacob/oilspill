import numpy as np
import torch
import pandas as pd
import segmentation_models_pytorch as smp

from dataset import OilSpillDataset
from characterize_spill import characterize_spill
from drift_model import backtrack_origin
from ais_correlation import generate_fake_ais_data, find_candidate_vessels
from rank_vessels import score_vessels


DEMO_INPUTS = {
    "geotransform": (-94.99, 0.0001, 0, 29.69, 0, -0.0001),
    "pixel_size_m": 10.0,
    "wind_speed_ms": 6.0, "wind_dir_deg": 180,
    "current_speed_ms": 0.3, "current_dir_deg": 90,
    "hours_since_release": 12,
    "event_time": pd.Timestamp("2019-05-10 12:22:54"),
    "ais_options": {"n_vessels": 5, "seed": 0},
}


def pixel_to_latlon(pixel_x, pixel_y, geotransform):
    """
    Standard GDAL-style affine geotransform:
    geotransform = (origin_lon, pixel_width_deg, 0, origin_lat, 0, -pixel_height_deg)
    This is FAKE for now (no real georeferenced scene wired up yet) - but the
    math here is exactly what you'd use with a real GeoTIFF's real geotransform,
    which you can read directly from a real Sentinel-1 product with rasterio/GDAL.
    """
    origin_lon, pixel_width, _, origin_lat, _, neg_pixel_height = geotransform
    lon = origin_lon + pixel_x * pixel_width
    lat = origin_lat + pixel_y * neg_pixel_height
    return lat, lon


def load_model(path, device):
    model = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=1, classes=1).to(device)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


@torch.inference_mode()
def predict_mask(model, array, threshold=0.5, device="cpu"):
    """Predict a grayscale scene with an eval-mode model, preserving pixel coordinates."""
    image = np.asarray(array, dtype=np.float32)
    if image.ndim != 2 or not image.size:
        raise ValueError("Expected a nonempty grayscale image")
    h, w = image.shape
    total = np.zeros_like(image)
    hits = np.zeros(image.shape, np.uint8)
    tile, stride = 256, 224
    for y in range(0, max(1, h - 32), stride):
        for x in range(0, max(1, w - 32), stride):
            patch = image[y:y + tile, x:x + tile]
            ph, pw = patch.shape
            patch = (patch - patch.mean()) / (patch.std() + 1e-6)
            padded = np.pad(patch, ((0, tile - ph), (0, tile - pw)), mode="edge")
            tensor = torch.from_numpy(padded)[None, None].to(device)
            prob = model(tensor).sigmoid()[0, 0, :ph, :pw].cpu().numpy()
            total[y:y + ph, x:x + pw] += prob
            hits[y:y + ph, x:x + pw] += 1
    total /= hits
    return (total >= threshold).astype(np.uint8)


def run_pipeline(mask_binary, event_time, geotransform,
                 wind_speed_ms, wind_dir_deg, current_speed_ms, current_dir_deg,
                 hours_since_release, pixel_size_m, ais_options, min_area=100):
    if np.count_nonzero(mask_binary) <= min_area:
        return None

    # --- Stage 2: characterize (pixel space) ---
    stats = characterize_spill(mask_binary, pixel_size_m=pixel_size_m)
    if not stats["found"]:
        return

    # --- Bridge: pixel centroid -> real-world lat/lon (FAKE geotransform for now) ---
    cx_px, cy_px = stats["centroid_px"]
    origin_lat, origin_lon = pixel_to_latlon(cx_px, cy_px, geotransform)

    # --- Stage 3: drift / backtrack ---
    drift_result = backtrack_origin(
        origin_lat, origin_lon, wind_speed_ms, wind_dir_deg,
        current_speed_ms, current_dir_deg, hours_since_release,
    )
    est_origin_lat, est_origin_lon = drift_result["estimated_origin"]

    # --- Stage 4: AIS correlation (fake data for now - swap for real CSV later) ---
    fake_ais = generate_fake_ais_data(est_origin_lat, est_origin_lon, event_time, **ais_options)
    candidates = find_candidate_vessels(fake_ais, est_origin_lat, est_origin_lon, event_time)
    if candidates.empty:
        return

    # --- Stage 5: rank ---
    ranked = score_vessels(candidates, estimated_drift_dir_deg=drift_result["drift_direction_deg"])

    return {
        "spill_detected": True,
        "area_km2": stats["area_km2"],
        "centroid_latlon": [origin_lat, origin_lon],
        "estimated_origin_latlon": [est_origin_lat, est_origin_lon],
        "drift_direction_deg": drift_result["drift_direction_deg"],
        "distance_traveled_km": drift_result["total_distance_traveled_km"],
        "ranked_vessels": ranked.to_dict(orient="records"),
    }


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_ds = OilSpillDataset(
        r"C:\Users\ezabe\Downloads\dataset\test\sentinel\image",
        r"C:\Users\ezabe\Downloads\dataset\test\sentinel\label",
        patch_size=256,
        augment=False,
    )
    img, _ = test_ds[0]  # the S-shaped slick sample from earlier - our best case

    import logging
    logging.basicConfig(level=logging.INFO)
    mask = predict_mask(load_model("best_unet.pth", device), img[0].numpy(), device=device)
    logging.info("%s", run_pipeline(mask, **DEMO_INPUTS))
