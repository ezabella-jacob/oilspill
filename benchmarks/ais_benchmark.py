"""Run from the repository root with python -m benchmarks.ais_benchmark."""
import argparse
from time import perf_counter

import numpy as np
import pandas as pd

from ais_correlation import find_candidate_vessels, haversine_km


def old_candidates(ais_df, origin_lat, origin_lon, event_time,
                            time_window_hours=24, search_radius_km=50):
    """
    Filters AIS records to vessels present near the estimated spill origin
    within a time window, then computes per-vessel features for ranking.
    """
    window_start = event_time - pd.Timedelta(hours=time_window_hours)
    window_end = event_time + pd.Timedelta(hours=time_window_hours)

    nearby = ais_df[
        (ais_df["BaseDateTime"] >= window_start) &
        (ais_df["BaseDateTime"] <= window_end)
    ].copy()

    if nearby.empty:
        return pd.DataFrame()

    nearby["distance_km"] = nearby.apply(
        lambda r: haversine_km(origin_lat, origin_lon, r["LAT"], r["LON"]), axis=1
    )
    nearby = nearby[nearby["distance_km"] <= search_radius_km]

    if nearby.empty:
        return pd.DataFrame()

    results = []
    for mmsi, group in nearby.groupby("MMSI"):
        closest = group.loc[group["distance_km"].idxmin()]
        time_diff_hours = abs((closest["BaseDateTime"] - event_time).total_seconds()) / 3600

        results.append({
            "MMSI": mmsi,
            "VesselName": closest.get("VesselName", "Unknown"),
            "VesselType": closest.get("VesselType", "Unknown"),
            "closest_distance_km": closest["distance_km"],
            "time_diff_hours": time_diff_hours,
            "speed_at_closest_knots": closest.get("SOG", np.nan),
            "course_at_closest_deg": closest.get("COG", np.nan),
            "num_positions_in_window": len(group),
        })

    return pd.DataFrame(results).sort_values("closest_distance_km").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", "-n", type=int, default=1_000_000)
    n = parser.parse_args().rows
    if n < 1:
        parser.error("rows must be positive")
    rng = np.random.default_rng(42)
    event = pd.Timestamp("2020-01-01")
    frame = pd.DataFrame({
        "MMSI": rng.integers(0, 1000, n),
        "BaseDateTime": event + pd.to_timedelta(rng.integers(-86400, 86401, n), unit="s"),
        "LAT": rng.uniform(29, 31, n),
        "LON": rng.uniform(-96, -94, n),
    })
    times = []
    outputs = []
    for method in (old_candidates, find_candidate_vessels):
        start = perf_counter()
        outputs.append(method(frame, 30, -95, event))
        times.append(perf_counter() - start)
        print(f"{method.__name__} ({n:,} rows): {times[-1]:.4f}s")
    pd.testing.assert_frame_equal(*outputs, check_exact=False, atol=1e-9, rtol=1e-10)
    print(f"Speedup: {times[0] / times[1]:.2f}x")


if __name__ == "__main__":
    main()
