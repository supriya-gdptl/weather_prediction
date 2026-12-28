
#!/usr/bin/env python3

"""Compare Aurora daily Tmax against IMD gridded daily Tmax."""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


AURORA_FILE = Path("data/aurora_daily_tmax_may26_31.nc")
IMD_FILE = Path("data/imd_tmax_2015.nc")

OUTPUT_DIR = Path("data/validation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def calculate_metrics(observed, predicted):

    valid = np.isfinite(observed) & np.isfinite(predicted)

    obs = observed[valid]
    pred = predicted[valid]

    if len(obs) == 0:
        return {
            "N": 0,
            "RMSE": np.nan,
            "MAE": np.nan,
            "Bias": np.nan,
            "Correlation": np.nan,
        }

    error = pred - obs

    correlation = (
        np.corrcoef(obs, pred)[0, 1]
        if len(obs) > 1
        and np.std(obs) > 0
        and np.std(pred) > 0
        else np.nan
    )

    return {
        "N": len(obs),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "MAE": np.mean(np.abs(error)),
        "Bias": np.mean(error),
        "Correlation": correlation,
    }


def threshold_metrics(observed, predicted, threshold):

    valid = np.isfinite(observed) & np.isfinite(predicted)

    obs_event = observed[valid] >= threshold
    pred_event = predicted[valid] >= threshold

    hits = np.sum(obs_event & pred_event)
    misses = np.sum(obs_event & ~pred_event)
    false_alarms = np.sum(~obs_event & pred_event)
    correct_negatives = np.sum(~obs_event & ~pred_event)

    precision = (
        hits / (hits + false_alarms)
        if hits + false_alarms > 0 else np.nan
    )

    recall = (
        hits / (hits + misses)
        if hits + misses > 0 else np.nan
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if np.isfinite(precision)
        and np.isfinite(recall)
        and precision + recall > 0
        else np.nan
    )

    return {
        "Threshold_C": threshold,
        "N": np.sum(valid),
        "Hits": hits,
        "Misses": misses,
        "False_alarms": false_alarms,
        "Correct_negatives": correct_negatives,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


def print_extreme_location(data, label, find_max=False):

    values = data.values

    index = (
        np.nanargmax(values)
        if find_max
        else np.nanargmin(values)
    )

    time_idx, lat_idx, lon_idx = np.unravel_index(
        index, values.shape
    )

    print(f"\n{label}")

    print("Value:", float(values[time_idx, lat_idx, lon_idx]))
    print("Date:", str(data.time.values[time_idx]))
    print("Latitude:", float(data.latitude.values[lat_idx]))
    print("Longitude:", float(data.longitude.values[lon_idx]))


def main():

    print("Loading datasets...")

    aurora_ds = xr.open_dataset(AURORA_FILE)
    imd_ds = xr.open_dataset(IMD_FILE)

    aurora = aurora_ds["tmax"]
    imd = imd_ds["tmax"]

    # Select exactly the dates and coordinates in the
    # Aurora output. No interpolation is performed.
    imd_common = imd.sel(
        time=aurora.time,
        latitude=aurora.latitude,
        longitude=aurora.longitude,
    )

    xr.align(aurora, imd_common, join="exact")

    predicted = aurora.values
    observed = imd_common.values

    print("\n===== DATA SUMMARY =====")
    print("Aurora shape:", predicted.shape)
    print("IMD shape:", observed.shape)
    print("Dates:", aurora.time.values)

    print(
        "Aurora valid cells:",
        np.isfinite(predicted).sum(),
    )

    print(
        "IMD valid cells:",
        np.isfinite(observed).sum(),
    )

    print(
        "Common valid cells:",
        (
            np.isfinite(predicted)
            & np.isfinite(observed)
        ).sum(),
    )

    # Overall metrics across all six days and common cells.
    overall = calculate_metrics(observed, predicted)

    print("\n===== OVERALL METRICS =====")

    for key, value in overall.items():
        print(f"{key}: {value}")

    # Metrics for individual dates.
    daily_results = []

    print("\n===== DAILY METRICS =====")

    for i, date in enumerate(aurora.time.values):

        metrics = calculate_metrics(
            observed[i],
            predicted[i],
        )

        metrics["Date"] = str(date)[:10]
        daily_results.append(metrics)

        print(
            f"{str(date)[:10]} | "
            f"N={metrics['N']} | "
            f"RMSE={metrics['RMSE']:.3f} | "
            f"MAE={metrics['MAE']:.3f} | "
            f"Bias={metrics['Bias']:.3f} | "
            f"Correlation={metrics['Correlation']:.3f}"
        )

    daily_df = pd.DataFrame(daily_results)

    daily_df.to_csv(
        OUTPUT_DIR / "daily_metrics.csv",
        index=False,
    )

    # Exploratory absolute-temperature thresholds.
    threshold_results = []

    print("\n===== EXPLORATORY THRESHOLD METRICS =====")

    for threshold in [40.0, 45.0]:

        metrics = threshold_metrics(
            observed,
            predicted,
            threshold,
        )

        threshold_results.append(metrics)

        print(f"\nThreshold: {threshold} C")

        for key, value in metrics.items():
            print(f"{key}: {value}")

    threshold_df = pd.DataFrame(threshold_results)

    threshold_df.to_csv(
        OUTPUT_DIR / "threshold_metrics.csv",
        index=False,
    )

    # Inspect extreme forecast values.
    print_extreme_location(
        aurora,
        "Aurora minimum Tmax",
        find_max=False,
    )

    print_extreme_location(
        aurora,
        "Aurora maximum Tmax",
        find_max=True,
    )

    print_extreme_location(
        imd_common,
        "IMD minimum Tmax",
        find_max=False,
    )

    print_extreme_location(
        imd_common,
        "IMD maximum Tmax",
        find_max=True,
    )

    print("\nSaved metrics to:", OUTPUT_DIR)

    aurora_ds.close()
    imd_ds.close()


if __name__ == "__main__":
    main()
