
#!/usr/bin/env python3
"""Analyze IMD gridded Tmax heat indicators for May 2015."""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt


INPUT_FILE = Path("data/imd_tmax_2015.nc")
OUTPUT_DIR = Path("data/imd_visualizations")

START_DATE = "2015-05-01"
END_DATE = "2015-05-31"

THRESHOLDS = [40, 45, 47]


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ds = xr.open_dataset(INPUT_FILE)

    tmax = ds["tmax"].sel(
        time=slice(START_DATE, END_DATE)
    )

    # Count valid grid cells.
    valid = np.isfinite(tmax)

    rows = []

    for threshold in THRESHOLDS:

        exceeded = tmax >= threshold

        for i, timestamp in enumerate(tmax.time.values):

            daily = exceeded.isel(time=i)

            rows.append({
                "date": pd.Timestamp(timestamp),
                "threshold_C": threshold,
                "grid_cells_exceeding": int(daily.sum()),
                "valid_grid_cells": int(
                    valid.isel(time=i).sum()
                ),
                "percentage_exceeding": (
                    float(daily.sum() / valid.isel(time=i).sum() * 100)
                )
            })

    summary = pd.DataFrame(rows)

    summary_file = OUTPUT_DIR / "imd_heatwave_threshold_summary.csv"
    summary.to_csv(summary_file, index=False)

    print("\nDaily threshold summary:")
    print(summary.to_string(index=False))

    # ------------------------------------------------
    # Consecutive days at or above 45 degrees
    # ------------------------------------------------

    above_45 = tmax >= 45

    # Missing observations must not count as exceedances.
    above_45 = above_45 & valid

    # Count consecutive true days at each grid cell.
    values = above_45.values
    max_consecutive = np.zeros(
        values.shape[1:],
        dtype=np.int16
    )
    current = np.zeros_like(max_consecutive)

    for day in range(values.shape[0]):

        current = np.where(
            values[day],
            current + 1,
            0
        )

        max_consecutive = np.maximum(
            max_consecutive,
            current
        )

    # Missing grid cells are represented separately.
    all_missing = ~valid.any(dim="time").values
    max_consecutive = max_consecutive.astype(float)
    max_consecutive[all_missing] = np.nan

    persistence = xr.DataArray(
        max_consecutive,
        coords={
            "latitude": tmax.latitude,
            "longitude": tmax.longitude
        },
        dims=["latitude", "longitude"],
        name="max_consecutive_days_above_45C"
    )

    persistence_file = (
        OUTPUT_DIR / "imd_tmax_45C_persistence.nc"
    )

    persistence.to_dataset().to_netcdf(persistence_file)

    # ------------------------------------------------
    # Plot persistence map
    # ------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 8))

    image = ax.pcolormesh(
        persistence.longitude,
        persistence.latitude,
        persistence.values,
        shading="auto",
        cmap="viridis",
        vmin=0,
        vmax=7
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Maximum consecutive days with Tmax >= 45°C"
    )

    ax.set_title(
        "IMD Tmax Persistence: May 2015"
    )

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")

    plot_file = (
        OUTPUT_DIR / "imd_tmax_45C_persistence.png"
    )

    plt.savefig(plot_file, dpi=180, bbox_inches="tight")
    plt.close()

    print("\nSaved:")
    print(summary_file)
    print(persistence_file)
    print(plot_file)

    # ------------------------------------------------
    # Final week: cells with at least two consecutive
    # days >= 45 C
    # ------------------------------------------------

    last_week = tmax.sel(
        time=slice("2015-05-25", "2015-05-31")
    )

    last_week_exceeded = (
        (last_week >= 45) & np.isfinite(last_week)
    )

    # Count maximum consecutive days during last week.
    week_values = last_week_exceeded.values

    week_current = np.zeros(
        week_values.shape[1:],
        dtype=np.int16
    )
    week_max = np.zeros_like(week_current)

    for day in range(week_values.shape[0]):

        week_current = np.where(
            week_values[day],
            week_current + 1,
            0
        )

        week_max = np.maximum(week_max, week_current)

    print(
        "\nGrid cells with at least 2 consecutive days "
        "at or above 45°C during May 25-31:",
        int((week_max >= 2).sum())
    )

    ds.close()


if __name__ == "__main__":
    main()
