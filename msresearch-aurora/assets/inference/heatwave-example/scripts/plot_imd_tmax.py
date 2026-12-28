
#!/usr/bin/env python3
"""Visualize IMD daily maximum temperature for May 2015."""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt


INPUT_FILE = Path("data/imd_tmax_2015.nc")
OUTPUT_DIR = Path("data/imd_visualizations")

START_DATE = "2015-05-01"
END_DATE = "2015-05-31"

VARIABLE = "tmax"


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ds = xr.open_dataset(INPUT_FILE)

    if VARIABLE not in ds:
        raise KeyError(f"Variable {VARIABLE} not found in {INPUT_FILE}")

    may = ds[VARIABLE].sel(
        time=slice(START_DATE, END_DATE)
    )

    if may.sizes["time"] != 31:
        raise ValueError(
            f"Expected 31 May records, found {may.sizes['time']}"
        )

    # Use one common color scale for every daily map.
    values = may.values
    valid = values[np.isfinite(values)]

    vmin, vmax = np.nanpercentile(valid, [2, 98])

    print(f"May temperature range: {valid.min():.2f} to "
          f"{valid.max():.2f} °C")
    print(f"Plot color scale: {vmin:.2f} to {vmax:.2f} °C")

    lats = may.latitude.values
    lons = may.longitude.values

    # -----------------------------------------------
    # Figure 1: All 31 days of May
    # -----------------------------------------------

    fig, axes = plt.subplots(
        5, 7,
        figsize=(19, 13),
        constrained_layout=True
    )

    image = None

    for i, ax in enumerate(axes.flat):

        if i >= may.sizes["time"]:
            ax.axis("off")
            continue

        daily = may.isel(time=i)

        image = ax.pcolormesh(
            lons,
            lats,
            daily.values,
            shading="auto",
            cmap="inferno",
            vmin=vmin,
            vmax=vmax
        )

        date = pd.Timestamp(daily.time.values)

        ax.set_title(date.strftime("%d %b"), fontsize=9)
        ax.set_xlabel("Lon", fontsize=8)
        ax.set_ylabel("Lat", fontsize=8)
        ax.tick_params(labelsize=7)

    fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        label="Daily maximum temperature (°C)",
        shrink=0.85
    )

    fig.suptitle(
        "IMD Daily Maximum Temperature — May 2015",
        fontsize=15
    )

    output1 = OUTPUT_DIR / "imd_tmax_may_2015.png"

    fig.savefig(output1, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("\nSaved:", output1)

    # -----------------------------------------------
    # Figure 2: Last week of May (25-31)
    # -----------------------------------------------

    last_week = may.sel(
        time=slice("2015-05-25", "2015-05-31")
    )

    fig, axes = plt.subplots(
        4, 2,
        figsize=(12, 16),
        constrained_layout=True
    )

    for i, ax in enumerate(axes.flat):

        if i >= last_week.sizes["time"]:
            ax.axis("off")
            continue

        daily = last_week.isel(time=i)

        image = ax.pcolormesh(
            lons,
            lats,
            daily.values,
            shading="auto",
            cmap="inferno",
            vmin=vmin,
            vmax=vmax
        )

        date = pd.Timestamp(daily.time.values)

        ax.set_title(
            date.strftime("%d %B %Y"),
            fontsize=11
        )
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")

    fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        label="Daily maximum temperature (°C)",
        shrink=0.85
    )

    fig.suptitle(
        "IMD Daily Maximum Temperature — 25–31 May 2015",
        fontsize=15
    )

    output2 = OUTPUT_DIR / "imd_tmax_last_week_may_2015.png"

    fig.savefig(output2, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", output2)

    # -----------------------------------------------
    # Daily summary statistics
    # -----------------------------------------------

    summary = pd.DataFrame({
        "date": pd.to_datetime(may.time.values),
        "mean_tmax_C": may.mean(
            dim=["latitude", "longitude"],
            skipna=True
        ).values,
        "max_tmax_C": may.max(
            dim=["latitude", "longitude"],
            skipna=True
        ).values,
        "min_tmax_C": may.min(
            dim=["latitude", "longitude"],
            skipna=True
        ).values,
        "valid_grid_cells": np.isfinite(values).sum(axis=(1, 2))
    })

    csv_file = OUTPUT_DIR / "imd_tmax_may_2015_summary.csv"

    summary.to_csv(csv_file, index=False)

    print("\nDaily summary:")
    print(summary.to_string(index=False))

    print("\nSaved:", csv_file)

    ds.close()


if __name__ == "__main__":
    main()
