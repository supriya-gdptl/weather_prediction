
#!/usr/bin/env python3

"""Plot Aurora daily Tmax against IMD daily Tmax.

Creates a six-row, three-column comparison:
1. Aurora prediction
2. IMD observation
3. Prediction error (Aurora - IMD)

No spatial interpolation is performed.
"""

from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


AURORA_FILE = Path("data/aurora_daily_tmax_may26_31.nc")
IMD_FILE = Path("data/imd_tmax_2015.nc")

OUTPUT_FILE = Path(
    "data/validation/aurora_vs_imd_daily_tmax_may26_31.png"
)


def plot_comparison():

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with xr.open_dataset(AURORA_FILE) as pred_ds, \
         xr.open_dataset(IMD_FILE) as obs_ds:

        pred = pred_ds["tmax"]
        obs = obs_ds["tmax"]

        # Select exactly the same dates and grid coordinates.
        obs = obs.sel(
            time=pred.time,
            latitude=pred.latitude,
            longitude=pred.longitude,
        )

        # Fail if coordinates do not match exactly.
        pred, obs = xr.align(
            pred,
            obs,
            join="exact",
        )

        error = pred - obs

        dates = pred.time.values

        print("Aurora shape:", pred.shape)
        print("IMD shape:", obs.shape)
        print("Error shape:", error.shape)

        # Common temperature scale for all prediction and
        # observation maps.
        temp_min = float(
            np.nanmin([
                np.nanmin(pred.values),
                np.nanmin(obs.values),
            ])
        )

        temp_max = float(
            np.nanmax([
                np.nanmax(pred.values),
                np.nanmax(obs.values),
            ])
        )

        # Symmetric error colour scale centred at zero.
        error_limit = float(
            np.nanmax(np.abs(error.values))
        )

        print("\nTemperature colour limits:")
        print(f"{temp_min:.2f} to {temp_max:.2f} °C")

        print("\nError colour limits:")
        print(f"{-error_limit:.2f} to {error_limit:.2f} °C")

        fig, axes = plt.subplots(
            nrows=len(dates),
            ncols=3,
            figsize=(16, 4 * len(dates)),
            squeeze=False,
        )

        temp_plot = None
        error_plot = None

        for i, date in enumerate(dates):

            date_label = np.datetime_as_string(
                date,
                unit="D",
            )

            pred_values = np.ma.masked_invalid(
                pred.isel(time=i).values
            )

            obs_values = np.ma.masked_invalid(
                obs.isel(time=i).values
            )

            error_values = np.ma.masked_invalid(
                error.isel(time=i).values
            )

            lon = pred.longitude.values
            lat = pred.latitude.values

            # Aurora prediction.
            temp_plot = axes[i, 0].pcolormesh(
                lon,
                lat,
                pred_values,
                cmap="viridis",
                vmin=temp_min,
                vmax=temp_max,
                shading="auto",
            )

            axes[i, 0].set_title(
                f"Aurora predicted Tmax — {date_label}"
            )

            # IMD observation.
            axes[i, 1].pcolormesh(
                lon,
                lat,
                obs_values,
                cmap="viridis",
                vmin=temp_min,
                vmax=temp_max,
                shading="auto",
            )

            axes[i, 1].set_title(
                f"IMD observed Tmax — {date_label}"
            )

            # Prediction error: positive means Aurora is warmer.
            error_plot = axes[i, 2].pcolormesh(
                lon,
                lat,
                error_values,
                cmap="RdBu_r",
                vmin=-error_limit,
                vmax=error_limit,
                shading="auto",
            )

            axes[i, 2].set_title(
                f"Error (Aurora − IMD) — {date_label}"
            )

            for j in range(3):
                axes[i, j].set_xlabel("Longitude (°E)")
                axes[i, j].set_ylabel("Latitude (°N)")
                axes[i, j].set_aspect("equal")

        # One shared colourbar for predicted and observed Tmax.
        fig.colorbar(
            temp_plot,
            ax=axes[:, :2].ravel().tolist(),
            label="Daily Tmax (°C)",
            shrink=0.85,
            pad=0.02,
        )

        # One shared colourbar for errors.
        fig.colorbar(
            error_plot,
            ax=axes[:, 2].ravel().tolist(),
            label="Temperature error (°C)",
            shrink=0.85,
            pad=0.04,
        )

        fig.suptitle(
            "Aurora 1.5 vs IMD Daily Maximum Temperature\n"
            "India | 26–31 May 2015",
            fontsize=16,
        )

        plt.savefig(
            OUTPUT_FILE,
            dpi=150,
            bbox_inches="tight",
        )

        plt.close(fig)

    print("\nPlot saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    plot_comparison()
