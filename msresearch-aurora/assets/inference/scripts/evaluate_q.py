
#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

# Update these paths if your filenames differ.
FORECAST_FILE = Path(
    "../india-example/data/india_june8_forecast_q1000_num_steps_4.nc"
)
ACTUAL_FILE = Path(
    "../india-example/data/india_june8_q1000_actual.nc"
)

OUTPUT_DIR = Path("../india-example/data/q_evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def calculate_metrics(pred, actual):
    """Calculate metrics using valid grid-cell pairs only."""
    pred = np.asarray(pred).ravel()
    actual = np.asarray(actual).ravel()

    mask = np.isfinite(pred) & np.isfinite(actual)
    pred = pred[mask]
    actual = actual[mask]

    error = pred - actual

    rmse = np.sqrt(np.mean(error ** 2))
    mae = np.mean(np.abs(error))
    bias = np.mean(error)

    if len(pred) > 1 and np.std(pred) > 0 and np.std(actual) > 0:
        corr = np.corrcoef(pred, actual)[0, 1]
    else:
        corr = np.nan

    return rmse, mae, bias, corr, len(pred)


# Load datasets
ds_forecast = xr.open_dataset(FORECAST_FILE)
ds_actual = xr.open_dataset(ACTUAL_FILE)

print("Forecast variables:", list(ds_forecast.data_vars))
print("Actual variables:", list(ds_actual.data_vars))

# Extract forecast q.
forecast_q = ds_forecast["q"]

# Extract actual q at 1000 hPa.
actual_q = ds_actual["q"]
if "pressure_level" in actual_q.dims:
    actual_q = actual_q.sel(pressure_level=1000)

actual_q = actual_q.squeeze(drop=True)

# Convert both datasets to g/kg for easier interpretation.
forecast_q = forecast_q * 1000.0
actual_q = actual_q * 1000.0

# Ensure matching coordinates. No interpolation is performed.
forecast_q, actual_q = xr.align(
    forecast_q, actual_q, join="exact"
)

# Match the forecast timestamps to the actual observations.
actual_q = actual_q.sel(valid_time=forecast_q.valid_time)

print("\nForecast shape:", forecast_q.shape)
print("Actual shape:", actual_q.shape)
print("Forecast times:", forecast_q.valid_time.values)


# Metrics and plotting for all forecast steps.
all_pred = []
all_actual = []
plot_data = []

print("\nSpecific Humidity Evaluation at 1000 hPa")
print("Units: g/kg")
print("-" * 85)
print(
    f"{'Step':<8}{'Valid time':<24}"
    f"{'RMSE':>10}{'MAE':>10}{'Bias':>10}{'Corr':>10}{'N':>8}"
)
print("-" * 85)

for i in range(forecast_q.sizes["valid_time"]):

    pred = forecast_q.isel(valid_time=i).values
    actual = actual_q.isel(valid_time=i).values

    rmse, mae, bias, corr, n = calculate_metrics(pred, actual)

    valid_time = str(forecast_q.valid_time.values[i])

    print(
        f"{i + 1:<8}{valid_time:<24}"
        f"{rmse:>10.4f}{mae:>10.4f}"
        f"{bias:>10.4f}{corr:>10.4f}{n:>8}"
    )

    all_pred.append(pred.ravel())
    all_actual.append(actual.ravel())

    # Store data for combined plotting.
    plot_data.append({
        "prediction": pred,
        "actual": actual,
        "error": pred - actual,
        "valid_time": valid_time,
    })


# --------------------------------------------------
# Create one figure containing all four forecast steps
# --------------------------------------------------

n_steps = len(plot_data)

fig, axes = plt.subplots(
    n_steps, 3,
    figsize=(18, 5 * n_steps),
    squeeze=False
)

for i, step in enumerate(plot_data):

    pred = step["prediction"]
    actual = step["actual"]
    error = step["error"]
    valid_time = step["valid_time"]

    # Use the same color scale for forecast and actual
    # within each forecast step.
    vmin = np.nanmin([np.nanmin(pred), np.nanmin(actual)])
    vmax = np.nanmax([np.nanmax(pred), np.nanmax(actual)])

    # Symmetric error color scale.
    error_limit = np.nanmax(np.abs(error))
    if not np.isfinite(error_limit) or error_limit == 0:
        error_limit = 1e-8

    # Aurora forecast
    im0 = axes[i, 0].pcolormesh(
        forecast_q.longitude,
        forecast_q.latitude,
        pred,
        shading="auto",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )
    axes[i, 0].set_title(
        f"Aurora Forecast — Step {i + 1}\n{valid_time}"
    )
    fig.colorbar(im0, ax=axes[i, 0], label="q (g/kg)")

    # ERA5 actual
    im1 = axes[i, 1].pcolormesh(
        actual_q.longitude,
        actual_q.latitude,
        actual,
        shading="auto",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )
    axes[i, 1].set_title(
        f"ERA5 Actual — Step {i + 1}\n{valid_time}"
    )
    fig.colorbar(im1, ax=axes[i, 1], label="q (g/kg)")

    # Forecast error
    im2 = axes[i, 2].pcolormesh(
        forecast_q.longitude,
        forecast_q.latitude,
        error,
        shading="auto",
        cmap="RdBu_r",
        vmin=-error_limit,
        vmax=error_limit,
    )
    axes[i, 2].set_title(
        f"Forecast Error — Step {i + 1}\n{valid_time}"
    )
    fig.colorbar(im2, ax=axes[i, 2], label="Error (g/kg)")

    for ax in axes[i]:
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")


fig.suptitle(
    "Aurora Specific Humidity Forecast Evaluation at 1000 hPa",
    fontsize=16,
    y=1.002,
)

fig.tight_layout()

output_file = OUTPUT_DIR / "q_comparison_all_steps.png"

fig.savefig(
    output_file,
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)

print(f"\nCombined plot saved: {output_file}")


# --------------------------------------------------
# Overall metrics
# --------------------------------------------------

all_pred = np.concatenate(all_pred)
all_actual = np.concatenate(all_actual)

rmse, mae, bias, corr, n = calculate_metrics(
    all_pred, all_actual
)

print("-" * 85)
print(
    f"{'Overall':<32}"
    f"{rmse:>10.4f}{mae:>10.4f}"
    f"{bias:>10.4f}{corr:>10.4f}{n:>8}"
)

print(f"\nPlots saved in: {OUTPUT_DIR}")

ds_forecast.close()
ds_actual.close()
