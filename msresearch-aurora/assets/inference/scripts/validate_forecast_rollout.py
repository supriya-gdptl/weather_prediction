#!/usr/bin/env python3
"""Validate all Aurora forecast steps against ERA5 observations.

Computes RMSE, MAE, bias, and correlation for each lead time and
for all forecast steps combined. No spatial interpolation is performed:
forecast and observation grids must match exactly.

Usage:
    python validate_forecast.py \
        --forecast data/norway_june8_forecast.nc \
        --observations data/norway_june8_observations.nc \
        --variable t2m \
        --plot data/norway_june8_comparison.png
"""

from __future__ import annotations

import argparse
import numpy as np


def _get_time_dim(da):
    """Return the time dimension, if present."""
    for name in ("valid_time", "time", "forecast_time"):
        if name in da.dims:
            return name

    # Fallback: identify the non-spatial dimension.
    other_dims = [
        d for d in da.dims
        if d not in ("latitude", "longitude", "lat", "lon")
    ]
    return other_dims[0] if other_dims else None


def _check_same_grid(pred, obs):
    """Fail rather than interpolate if latitude/longitude grids differ."""
    for names in (("latitude", "lat"), ("longitude", "lon")):
        pred_name = next((n for n in names if n in pred.coords), None)
        obs_name = next((n for n in names if n in obs.coords), None)

        if pred_name is None or obs_name is None:
            raise ValueError(
                "Could not find latitude/longitude coordinates in both files."
            )

        if not np.array_equal(
            pred[pred_name].values, obs[obs_name].values
        ):
            raise ValueError(
                f"{pred_name}/{obs_name} coordinates do not match. "
                "No interpolation is performed. Put both datasets on "
                "the same grid before validation."
            )


def _metrics(pred_vals, obs_vals):
    """Calculate metrics using only finite prediction/observation pairs."""
    pred = np.asarray(pred_vals).ravel()
    obs = np.asarray(obs_vals).ravel()

    mask = np.isfinite(pred) & np.isfinite(obs)
    pred = pred[mask]
    obs = obs[mask]

    if pred.size == 0:
        raise ValueError("No valid overlapping prediction/observation values.")

    diff = pred - obs

    corr = (
        float(np.corrcoef(pred, obs)[0, 1])
        if pred.size > 1 and np.std(pred) > 0 and np.std(obs) > 0
        else float("nan")
    )

    return {
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "mae": float(np.mean(np.abs(diff))),
        "bias": float(np.mean(diff)),
        "correlation": corr,
        "n": int(pred.size),
        "pred": pred,
        "obs": obs,
    }


def _plot(steps, output_path):
    """Plot forecast, observation, and error for every lead time."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        len(steps), 3, figsize=(15, 4 * len(steps)), squeeze=False
    )

    for i, step in enumerate(steps):
        pred = step["prediction"]
        obs = step["observation"]

        pred.plot(ax=axes[i, 0])
        axes[i, 0].set_title(f"Aurora forecast — {step['label']}")

        obs.plot(ax=axes[i, 1])
        axes[i, 1].set_title(f"ERA5 observation — {step['label']}")

        (pred - obs).plot(ax=axes[i, 2], cmap="RdBu_r")
        axes[i, 2].set_title(f"Forecast error — {step['label']}")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot saved to {output_path}")


def validate_forecast(
    forecast_path,
    observation_path,
    variable="t2m",
    plot_path=None,
    step_hours=6,
):
    import xarray as xr

    with xr.open_dataset(forecast_path) as pred_ds, \
         xr.open_dataset(observation_path) as obs_ds:

        if variable not in pred_ds or variable not in obs_ds:
            raise KeyError(
                f"'{variable}' must exist in both files. "
                f"Forecast variables: {list(pred_ds.data_vars)}; "
                f"observation variables: {list(obs_ds.data_vars)}"
            )

        pred_da = pred_ds[variable]
        obs_da = obs_ds[variable]

        # Check the spatial grids before doing any calculations.
        _check_same_grid(pred_da, obs_da)

        pred_time_dim = _get_time_dim(pred_da)
        obs_time_dim = _get_time_dim(obs_da)

        n_steps = pred_da.sizes[pred_time_dim] if pred_time_dim else 1

        if obs_time_dim and obs_da.sizes[obs_time_dim] < n_steps:
            raise ValueError(
                f"Forecast has {n_steps} steps but observations have only "
                f"{obs_da.sizes[obs_time_dim]} steps."
            )

        steps = []
        all_pred = []
        all_obs = []

        print(f"\nVariable: {variable}")
        print(f"Forecast steps: {n_steps}")
        print("Spatial interpolation: none (grids must match)")

        for i in range(n_steps):
            if pred_time_dim:
                pred_step = pred_da.isel({pred_time_dim: i}, drop=True)
                forecast_time = (
                    pred_da[pred_time_dim].values[i]
                    if pred_time_dim in pred_da.coords else None
                )
            else:
                pred_step = pred_da
                forecast_time = None

            if obs_time_dim:
                if forecast_time is not None and obs_time_dim in obs_da.coords:
                    obs_times = obs_da[obs_time_dim].values
                    matches = np.where(obs_times == forecast_time)[0]
                    if len(matches) != 1:
                        raise ValueError(
                            f"Expected one ERA5 observation at {forecast_time}, "
                            f"found {len(matches)}. Check valid-time alignment."
                        )
                    obs_step = obs_da.isel(
                        {obs_time_dim: int(matches[0])}, drop=True
                    )
                else:
                    obs_step = obs_da.isel({obs_time_dim: i}, drop=True)
            else:
                obs_step = obs_da

            # Exact alignment only. This does not interpolate or regrid.
            pred_step, obs_step = xr.align(
                pred_step, obs_step, join="exact", copy=False
            )

            result = _metrics(pred_step.values, obs_step.values)
            lead_hours = (i + 1) * step_hours
            timestamp = str(forecast_time) if forecast_time is not None else ""
            label = f"Step {i + 1} ({lead_hours}h)"
            if timestamp:
                label += f" — {timestamp}"

            print(
                f"  {label}: "
                f"RMSE: {result['rmse']:.4f} | "
                f"MAE: {result['mae']:.4f} | "
                f"Bias: {result['bias']:.4f} | "
                f"Corr: {result['correlation']:.4f} | "
                f"N: {result['n']}"
            )

            all_pred.append(result["pred"])
            all_obs.append(result["obs"])
            steps.append({
                "prediction": pred_step,
                "observation": obs_step,
                "label": label,
            })

        # Pool all valid grid cells from all lead times.
        overall = _metrics(
            np.concatenate(all_pred),
            np.concatenate(all_obs),
        )

        print("\nOverall metrics across all forecast steps:")
        print(f"  RMSE: {overall['rmse']:.4f}")
        print(f"  MAE:  {overall['mae']:.4f}")
        print(f"  Bias: {overall['bias']:.4f}")
        print(f"  Corr: {overall['correlation']:.4f}")
        print(f"  N:    {overall['n']}")

        if plot_path:
            _plot(steps, plot_path)

        return {
            "rmse": overall["rmse"],
            "mae": overall["mae"],
            "bias": overall["bias"],
            "correlation": overall["correlation"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", required=True, help="Aurora forecast NetCDF")
    parser.add_argument("--observations", required=True, help="ERA5 observation NetCDF")
    parser.add_argument("--variable", default="t2m")
    parser.add_argument("--plot", default=None, help="Save four-step comparison plot")
    parser.add_argument("--step-hours", type=int, default=6)
    args = parser.parse_args()

    validate_forecast(
        args.forecast,
        args.observations,
        variable=args.variable,
        plot_path=args.plot,
        step_hours=args.step_hours,
    )


if __name__ == "__main__":
    main()
