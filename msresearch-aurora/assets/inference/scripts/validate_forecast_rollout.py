
#!/usr/bin/env python3
"""Evaluate every Aurora forecast lead time against ERA5 observations.

Computes RMSE, MAE, bias, and Pearson correlation:
  - separately for each forecast step
  - across all forecast steps combined

The observation grid is interpolated spatially onto the forecast grid.
Observation timestamps must match forecast timestamps exactly.

Usage:
    python validate_forecast.py \
        --forecast data/norway_june8_forecast.nc \
        --observations data/norway_june8_observations.nc \
        --variable t2m \
        --plot data/norway_june8_comparison.png

Requires: numpy, xarray, netcdf4, scipy.
Optional: matplotlib (for --plot).
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np


LAT_NAMES = ("latitude", "lat")
LON_NAMES = ("longitude", "lon")
TIME_NAMES = ("time", "valid_time", "forecast_time")


def _find_dimension(da, candidates, standard_name=None):
    """Find a dimension by name or CF standard_name."""
    for name in candidates:
        if name in da.dims:
            return name

    for dim in da.dims:
        if dim in da.coords:
            coord = da.coords[dim]
            if coord.attrs.get("standard_name") == standard_name:
                return dim

    return None


def _find_time_dimension(da):
    return _find_dimension(
        da,
        TIME_NAMES,
        standard_name="time",
    )


def _find_spatial_dimensions(da):
    lat_dim = _find_dimension(
        da, LAT_NAMES, standard_name="latitude"
    )
    lon_dim = _find_dimension(
        da, LON_NAMES, standard_name="longitude"
    )

    if lat_dim is None or lon_dim is None:
        raise ValueError(
            "Could not identify latitude/longitude dimensions. "
            f"Found dimensions: {da.dims}"
        )

    return lat_dim, lon_dim


def _calculate_metrics(pred_values, obs_values):
    """Calculate metrics over all finite, overlapping grid cells."""
    pred = np.asarray(pred_values, dtype=np.float64).ravel()
    obs = np.asarray(obs_values, dtype=np.float64).ravel()

    mask = np.isfinite(pred) & np.isfinite(obs)
    pred = pred[mask]
    obs = obs[mask]

    if pred.size == 0:
        raise ValueError("No overlapping finite prediction/observation values.")

    diff = pred - obs

    rmse = float(np.sqrt(np.mean(diff**2)))
    mae = float(np.mean(np.abs(diff)))
    bias = float(np.mean(diff))

    if pred.size > 1 and np.std(pred) > 0 and np.std(obs) > 0:
        corr = float(np.corrcoef(pred, obs)[0, 1])
    else:
        corr = float("nan")

    return {
        "rmse": rmse,
        "mae": mae,
        "bias": bias,
        "correlation": corr,
        "n": int(pred.size),
    }


def _align_observations(
    pred_da,
    obs_da,
    pred_time_dim,
    obs_time_dim,
    interp_method="linear",
):
    """Interpolate observations onto the forecast's spatial grid."""
    pred_lat, pred_lon = _find_spatial_dimensions(pred_da)
    obs_lat, obs_lon = _find_spatial_dimensions(obs_da)

    # Rename observation spatial dimensions to match forecast dimensions.
    rename_map = {}
    if obs_lat != pred_lat:
        rename_map[obs_lat] = pred_lat
    if obs_lon != pred_lon:
        rename_map[obs_lon] = pred_lon

    if rename_map:
        obs_da = obs_da.rename(rename_map)

    # Interpolate only in space, not in time.
    obs_da = obs_da.interp(
        {
            pred_lat: pred_da[pred_lat],
            pred_lon: pred_da[pred_lon],
        },
        method=interp_method,
    )

    return obs_da


def _select_observation_step(
    obs_da,
    obs_time_dim,
    forecast_time,
    step_index,
):
    """Select the observation corresponding to one forecast timestamp."""
    if obs_time_dim is None:
        # A time-independent observation field can be reused for each step.
        return obs_da

    if forecast_time is not None and obs_time_dim in obs_da.coords:
        obs_times = np.asarray(obs_da[obs_time_dim].values)
        matches = np.where(obs_times == forecast_time)[0]

        if len(matches) == 0:
            raise ValueError(
                f"No exact observation timestamp matches forecast time "
                f"{forecast_time}. Observation times include: "
                f"{obs_times[:5]}"
            )

        return obs_da.isel({obs_time_dim: int(matches[0])}, drop=True)

    # If timestamps are unavailable, fall back to matching indices.
    if step_index >= obs_da.sizes[obs_time_dim]:
        raise ValueError(
            f"Observation file has only {obs_da.sizes[obs_time_dim]} "
            f"steps, but forecast requires step {step_index + 1}."
        )

    return obs_da.isel({obs_time_dim: step_index}, drop=True)


def _remove_singleton_dimensions(da):
    """Remove singleton dimensions and reject unexpected multi-level data."""
    da = da.squeeze(drop=True)

    lat_dim, lon_dim = _find_spatial_dimensions(da)
    unexpected = [
        dim for dim in da.dims
        if dim not in (lat_dim, lon_dim)
    ]

    if unexpected:
        raise ValueError(
            "Unexpected non-spatial dimensions remain after selecting "
            f"the forecast step: {unexpected}. Select the desired level "
            "or variable before evaluating."
        )

    return da


def _format_time(value):
    if value is None:
        return "timestamp unavailable"
    return str(value)


def _plot_steps(steps, output_path, variable):
    """Plot forecast, observation, and error for every lead time."""
    import matplotlib.pyplot as plt

    n_steps = len(steps)
    fig, axes = plt.subplots(
        n_steps,
        3,
        figsize=(15, 4 * n_steps),
        squeeze=False,
    )

    for i, step in enumerate(steps):
        pred = step["prediction"]
        obs = step["observation"]
        error = pred - obs

        pred.plot(ax=axes[i, 0], add_colorbar=True)
        axes[i, 0].set_title(
            f"Aurora forecast — {step['label']}"
        )

        obs.plot(ax=axes[i, 1], add_colorbar=True)
        axes[i, 1].set_title(
            f"ERA5 observation — {step['label']}"
        )

        error.plot(
            ax=axes[i, 2],
            cmap="RdBu_r",
            add_colorbar=True,
        )
        axes[i, 2].set_title(
            f"Forecast error — {step['label']}"
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nPlot saved to: {output_path}")


def validate_forecast(
    forecast_path: str,
    observation_path: str,
    variable: str = "t2m",
    *,
    plot_path: str | None = None,
    step_hours: int = 6,
    interp_method: str = "linear",
) -> dict[str, Any]:
    """Evaluate all forecast steps and return per-step and aggregate metrics."""
    import xarray as xr

    with xr.open_dataset(forecast_path, engine="netcdf4") as pred_ds, \
         xr.open_dataset(observation_path, engine="netcdf4") as obs_ds:

        if variable not in pred_ds:
            raise KeyError(
                f"Variable '{variable}' not found in forecast. "
                f"Available variables: {list(pred_ds.data_vars)}"
            )

        if variable not in obs_ds:
            raise KeyError(
                f"Variable '{variable}' not found in observations. "
                f"Available variables: {list(obs_ds.data_vars)}"
            )

        pred_da = pred_ds[variable]
        obs_da = obs_ds[variable]

        pred_time_dim = _find_time_dimension(pred_da)
        obs_time_dim = _find_time_dimension(obs_da)

        if pred_time_dim is None:
            n_steps = 1
        else:
            n_steps = pred_da.sizes[pred_time_dim]

        if n_steps == 0:
            raise ValueError("Forecast contains no time steps.")

        # Align observations spatially once, before selecting individual times.
        obs_aligned = _align_observations(
            pred_da,
            obs_da,
            pred_time_dim,
            obs_time_dim,
            interp_method,
        )

        step_results = []
        plot_data = []
        all_pred_values = []
        all_obs_values = []

        print(f"\nVariable: {variable}")
        print(f"Forecast steps: {n_steps}")
        print(f"Spatial interpolation: {interp_method}")

        for i in range(n_steps):
            if pred_time_dim is not None:
                pred_step = pred_da.isel(
                    {pred_time_dim: i},
                    drop=True,
                )

                forecast_time = (
                    pred_da[pred_time_dim].values[i]
                    if pred_time_dim in pred_da.coords
                    else None
                )
            else:
                pred_step = pred_da
                forecast_time = None

            obs_step = _select_observation_step(
                obs_aligned,
                obs_time_dim,
                forecast_time,
                i,
            )

            pred_step = _remove_singleton_dimensions(pred_step)
            obs_step = _remove_singleton_dimensions(obs_step)

            # Ensure both arrays have the same spatial coordinates.
            pred_step, obs_step = xr.align(
                pred_step,
                obs_step,
                join="inner",
            )

            pred_values = pred_step.values
            obs_values = obs_step.values

            metrics = _calculate_metrics(
                pred_values,
                obs_values,
            )

            lead_hours = (i + 1) * step_hours
            timestamp = _format_time(forecast_time)
            label = f"Step {i + 1} ({lead_hours}h)"

            result = {
                "step": i + 1,
                "lead_hours": lead_hours,
                "timestamp": timestamp,
                **metrics,
            }
            step_results.append(result)

            print(
                f"  Step {i + 1} | {lead_hours:>3}h | "
                f"RMSE: {metrics['rmse']:.4f} | "
                f"MAE: {metrics['mae']:.4f} | "
                f"Bias: {metrics['bias']:.4f} | "
                f"Corr: {metrics['correlation']:.4f} | "
                f"N: {metrics['n']}"
            )

            # Retain values for the combined four-step calculation.
            all_pred_values.append(pred_values.ravel())
            all_obs_values.append(obs_values.ravel())

            plot_data.append(
                {
                    "prediction": pred_step,
                    "observation": obs_step,
                    "label": f"{label} — {timestamp}",
                }
            )

        # Aggregate all valid grid cells across all forecast steps.
        combined_pred = np.concatenate(all_pred_values)
        combined_obs = np.concatenate(all_obs_values)

        overall = _calculate_metrics(
            combined_pred,
            combined_obs,
        )

        print("\nOverall metrics across all forecast steps:")
        print(f"  RMSE:  {overall['rmse']:.4f}")
        print(f"  MAE:   {overall['mae']:.4f}")
        print(f"  Bias:  {overall['bias']:.4f}")
        print(f"  Corr:  {overall['correlation']:.4f}")
        print(f"  N:     {overall['n']}")

        if plot_path:
            _plot_steps(plot_data, plot_path, variable)

        return {
            "variable": variable,
            "per_step": step_results,
            "overall": overall,
        }


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--forecast",
        required=True,
        help="Aurora forecast NetCDF file",
    )
    parser.add_argument(
        "--observations",
        required=True,
        help="ERA5 observation NetCDF file",
    )
    parser.add_argument(
        "--variable",
        default="t2m",
        help="Variable to compare (default: t2m)",
    )
    parser.add_argument(
        "--plot",
        default=None,
        help="Save all-step comparison plots to this file",
    )
    parser.add_argument(
        "--step-hours",
        type=int,
        default=6,
        help="Hours between forecast steps (default: 6)",
    )
    parser.add_argument(
        "--interp-method",
        choices=("linear", "nearest"),
        default="linear",
        help="Spatial interpolation method (default: linear)",
    )

    return parser.parse_args()


def main():
    args = _parse_args()

    validate_forecast(
        args.forecast,
        args.observations,
        variable=args.variable,
        plot_path=args.plot,
        step_hours=args.step_hours,
        interp_method=args.interp_method,
    )


if __name__ == "__main__":
    main()
