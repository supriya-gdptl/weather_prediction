#!/usr/bin/env python3
"""Run Aurora inference for June 8 forecast using last 2 CDS timesteps as input."""

from __future__ import annotations

import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import xarray as xr
import pickle

from aurora import AuroraV1p5, Batch, Metadata, rollout
from aurora.insolation import insolation


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", DEVICE)

SPATIAL_PATCH_SIZE = 16  # Aurora requirement - dimensions must be divisible by 16



def load_era5_input(surf_path: Path, atmos_path: Path, static_path: Path) -> Batch:
    """Prepare May 1, 12:00 and 18:00 ERA5 inputs for Aurora 1.5."""

    ds_surf = xr.open_dataset(surf_path)
    ds_atmos = xr.open_dataset(atmos_path)

    # Select exactly the two required input timestamps.
    input_times = [
        datetime(2015, 5, 24, 12),
        datetime(2015, 5, 24, 18),
    ]

    selected_times = [
        np.datetime64(t) for t in input_times
    ]

    ds_surf = ds_surf.sel(valid_time=selected_times)
    ds_atmos = ds_atmos.sel(valid_time=selected_times)

    print("Input timestamps:", ds_surf.valid_time.values)

    # CDS NetCDF variable names -> Aurora variable names.
    surf_name_map = {
        "t2m": "2t",
        "u10": "10u",
        "v10": "10v",
        "msl": "msl",
        "d2m": "2d",
        "tcwv": "tcwv",
        "tcc": "tcc",
        "u100": "100u",
        "v100": "100v",
        "sp": "sp",
        "lcc": "lcc",
        "mcc": "mcc",
        "hcc": "hcc",
        "skt": "skt",
        "stl1": "stl1",
        "swvl1": "swvl1",
        "siconc": "ci",
        "sd": "scaled_sd",
    }

    # Surface tensors: (batch, time, latitude, longitude).
    surf_vars = {}

    for nc_name, aurora_name in surf_name_map.items():
        data = ds_surf[nc_name].values[None].astype(np.float32)
        surf_vars[aurora_name] = torch.from_numpy(
            np.nan_to_num(data, nan=0.0)
        )

    # Compute solar insolation for the two input timestamps.
    lat = ds_surf.latitude.values.astype(np.float32)
    lon = ds_surf.longitude.values.astype(np.float32)
    lon = np.where(lon < 0, lon + 360, lon)

    sol = np.stack(
        [
            insolation([t], lat, lon, enforce_2d=True)[0]
            for t in input_times
        ],
        axis=0,
    )

    surf_vars["insolation"] = torch.from_numpy(
        sol[None].astype(np.float32)
    )

    # Atmospheric variables at all 13 required pressure levels.
    levels = (
        50, 100, 150, 200, 250, 300, 400,
        500, 600, 700, 850, 925, 1000
    )

    atmos_vars = {}

    for name in ["z", "u", "v", "t", "q"]:
        data = (
            ds_atmos[name]
            .sel(pressure_level=list(levels))
            .values[None]
            .astype(np.float32)
        )

        atmos_vars[name] = torch.from_numpy(
            np.nan_to_num(data, nan=0.0)
        )

    # Load Aurora 1.5's 36 static variables.
    with open(static_path, "rb") as f:
        static_raw = pickle.load(f)

    # The official static pickle is on the global 0.25-degree ERA5 grid.
    # Crop it to the exact latitude/longitude coordinates of your India data.
    global_lat = np.arange(90.0, -90.01, -0.25)
    global_lon = np.arange(0.0, 360.0, 0.25)

    lat_idx = np.rint((90.0 - lat) / 0.25).astype(int)
    lon_idx = np.rint((lon % 360.0) / 0.25).astype(int) % 1440

    if np.any(lat_idx < 0) or np.any(lat_idx >= len(global_lat)):
        raise ValueError("Latitude coordinates are outside the static grid.")

    if np.any(lon_idx < 0) or np.any(lon_idx >= len(global_lon)):
        raise ValueError("Longitude coordinates are outside the static grid.")

    static_vars = {}

    for name, values in static_raw.items():
        values = np.asarray(values)

        if values.shape == (len(global_lat), len(global_lon)):
            values = values[np.ix_(lat_idx, lon_idx)]
        elif values.shape != (len(lat), len(lon)):
            raise ValueError(
                f"Unexpected static shape for {name}: {values.shape}"
            )

        static_vars[name] = torch.from_numpy(
            values.astype(np.float32)
        )

    print("Surface variables:", len(surf_vars))
    print("Static variables:", len(static_vars))
    print("Atmospheric variables:", len(atmos_vars))
    print("Spatial grid:", len(lat), "x", len(lon))

    batch = Batch(
        surf_vars=surf_vars,
        static_vars=static_vars,
        atmos_vars=atmos_vars,
        metadata=Metadata(
            lat=torch.from_numpy(lat),
            lon=torch.from_numpy(lon),
            time=(input_times[-1],),
            atmos_levels=levels,
        ),
    )

    ds_surf.close()
    ds_atmos.close()

    return batch

def run_forecast(input_batch: Batch, num_steps: int = 4):
    """Run a 24-hour Aurora 1.5 forecast."""

    print(f"Loading Aurora 1.5 on {DEVICE}...")

    model = AuroraV1p5()
    model.load_checkpoint(
        "microsoft/aurora",
        "aurora-0.25-v1.5.ckpt"
    )

    model.eval()
    model = model.to(DEVICE)

    print("Aurora 1.5 loaded successfully.")

    with torch.inference_mode():
        predictions = [
            pred.to("cpu")
            for pred in rollout(
                model,
                input_batch,
                steps=num_steps
            )
        ]

    print(f"Generated {len(predictions)} forecast steps.")

    return predictions


def run_hourly_forecast(input_batch: Batch, num_steps: int = 29):
    """Run Aurora 1.5 with hourly sub-steps."""

    print(f"Loading Aurora 1.5 on {DEVICE}...")

    model = AuroraV1p5()
    model.load_checkpoint(
        "microsoft/aurora",
        "aurora-0.25-v1.5.ckpt"
    )

    model.eval()
    model = model.to(DEVICE)

    print("Aurora 1.5 loaded successfully.")

    fine_lead_times = [
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0
    ]

    hourly_times = []
    hourly_t2m = []

    print(
        f"Running {num_steps} six-hour steps "
        f"with hourly output ({num_steps * 6} hours)..."
    )

    with torch.inference_mode():
        for i, pred in enumerate(
            rollout(
                model,
                input_batch,
                steps=num_steps,
                fine_lead_times=fine_lead_times,
            )
        ):
            # Save only 2m temperature to avoid retaining
            # all atmospheric and surface variables in memory.
            t2m = (
                pred.surf_vars["2t"][0, 0]
                .detach()
                .to("cpu")
                .numpy()
                .astype(np.float32, copy=True)
            )

            hourly_t2m.append(t2m)
            hourly_times.append(
                np.datetime64(pred.metadata.time[0])
            )

            if (i + 1) % 24 == 0:
                print(f"Collected {i + 1} hourly predictions.")

    print(f"Generated {len(hourly_t2m)} hourly predictions.")

    return np.asarray(hourly_times), np.stack(hourly_t2m, axis=0)


def save_forecast_netcdf(
    predictions: list[Batch], output_path: Path, base_time: np.datetime64
):
    """Save Aurora output as NetCDF."""
    print(f"\nSaving forecast to: {output_path}")

    # DEBUG: Check actual shape of predictions
    if predictions:
        first_shape = predictions[0].surf_vars["2t"].shape
        lat_dim, lon_dim = first_shape[-2], first_shape[-1]
        print(f"DEBUG: First prediction shape for '2t': {first_shape}")
        print(
            "DEBUG: Expected shape: (batch=1, time=1, "
            f"lat={lat_dim}, lon={lon_dim}) [cropped to multiples of {SPATIAL_PATCH_SIZE}]"
        )

    # Stack predictions along time dimension
    # Aurora rollout returns list of Batches, each with shape (batch, time=1, lat, lon)
    # Each prediction is a single new timestep (autoregressive rollout)
    # We want index [0, 0] = batch 0, timestep 0 (the single prediction)
    u10_list = [pred.surf_vars["10u"][0, 0].cpu().numpy() for pred in predictions]
    v10_list = [pred.surf_vars["10v"][0, 0].cpu().numpy() for pred in predictions]
    t2m_list = [pred.surf_vars["2t"][0, 0].cpu().numpy() for pred in predictions]
    msl_list = [pred.surf_vars["msl"][0, 0].cpu().numpy() for pred in predictions]

    # Extract specific humidity at 1000 hPa only
    pressure_levels = predictions[0].metadata.atmos_levels
    level_idx = list(pressure_levels).index(1000)

    q_list = [
        pred.atmos_vars["q"][0, 0, level_idx].cpu().numpy()
        for pred in predictions
    ]

    lat_dim, lon_dim = t2m_list[0].shape
    print(f"DEBUG: Extracted array shape: (lat={lat_dim}, lon={lon_dim})")
    print(
        "DEBUG: Expected lat/lon dimensions derive from ERA5 input: "
        f"{lat_dim}×{lon_dim}"
    )
    print(
        f"DEBUG: Sample values: min={t2m_list[0].min():.2f}, max={t2m_list[0].max():.2f}, mean={t2m_list[0].mean():.2f}"
    )

    # Stack into time series
    u10 = np.stack(u10_list, axis=0)  # (time, lat, lon)
    v10 = np.stack(v10_list, axis=0)
    t2m = np.stack(t2m_list, axis=0)
    msl = np.stack(msl_list, axis=0)
    
    q = np.stack(q_list, axis=0)

    print("q at 1000 hPa shape:", q.shape)

    # Generate time coordinates (6-hour steps from base_time)
    num_steps = len(predictions)
    times = [
        np.datetime64(pred.metadata.time[0])
        for pred in predictions
    ]

    # Get spatial coordinates from first prediction
    first_pred = predictions[0]
    lats = first_pred.metadata.lat.cpu().numpy()
    lons = first_pred.metadata.lon.cpu().numpy()
    # Convert longitudes back to -180 to 180 range for visualization (Leaflet expects this)
    lons = np.where(lons > 180, lons - 360, lons)

    # Create xarray Dataset
    ds = xr.Dataset(
        {
            "u10": (["valid_time", "latitude", "longitude"], u10),
            "v10": (["valid_time", "latitude", "longitude"], v10),
            "t2m": (["valid_time", "latitude", "longitude"], t2m),
            "msl": (["valid_time", "latitude", "longitude"], msl),
            # Specific humidity
            "q": (["valid_time", "latitude", "longitude"], q),
        },
        coords={
            "latitude": lats,
            "longitude": lons,
            "valid_time": times,
        },
        attrs={
            "description": "Aurora forecast",
            "model": "AuroraPretrained",
            "forecast_start": str(base_time),
            "num_steps": num_steps,
        },
    )

    # Add static variables as coordinates
    if "lsm" in first_pred.static_vars:
        ds["lsm"] = (
            ["latitude", "longitude"],
            first_pred.static_vars["lsm"].cpu().numpy(),
        )
    if "z" in first_pred.static_vars:
        ds["z"] = (["latitude", "longitude"], first_pred.static_vars["z"].cpu().numpy())
    if "slt" in first_pred.static_vars:
        ds["slt"] = (
            ["latitude", "longitude"],
            first_pred.static_vars["slt"].cpu().numpy(),
        )

    ds.to_netcdf(output_path)
    print(f"✓ Saved {output_path.stat().st_size / 1024 / 1024:.1f} MB")


def save_hourly_t2m_netcdf(
    input_batch: Batch,
    hourly_times: np.ndarray,
    hourly_t2m: np.ndarray,
    output_path: Path,
):
    """Save hourly 2m temperature for May 25–31, 2015."""

    # Select complete UTC days: May 25 00:00 through May 31 23:00.
    start_time = np.datetime64("2015-05-25T00:00")
    end_time = np.datetime64("2015-06-01T00:00")

    mask = (hourly_times >= start_time) & (hourly_times < end_time)

    selected_times = hourly_times[mask]
    selected_t2m = hourly_t2m[mask]

    if len(selected_times) != 168:
        raise ValueError(
            f"Expected 168 hourly timestamps, got {len(selected_times)}. "
            "Check initialization time and rollout length."
        )

    lat = input_batch.metadata.lat.cpu().numpy()
    lon = input_batch.metadata.lon.cpu().numpy()

    ds = xr.Dataset(
        {
            "t2m": (
                ["valid_time", "latitude", "longitude"],
                selected_t2m,
                {
                    "long_name": "2 metre temperature",
                    "units": "K",
                },
            )
        },
        coords={
            "valid_time": selected_times,
            "latitude": lat,
            "longitude": lon,
        },
        attrs={
            "description": "Aurora 1.5 hourly 2m temperature forecast",
            "forecast_period": "2015-05-25 to 2015-05-31",
            "forecast_initialization": "2015-05-24 18:00 UTC",
            "model": "Aurora 1.5",
            "num_main_steps": 29,
            "temporal_resolution": "hourly",
        },
    )

    ds.to_netcdf(output_path)

    print(f"Saved hourly forecast: {output_path}")
    print(f"Hourly records: {len(selected_times)}")
    print(f"Temperature shape: {selected_t2m.shape}")


if __name__ == "__main__":

    if len(sys.argv) >= 11 and sys.argv[1] == "--surf":
        surf_nc = Path(sys.argv[2])
        atmos_nc = Path(sys.argv[4])
        static_nc = Path(sys.argv[6])
        output_nc = Path(sys.argv[8])
        num_steps = int(sys.argv[10])
    else:
        raise ValueError(
            "Usage: python run_aurora_inference.py "
            "--surf SURFACE.nc "
            "--atmos ATMOSPHERIC.nc "
            "--static STATIC.pickle "
            "--output OUTPUT.nc "
            "--num_steps 4"
        )

    print("Starting Aurora 1.5 inference...")

    batch = load_era5_input(
        surf_nc,
        atmos_nc,
        static_nc
    )

    # forecast = run_forecast(
    #     batch,
    #     num_steps=num_steps
    # )

    # base_time = np.datetime64(batch.metadata.time[-1])

    # save_forecast_netcdf(
    #     forecast,
    #     output_nc,
    #     base_time
    # )

    hourly_times, hourly_t2m = run_hourly_forecast(
        batch,
        num_steps=num_steps
    )

    save_hourly_t2m_netcdf(
        batch,
        hourly_times,
        hourly_t2m,
        output_nc
    )

    print("Forecast complete:", output_nc)