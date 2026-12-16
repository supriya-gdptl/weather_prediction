#!/usr/bin/env python3
"""Run Aurora inference for June 8 forecast using last 2 CDS timesteps as input."""

from __future__ import annotations

import time
import statistics
import argparse

import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import xarray as xr
from aurora import Aurora, Batch, Metadata, rollout

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SPATIAL_PATCH_SIZE = 16  # Aurora requirement - dimensions must be divisible by 16


def load_era5_input(surf_path: Path, atmos_path: Path, static_path: Path) -> Batch:
    """Load last 2 timesteps from ERA5 files as Aurora input."""

    print(f"Loading surface variables from: {surf_path.name}")
    ds_surf = xr.open_dataset(surf_path)

    print(f"Loading atmospheric variables from: {atmos_path.name}")
    ds_atmos = xr.open_dataset(atmos_path)

    print(f"Loading static variables from: {static_path.name}")
    ds_static = xr.open_dataset(static_path)

    # Get last 2 timesteps (indices -2, -1)
    time_indices = slice(-2, None)

    print("\nUsing timesteps:")
    print(f"  {ds_surf['valid_time'].isel(valid_time=-2).values}")
    print(f"  {ds_surf['valid_time'].isel(valid_time=-1).values}")

    # Extract SURFACE variables (File 1)
    print("\nExtracting surface variables...")
    surf_vars = {}
    for key, var_name in [
        ("10u", "u10"),
        ("10v", "v10"),
        ("2t", "t2m"),
        ("msl", "msl"),
    ]:
        data = ds_surf[var_name].isel(valid_time=time_indices).values.astype(np.float32)
        # Shape: (2, lat, lon) -> need (1, 2, lat, lon) - batch dimension FIRST
        if data.ndim == 3:
            data = data[np.newaxis, :, :, :]
        surf_vars[key] = torch.from_numpy(data)
        print(f"  {key}: {surf_vars[key].shape}")

    # Extract STATIC variables (separate file) - no time dimension
    print("\nExtracting static variables...")
    static_vars = {}
    for key, var_name in [("lsm", "lsm"), ("z", "z"), ("slt", "slt")]:
        data = ds_static[var_name].values.astype(np.float32)
        # Remove any extra dimensions
        if data.ndim == 3:
            data = data[0, :, :]  # Take first time/batch if present
        elif data.ndim == 4:
            data = data[0, 0, :, :]
        static_vars[key] = torch.from_numpy(data)
        print(f"  {key}: {static_vars[key].shape}")

    # Extract ATMOSPHERIC variables (File 2)
    print("\nExtracting atmospheric variables...")
    atmos_vars = {}
    for key in ["z", "q", "t", "u", "v"]:
        if key in ds_atmos:
            data = ds_atmos[key].isel(valid_time=time_indices).values.astype(np.float32)
            # Shape: (2, 4_levels, lat, lon) -> need (1, 2, 4, lat, lon) - batch dimension FIRST
            if data.ndim == 4:
                data = data[np.newaxis, :, :, :, :]
            atmos_vars[key] = torch.from_numpy(data)
            print(f"  {key}: {atmos_vars[key].shape}")

    # Spatial cropping for Aurora patch size requirement
    lat_size, lon_size = surf_vars["2t"].shape[-2:]
    lat_crop = (lat_size // SPATIAL_PATCH_SIZE) * SPATIAL_PATCH_SIZE
    lon_crop = (lon_size // SPATIAL_PATCH_SIZE) * SPATIAL_PATCH_SIZE

    if lat_crop != lat_size or lon_crop != lon_size:
        print(
            f"\nCropping spatial dimensions: {lat_size}×{lon_size} → {lat_crop}×{lon_crop}"
        )

    # Apply cropping to all variables
    for key in surf_vars:
        surf_vars[key] = surf_vars[key][..., :lat_crop, :lon_crop]
    for key in static_vars:
        static_vars[key] = static_vars[key][:lat_crop, :lon_crop]
    for key in atmos_vars:
        atmos_vars[key] = atmos_vars[key][..., :lat_crop, :lon_crop]

    # Metadata
    lat = torch.from_numpy(ds_surf["latitude"].values[:lat_crop].astype(np.float32))
    lon_raw = ds_surf["longitude"].values[:lon_crop].astype(np.float32)
    # Convert negative longitudes to 0-360 range (Aurora requirement)
    lon_raw = np.where(lon_raw < 0, lon_raw + 360, lon_raw)
    lon = torch.from_numpy(lon_raw)

    # atmos_levels must be tuple of ints per official docs
    atmos_levels = tuple(int(level) for level in ds_atmos["pressure_level"].values)

    # Convert numpy.datetime64 to Python datetime
    # NOTE: time must be tuple with ONE element (the SECOND timestep) per Aurora docs
    times_np = ds_surf["valid_time"].isel(valid_time=time_indices).values
    second_time = datetime.utcfromtimestamp(
        int(times_np[1].astype("datetime64[ns]").astype(np.int64)) / 1e9
    )

    metadata = Metadata(
        lat=lat,
        lon=lon,
        time=(second_time,),  # Tuple with ONE element for batch size 1
        atmos_levels=atmos_levels,
    )

    batch = Batch(
        surf_vars=surf_vars,
        static_vars=static_vars,
        atmos_vars=atmos_vars,
        metadata=metadata,
    )

    ds_surf.close()
    ds_atmos.close()

    return batch

def run_benchmark(
    input_batch: Batch,
    num_steps: int = 4,
    warmup_runs: int = 1,
    num_runs: int = 3,
):
    """Benchmark Aurora rollout latency without saving a forecast."""

    print(f"\nLoading Aurora model on {DEVICE} for benchmarking...")
    model = Aurora(use_lora=False)
    model.load_checkpoint("microsoft/aurora", "aurora-0.25-pretrained.ckpt")
    model.eval()
    model = model.to(DEVICE)

    device = next(model.parameters()).device

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    latencies = []

    print("\nAurora Inference Benchmark")
    print("--------------------------")
    print(f"Device: {device}")
    print(f"Forecast steps per run: {num_steps}")
    print(f"Warm-up runs: {warmup_runs}")
    print(f"Measured runs: {num_runs}")

    with torch.inference_mode():

        # Warm-up
        print("\nWarm-up...")
        for _ in range(warmup_runs):
            predictions = list(
                rollout(model, input_batch, steps=num_steps)
            )
            del predictions

        synchronize()

        # Benchmark
        print("\nMeasuring latency...")
        for i in range(num_runs):
            synchronize()
            start = time.perf_counter()

            predictions = list(
                rollout(model, input_batch, steps=num_steps)
            )

            synchronize()
            end = time.perf_counter()

            latency_ms = (end - start) * 1000
            latencies.append(latency_ms)

            print(f"Run {i + 1}: {latency_ms / 1000:.2f} seconds")

            del predictions

    latencies_sorted = sorted(latencies)

    print("\nBenchmark Results")
    print("--------------------------")
    print(f"Mean latency:   {statistics.mean(latencies) / 1000:.2f} seconds")
    print(f"Median latency: {statistics.median(latencies) / 1000:.2f} seconds")
    print(f"Minimum:        {min(latencies) / 1000:.2f} seconds")
    print(f"Maximum:        {max(latencies) / 1000:.2f} seconds")

    if len(latencies) > 1:
        print(f"Std deviation:  {statistics.stdev(latencies) / 1000:.2f} seconds")

    p90_index = int(0.9 * (num_runs - 1))
    print(f"P90 latency:    {latencies_sorted[p90_index] / 1000:.2f} seconds")
    print(
        f"Average per forecast step: "
        f"{statistics.mean(latencies) / num_steps / 1000:.2f} seconds"
    )

    print("\nBenchmark completed.")



if __name__ == "__main__":
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument("--surf", default="data/norway_surface.nc")
    parser.add_argument("--atmos", default="data/norway_atmospheric.nc")
    parser.add_argument("--static", default="data/norway_static.nc")
    parser.add_argument("--num_steps", type=int, default=4)
    parser.add_argument("--warmup_runs", type=int, default=1)
    parser.add_argument("--num_runs", type=int, default=3)

    args = parser.parse_args()

    surf_nc = Path(args.surf)
    atmos_nc = Path(args.atmos)
    static_nc = Path(args.static)
    num_steps = args.num_steps


    print("=" * 70)
    print("Aurora Inference: Norway Regional Forecast")
    print("=" * 70)
    print(f"\nDevice: {DEVICE}")
    
    sys.stdout.flush()

    # PHASE 1: Load ERA5 input
    print("\n" + "=" * 70)
    print("\nLoading ERA5 input data...")
    print("=" * 70)
    batch = load_era5_input(surf_nc, atmos_nc, static_nc)

    print("\n✓ Input batch prepared:")
    print(f"  Surface vars: {batch.surf_vars['2t'].shape}")
    print(f"  Atmospheric vars: {batch.atmos_vars['t'].shape}")
    print(f"  Grid: {len(batch.metadata.lat)}×{len(batch.metadata.lon)}")
    print(f"  Pressure levels: {batch.metadata.atmos_levels}")

    # Benchmarking only
    run_benchmark(
        batch,
        num_steps=num_steps,
        warmup_runs=args.warmup_runs,
        num_runs=args.num_runs,
    )

