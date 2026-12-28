
#!/usr/bin/env python3
"""
Convert IMD 2015 daily maximum temperature GRD data to NetCDF.

IMD specifications:
- Grid: 31 x 31
- Resolution: 1 degree
- Latitude: 7.5 to 37.5 N
- Longitude: 67.5 to 97.5 E
- Units: Celsius
- Missing value: 99.9
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


# --------------------------------------------------
# Configuration
# --------------------------------------------------

INPUT_FILE = Path("data/tmax_2015.GRD")
OUTPUT_FILE = Path("data/imd_tmax_2015.nc")

YEAR = 2015

N_DAYS = 365
N_LAT = 31
N_LON = 31

MISSING_VALUE = 99.9


# --------------------------------------------------
# Read GRD file
# --------------------------------------------------

def read_imd_grd(file_path):

    expected_values = N_DAYS * N_LAT * N_LON
    expected_bytes = expected_values * 4

    actual_bytes = file_path.stat().st_size

    print("Input file:", file_path)
    print("File size:", actual_bytes, "bytes")
    print("Expected size:", expected_bytes, "bytes")

    if actual_bytes != expected_bytes:
        raise ValueError(
            "Unexpected GRD file size. "
            "Check the file and IMD data format."
        )

    # IMD GRD data stored as 32-bit floating point.
    # Little-endian is the expected format for this conversion.
    data = np.fromfile(file_path, dtype="<f4")

    if data.size != expected_values:
        raise ValueError("Unexpected number of values.")

    # Dimensions: time, latitude, longitude
    data = data.reshape(N_DAYS, N_LAT, N_LON)

    # Convert missing-value marker to NaN.
    data[np.isclose(data, MISSING_VALUE)] = np.nan

    return data


# --------------------------------------------------
# Convert to xarray Dataset
# --------------------------------------------------

def create_dataset(data):

    latitude = np.arange(7.5, 38.0, 1.0)
    longitude = np.arange(67.5, 98.0, 1.0)

    dates = pd.date_range(
        start=f"{YEAR}-01-01",
        periods=N_DAYS,
        freq="D"
    )

    ds = xr.Dataset(
        {
            "tmax": (
                ("time", "latitude", "longitude"),
                data
            )
        },
        coords={
            "time": dates,
            "latitude": latitude,
            "longitude": longitude,
        }
    )

    ds["tmax"].attrs = {
        "long_name": "Daily maximum temperature",
        "units": "degree_Celsius",
        "source": "India Meteorological Department",
    }

    ds.attrs["description"] = (
        "IMD daily gridded maximum temperature, 2015"
    )

    return ds


# --------------------------------------------------
# Inspect converted data
# --------------------------------------------------

def inspect_dataset(ds):

    print("\nDataset information:")
    print(ds)

    print("\nTemperature statistics:")
    print("Minimum:", float(ds.tmax.min(skipna=True)), "°C")
    print("Maximum:", float(ds.tmax.max(skipna=True)), "°C")
    print("Mean:", float(ds.tmax.mean(skipna=True)), "°C")

    missing_count = int(ds.tmax.isnull().sum())

    print("Missing values:", missing_count)

    print("\nMay 25-31, 2015:")
    may_last_week = ds.sel(
        time=slice("2015-05-25", "2015-05-31")
    )

    print(may_last_week)

    print("\nDaily mean Tmax over the grid:")
    print(may_last_week.tmax.mean(
        dim=["latitude", "longitude"],
        skipna=True
    ).to_series())


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    data = read_imd_grd(INPUT_FILE)

    ds = create_dataset(data)

    inspect_dataset(ds)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    ds.to_netcdf(OUTPUT_FILE)

    print("\nNetCDF saved successfully:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
