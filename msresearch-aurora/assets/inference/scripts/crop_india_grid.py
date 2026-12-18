
import xarray as xr
from pathlib import Path

data_dir = Path("../india-example/data")

files = [
    "india_surface.nc",
    "india_atmospheric.nc",
    "india_static.nc",
    "india_june8_actual.nc",
]

for filename in files:
    input_path = data_dir / filename

    if not input_path.exists():
        print(f"Skipping missing file: {filename}")
        continue

    ds = xr.open_dataset(input_path)

    print(f"\nOriginal: {filename}")
    print(ds.sizes)

    # Crop latitude and longitude to 128 points.
    cropped = ds.isel(
        latitude=slice(0, 128),
        longitude=slice(0, 128)
    )

    output_path = data_dir / filename.replace(
        ".nc", "_128x128.nc"
    )

    cropped.to_netcdf(output_path)

    print(f"Cropped: {output_path.name}")
    print(cropped.sizes)
    print(
        "Latitude:",
        cropped.latitude.values[0],
        "to",
        cropped.latitude.values[-1]
    )
    print(
        "Longitude:",
        cropped.longitude.values[0],
        "to",
        cropped.longitude.values[-1]
    )

    ds.close()
    cropped.close()

print("\nCropping completed.")
