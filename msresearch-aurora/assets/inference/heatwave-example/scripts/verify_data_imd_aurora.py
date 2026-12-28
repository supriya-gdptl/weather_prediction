import xarray as xr
import numpy as np

aurora_path = "data/may25_31_aurora15_hourly.nc"
imd_path = "data/imd_tmax_2015.nc"

aurora = xr.open_dataset(aurora_path)
imd = xr.open_dataset(imd_path)

print("===== AURORA HOURLY FORECAST =====")
print(aurora)
print("\nVariables:", list(aurora.data_vars))
print("First timestamp:", aurora.valid_time.values[0])
print("Last timestamp:", aurora.valid_time.values[-1])
print("Number of timestamps:", aurora.sizes["valid_time"])
print("Latitude range:",
      float(aurora.latitude.min()),
      float(aurora.latitude.max()))
print("Longitude range:",
      float(aurora.longitude.min()),
      float(aurora.longitude.max()))

print("\n===== IMD DAILY TMAX =====")
print(imd)
print("\nVariables:", list(imd.data_vars))
print("First date:", imd.time.values[0])
print("Last date:", imd.time.values[-1])
print("Number of dates:", imd.sizes["time"])
print("Latitude range:",
      float(imd.latitude.min()),
      float(imd.latitude.max()))
print("Longitude range:",
      float(imd.longitude.min()),
      float(imd.longitude.max()))

aurora.close()
imd.close()