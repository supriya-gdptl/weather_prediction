
#!/usr/bin/env python3

"""Calculate daily Tmax from Aurora hourly forecasts and aggregate
the 0.25-degree grid onto the IMD 1-degree grid.

Provisional daily window:
Previous day 03:00 UTC to current day 03:00 UTC.
Hourly samples: 04:00 UTC through 03:00 UTC (24 samples).

The date convention should be confirmed with IMD before final analysis.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


AURORA_FILE = Path("data/may25_31_aurora15_hourly.nc")
IMD_FILE = Path("data/imd_tmax_2015.nc")

OUTPUT_FILE = Path("data/aurora_daily_tmax_may26_31.nc")

# Six complete IMD observation windows are available.
EVALUATION_DATES = pd.date_range(
    "2015-05-26",
    "2015-05-31",
    freq="D",
)

SOURCE_RESOLUTION = 0.25


def calculate_daily_tmax(aurora):

    t2m_celsius = aurora["t2m"] - 273.15

    daily_fields = []

    for day in EVALUATION_DATES:

        # Provisional IMD observation window:
        # Previous day 03 UTC to current day 03 UTC.
        start = np.datetime64(
            day - pd.Timedelta(days=1)
            + pd.Timedelta(hours=4)
        )

        end = np.datetime64(
            day + pd.Timedelta(hours=3)
        )

        hourly = t2m_celsius.sel(
            valid_time=slice(start, end)
        )

        if hourly.sizes["valid_time"] != 24:
            raise ValueError(
                f"Expected 24 hourly values for {day.date()}, "
                f"found {hourly.sizes['valid_time']}"
            )

        daily_max = hourly.max(
            dim="valid_time",
            skipna=False,
        )

        daily_fields.append(daily_max)

        print(
            f"{day.date()}: "
            f"{hourly.sizes['valid_time']} hourly values"
        )

    return xr.concat(
        daily_fields,
        dim=xr.IndexVariable(
            "time",
            EVALUATION_DATES.values,
        ),
    )


def overlap(a0, a1, b0, b1):
    """Length of overlap between two intervals."""
    return max(0.0, min(a1, b1) - max(a0, b0))


def aggregate_to_imd_grid(
    aurora_daily,
    imd,
):

    src_lat = aurora_daily.latitude.values
    src_lon = aurora_daily.longitude.values

    target_lat = imd.latitude.values
    target_lon = imd.longitude.values

    # Treat Aurora coordinates as cell centres.
    half_source = SOURCE_RESOLUTION / 2.0

    src_lat_low = src_lat - half_source
    src_lat_high = src_lat + half_source

    src_lon_low = src_lon - half_source
    src_lon_high = src_lon + half_source

    # Exclude target cells that cannot be fully covered.
    output_lon = target_lon[target_lon >= 68.5]

    data = aurora_daily.values
    # Shape: (time, source_latitude, source_longitude)

    output = np.full(
        (
            data.shape[0],
            len(target_lat),
            len(output_lon),
        ),
        np.nan,
        dtype=np.float32,
    )

    for i, lat in enumerate(target_lat):

        target_south = lat - 0.5
        target_north = lat + 0.5

        lat_indices = []
        lat_weights = []

        for j in range(len(src_lat)):

            south = max(
                src_lat_low[j],
                target_south,
            )

            north = min(
                src_lat_high[j],
                target_north,
            )

            if north <= south:
                continue

            # Spherical area factor in latitude.
            weight = (
                np.sin(np.deg2rad(north))
                - np.sin(np.deg2rad(south))
            )

            lat_indices.append(j)
            lat_weights.append(weight)

        for k, lon in enumerate(output_lon):

            target_west = lon - 0.5
            target_east = lon + 0.5

            lon_indices = []
            lon_weights = []

            for j in range(len(src_lon)):

                width = overlap(
                    src_lon_low[j],
                    src_lon_high[j],
                    target_west,
                    target_east,
                )

                if width <= 0:
                    continue

                lon_indices.append(j)
                lon_weights.append(np.deg2rad(width))

            weights = (
                np.asarray(lat_weights)[:, None]
                * np.asarray(lon_weights)[None, :]
            )

            target_area = (
                np.deg2rad(1.0)
                * (
                    np.sin(np.deg2rad(target_north))
                    - np.sin(np.deg2rad(target_south))
                )
            )

            coverage = weights.sum() / target_area

            if coverage < 0.999:
                continue

            values = data[
                :,
                lat_indices,
                :
            ][:, :, lon_indices]

            for t in range(data.shape[0]):

                valid = np.isfinite(values[t])

                valid_weight = np.sum(
                    weights * valid
                )

                if valid_weight / target_area < 0.999:
                    continue

                output[t, i, k] = np.sum(
                    values[t] * weights,
                    where=valid,
                ) / valid_weight

    return xr.DataArray(
        output,
        dims=("time", "latitude", "longitude"),
        coords={
            "time": aurora_daily.time.values,
            "latitude": target_lat,
            "longitude": output_lon,
        },
        name="tmax",
        attrs={
            "long_name": "Daily maximum 2m air temperature",
            "units": "degree_Celsius",
            "spatial_method": (
                "Spherical area-overlap-weighted aggregation "
                "from Aurora 0.25-degree grid to IMD 1-degree grid"
            ),
        },
    )


def main():

    print("Loading datasets...")

    aurora = xr.open_dataset(AURORA_FILE)
    imd = xr.open_dataset(IMD_FILE)

    print("\nCalculating daily Aurora Tmax...")

    aurora_daily = calculate_daily_tmax(aurora)

    # Convert Aurora daily Tmax to IMD spatial grid.
    print("\nAggregating to IMD grid...")

    aurora_imd_grid = aggregate_to_imd_grid(
        aurora_daily,
        imd,
    )

    # Keep the same dates and grid coordinates for comparison.
    result = xr.Dataset({
        "tmax": aurora_imd_grid,
    })

    result.attrs.update({
        "description": "Aurora 1.5 daily Tmax on IMD 1-degree grid",
        "forecast_model": "Aurora 1.5",
        "daily_window": (
            "Provisional: previous day 03 UTC to current day 03 UTC"
        ),
        "evaluation_period": "2015-05-26 to 2015-05-31",
    })

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_netcdf(OUTPUT_FILE)

    print("\nSaved:", OUTPUT_FILE)
    print(result)

    print(
        "\nTmax range (Celsius):",
        float(result.tmax.min()),
        float(result.tmax.max()),
    )

    print(
        "\nOutput shape:",
        result.tmax.shape,
    )

    aurora.close()
    imd.close()


if __name__ == "__main__":
    main()
