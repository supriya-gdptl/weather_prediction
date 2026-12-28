# Weather Prediction for the Indian Monsoon Region

Evaluating and adapting Aurora 1.5 for regional weather forecasting over India, with a focus on extreme weather events.

## Research Question

Can Aurora 1.5 provide useful early warnings of extreme heat events over India using historical atmospheric conditions?

## Research Experiments

### 1. Aurora Baseline Experiments (on git branch aurora_0_25_exp)
- ✅ Run pretrained Aurora 0.25 Pretrained on synthetic data to assess computational feasibility.
- ✅ Generate regional forecasts over Norway and India.
- ✅ Evaluate forecast accuracy using ERA5 reference data.
- ✅ Benchmark inference latency and computational requirements.

### 2. Aurora 1.5 for Indian Heatwave Forecasting (main git branch)
- Prepare historical ERA5 data for India (March–June 2015).
- Generate rolling hourly forecasts initialized before and during the 2015 heatwave.
- Evaluate heatwave onset, intensity, and spatial extent.
- Assess forecast skill across different lead times.

## Setup Aurora 1.5 on laptop

1. Create new environment

```
conda create -n aurora15 python=3.11 -y
conda activate aurora15

python -m pip install --upgrade pip
pip install microsoft-aurora

pip install cdsapi xarray netcdf4 h5netcdf numpy pandas matplotlib huggingface_hub
```

2. Test if Aurora 1.5 model loads on laptop RAM

```
cd weather_prediction/msresearch-aurora/assets/inference/heatwave-example/scripts

python test_aurora15_checkpoint.py
```
It should print `Checkpoint loaded successfully!`

3. Download March 2015 data

```
cd msresearch-aurora/assets/inference/scripts

# dowload surface variables

python download_era5_subset.py \
    --dataset reanalysis-era5-single-levels \
    --variables 2m_temperature \
               10m_u_component_of_wind \
               10m_v_component_of_wind \
               mean_sea_level_pressure \
               2m_dewpoint_temperature \
               total_column_water_vapour \
               total_cloud_cover \
               100m_u_component_of_wind \
               100m_v_component_of_wind \
               surface_pressure \
               low_cloud_cover \
               medium_cloud_cover \
               high_cloud_cover \
               skin_temperature \
               soil_temperature_level_1 \
               volumetric_soil_water_layer_1 \
               sea_ice_cover \
               snow_depth \
    --year 2015 --month 05 \
    --days 01 02 03 04 05 06 07 08 09 10 \
           11 12 13 14 15 16 17 18 19 20 \
           21 22 23 24 25 26 27 28 29 30 31 \
    --hours 00 06 12 18 \
    --area 38.0 68.0 6.25 99.75 \
    --target ../heatwave-example/data/india_surface_2015_05.nc


# download atmosperic variables

python download_era5_subset.py \
    --dataset reanalysis-era5-pressure-levels \
    --variables geopotential specific_humidity temperature \
               u_component_of_wind v_component_of_wind \
    --levels 50 100 150 200 250 300 400 \
              500 600 700 850 925 1000 \
    --year 2015 --month 05 \
    --days 01 02 03 04 05 06 07 08 09 10 \
           11 12 13 14 15 16 17 18 19 20 \
           21 22 23 24 25 26 27 28 29 30 31 \
    --hours 00 06 12 18 \
    --area 38.0 68.0 6.25 99.75 \
    --target ../heatwave-example/data/india_atmospheric_2015_05.nc

# download static variables from HuggigFace hub
# save it in heatwave-example/data

Link: https://huggingface.co/microsoft/aurora/blob/main/aurora-0.25-v1.5-static.pickle


# download hourly ground-truth temperature

python download_era5_subset.py \
    --dataset reanalysis-era5-single-levels \
    --variables 2m_temperature \
    --year 2015 --month 05 \
    --days 01 02 03 04 05 06 07 08 09 10 \
           11 12 13 14 15 16 17 18 19 20 \
           21 22 23 24 25 26 27 28 29 30 31 \
    --hours 00 01 02 03 04 05 06 07 08 09 10 11 \
             12 13 14 15 16 17 18 19 20 21 22 23 \
    --area 38.0 68.0 6.25 99.75 \
    --target ../heatwave-example/data/india_t2m_hourly_2015_05.nc
```

4. Run inference on Aurora 1.5

Use May 1, 12:00 UTC and 18:00 UTC data to predict May 2, 0:00, 6:00, 12:00, and 18:00 `t2m` 

```
cd weather_prediction/msresearch-aurora/assets/inference/heatwave-example

python scripts/run_aurora_inference.py \
    --surf data/india_surface_2015_05.nc \
    --atmos data/india_atmospheric_2015_05.nc \
    --static data/aurora-0.25-v1.5-static.pickle \
    --output data/may2_aurora15_forecast.nc \
    --num_steps 4


```

5. Validate the prediction against ground truth
```
cd msresearch-aurora/assets/inference/scripts

python validate_forecast_rollout.py \
    --forecast ../heatwave-example/data/may2_aurora15_forecast.nc \
    --observations ../heatwave-example/data/india_t2m_hourly_2015_05.nc \
    --variable t2m \
    --plot ../heatwave-example/data/may2_aurora15_validation.png \
    --step-hours 6

```

6. Heat wave prediction for last week of May 2015
Use May 24, 2015 12h and 18h UTC data to predict rolling 7 day forcast from May 25 through May 31 i.e. 29 six-hour steps (7 days x 4 steps per day = 28 steps to get predictions till May 31, 18h UTC + 1 step to get predictions till May 31, 23h UTC). Total 174 hours.

```
cd weather_prediction/msresearch-aurora/assets/inference/heatwave-example

python scripts/run_aurora_inference.py \
    --surf data/india_surface_2015_05.nc \
    --atmos data/india_atmospheric_2015_05.nc \
    --static data/aurora-0.25-v1.5-static.pickle \
    --output data/may25_31_aurora15_hourly.nc \
    --num_steps 29
```
