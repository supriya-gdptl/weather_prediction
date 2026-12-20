# Weather Prediction for Indian Monsoon Region

Evaluating and adapting weather foundation model [Aurora](https://github.com/microsoft/aurora) for Indian Monsoon Region


## Installation
For more information on installation, check [documentation](https://github.com/microsoft/vibe-kit/blob/main/skills/msresearch-aurora/docs/inference-basics.md)

```commandline
conda create -n aurora-exp python=3.10 -y
conda activate aurora-exp

pip install microsoft-aurora
```

## 1. Run inference on random data

Run inference code on random data point to check Aurora works locally

```commandline
# if you run into OMP: Error #15 multiple copies of the OpenMP, run following line
export KMP_DUPLICATE_LIB_OK=TRUE

python inference_basic.py
```

## Run Aurora on Norway data 

1. Download [vibe-kit](https://github.com/microsoft/vibe-kit) as a zip file, copy skills/msresearch-aurora folder to this repository

2. Install Python dependency
```
cd msresearch-aurora/assets/inference/norway-example

uv venv .venv
source .venv/bin/activate

uv pip install -r scripts/requirements.txt
```

3. Generate observations in JSON

```
uv run python3 scripts/build_forecast_module.py \
  data/norway_surface.nc \
  --output frontend/public/data/auroraForecast.json \
  --region-name 'ERA5 Observations: Norway June 1-7'
```

4. This should generate json file: norway-example/frontend/public/data/auroraForecast.json

Run the frontend for visualization:

```
cd frontend
npm install
npm run dev
```

5. Open http://localhost:5174/ to see Norway data

6. Run 4 step rollout forcast for June 8

```
uv run python3 scripts/run_aurora_inference.py \
  --surf data/norway_surface.nc \
  --atmos data/norway_atmospheric.nc \
  --static data/norway_static.nc \
  --output data/norway_june8_forecast.nc --num_steps 4
```

7. Download actual June 8 data for evaluation

```
cd msresearch-aurora/assets/inference
```
(a) Install cdsapi: ```pip install cdsapi```
(b) Create an account at https://cds.climate.copernicus.eu/ and accept dataset terms.
(c) Set credentials in msresearch-aurora/assets/inference/.env file (gitignore .env file):
```CDS_API_KEY=your-api-key-here```

```
cd msresearch-aurora/assets/inference/scripts

python download_era5_subset.py \
  --dataset reanalysis-era5-single-levels \
  --variables 2m_temperature 10m_u_component_of_wind 10m_v_component_of_wind mean_sea_level_pressure \
  --year 2025 --month 06 --days 08 \
  --hours 00 06 12 18 \
  --area 72.75 4 57 31.75 \ # North, West, South, East
  --target ../norway-example/data/norway_june8_actual.nc
```

8. Verify data
Follow instructions from [Aurora Utility Scripts](https://github.com/microsoft/vibe-kit/tree/main/skills/msresearch-aurora/assets/inference/scripts#aurora-utility-scripts)
```
# Lists NetCDF files and their dimensions/variables
python quick_verify_netcdf.py --data-dir ../norway-example/data

# Checks that NetCDF files contain the required surface variables (u10, v10, t2m, msl) and optional atmospheric/static variables Aurora expects.
python check_aurora_dataset.py --data-dir ../norway-example/data

# Scans each rollout step for unrealistic temperature values. Exit code 1 when divergence is detected. Use to verify forecast horizon stability for your grid size.
python check_divergence.py --forecast ../norway-example/data/norway_june8_forecast_num_steps_4.nc
```

9. Run evaluation to compare `t2m` (single step). (Other variables are: u10, v10, t2m, msl)
```
cd msresearch-aurora/assets/inference/scripts

python validate_forecast.py \
    --forecast ../norway-example/data/norway_june8_forecast_num_steps_4.nc \
    --observations ../norway-example/data/norway_june8_actual.nc \
    --variable t2m
    --plot ../norway-example/data/forecast_comparison_one_step.png
```

10. Run evaluation on 4 steps
```
cd msresearch-aurora/assets/inference/scripts

python validate_forecast_rollout.py \
  --forecast ../norway-example/data/norway_june8_forecast_num_steps_4.nc \
  --observations ../norway-example/data/norway_june8_actual.nc \
  --variable t2m \
  --plot ../norway-example/data/norway_june8_comparison_four_step.png
```

11. Run benchmarking on Norway data:

```
cd msresearch-aurora/assets/inference

uv run python3 scripts/run_aurora_inference_latency_benchmark.py \
  --surf data/norway_surface.nc \
  --atmos data/norway_atmospheric.nc \
  --static data/norway_static.nc \
  --num_steps 4 \
  --warmup_runs 3 \
  --num_runs 30

```

## Run Aurora on India region

1. Download data

```
cd msresearch-aurora/assets/inference/scripts

python setup_region.py \        
    --name "India" \
    --lat-min 6.0 \
    --lat-max 37.5 \
    --lon-min 68.0 \
    --lon-max 97.5
```

```
# download June 8 data

python download_era5_subset.py \
    --dataset reanalysis-era5-single-levels \
    --variables 2m_temperature \
               10m_u_component_of_wind \
               10m_v_component_of_wind \
               mean_sea_level_pressure \
    --year 2025 \
    --month 06 \
    --days 08 \
    --hours 00 06 12 18 \
    --area 38.0 68.0 6.0 100.0 \
    --target ../india-example/data/india_june8_actual.nc
```

2. Run Aurora inference on India region:

```
cd msresearch-aurora/assets/inference/india-example

uv run python3 scripts/run_aurora_inference.py \
  --surf data/india_surface.nc \
  --atmos data/india_atmospheric.nc \
  --static data/india_static.nc \
  --output data/india_june8_forecast.nc --num_steps 4
```

3. Visualize prediction

```
cd msresearch-aurora/assets/inference/india-example

# following line generates file: india-example/frontend/public/data/auroraForecast.json

uv run python3 scripts/build_forecast_module.py \
  data/india_surface.nc \
  --output frontend/public/data/auroraForecast.json \
  --region-name 'ERA5 Observations: India June 1-7'

# following line generates file: india-example/frontend/public/data/auroraForecastPredictions.json

uv run python3 scripts/build_forecast_module.py \
  data/india_june8_forecast_num_steps_4.nc \
  --output frontend/public/data/auroraForecastPredictions.json \
  --region-name 'Aurora Forecast: India June 8' \
  --max-steps 4
```

4. Run evaluation to compare `t2m` (four step). (Other variables are: u10, v10, t2m, msl)
```
cd msresearch-aurora/assets/inference/scripts

python validate_forecast_rollout.py \
  --forecast ../india-example/data/india_june8_forecast_num_steps_4.nc \
  --observations ../india-example/data/india_june8_actual.nc \
  --variable t2m \
  --plot ../india-example/data/india_june8_comparison_four_step.png
```

5. Predict specific_humidity `q` at 1000 hPa
```
cd msresearch-aurora/assets/inference/india-example

uv run python3 scripts/run_aurora_inference.py \                  
  --surf data/india_surface.nc \
  --atmos data/india_atmospheric.nc \
  --static data/india_static.nc \
  --output data/india_june8_forecast_q1000.nc --num_steps 4
```

6. Download specific_humidity data for June 8 for evaluation

```
cd msresearch-aurora/assets/inference/scripts

python download_era5_subset.py \                                  
    --dataset reanalysis-era5-pressure-levels \
    --variables specific_humidity \
    --levels 1000 \
    --year 2025 --month 06 \
    --days 08 \
    --hours 00 06 12 18 \
    --area 38.0 68.0 6.25 99.75 \
    --target ../india-example/data/india_june8_q1000_actual.nc
```

7. Evaluate specific_humidity(q) against actual
```
cd msresearch-aurora/assets/inference/scripts

python evaluate_q.py
```
This should generate a folder india-example/data/evaluate_q and four error plots in png format

Next: Heatwave prediction using Aurora 1.5