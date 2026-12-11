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

### Installation:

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



