# Weather Prediction for Indian Monsoon Region

Evaluating and adapting weather foundation model [Aurora](https://github.com/microsoft/aurora) for Indian Monsoon Region


## Installation
For more information on installation, check [documentation](https://github.com/microsoft/vibe-kit/blob/main/skills/msresearch-aurora/docs/inference-basics.md)

```commandline
conda create -n aurora-exp python=3.10 -y
conda activate aurora-exp

pip install microsoft-aurora
```

## 1. Run inference 

Run inference code on random data point to check Aurora works locally

```commandline
# if you run into OMP: Error #15 multiple copies of the OpenMP, run following line
export KMP_DUPLICATE_LIB_OK=TRUE

python inference_basic.py
```

## TODO: run Aurora on Norway data 
