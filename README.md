# Edge Road Sensor

Multi-task road defect detection and vehicle tracking on a Jetson-class edge device. DVC pipeline is configured and cloudflare R2 storage is used to store the data and model checkpoints.

## Setup
1. Create env: `conda create -n roadsensor python=3.11`
2. Install PyTorch for your machine:
   - Mac: `pip install torch torchvision`
   - Linux (CUDA): command from pytorch.org for the workstation's CUDA version
   - Jetson: NVIDIA's Jetson PyTorch wheel for JetPack 6.0
3. `pip install -r requirements.txt`

The baseline results for the defects and vehicles training from the first run are located in the `results/baseline` folder.
This is the Kaggle notebook used to generate the results: https://www.kaggle.com/code/xihailuo/edge-road-sensor

MLFLow is used to track the experiments. The MLFlow server can be started with the following commands:

Defects: ```mlflow ui --backend-store-uri sqlite:///experiments/kaggle/2026-12-10_defects_y8n_640/mlflow.db --port 5002```

Vehicles: ```mlflow ui --backend-store-uri sqlite:///experiments/kaggle/2026-12-10_vehicles_y8n_640/mlflow.db --port 5003```

`docs/reports` contains the ARP, EDA and progress reports.