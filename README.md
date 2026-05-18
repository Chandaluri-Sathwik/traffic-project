# Traffic Congestion Detection and Prediction

This repository contains the implementation for the undergraduate research project **Traffic Congestion Detection and Prediction**. The system combines API-based traffic monitoring, CCTV-based validation, network-aware congestion prediction, and a realtime dashboard for operational visualization.

The code is organized to follow the project report workflow:

1. Construct and preprocess the road network.
2. Collect and analyze API-based travel-time data.
3. Generate segment-specific congestion thresholds.
4. Validate API congestion indicators using CCTV-derived ground truth.
5. Model congestion propagation using SIS/SEIS spatiotemporal prediction.
6. Visualize realtime road states and alerts through a dashboard.

## Repository Structure

`00_documentation/`  
Project report and supporting documentation.

`01_route_network_preprocessing/`  
Road-segment preparation, DGPS/UTM conversion, route construction, and map-matching outputs.

`02_api_monitoring_thresholds/`  
API travel-time datasets, clustering scripts, congestion threshold generation, and threshold analysis plots.

`03_cctv_validation/`  
CCTV vehicle detection, counting, homography calibration, extracted traffic metrics, and API-vs-CCTV validation.

`04_spatiotemporal_prediction/`  
SIS/SEIS congestion propagation models, network graph data, learned parameters, prediction outputs, and validation plots.

`05_realtime_dashboard/`  
Python backend and React frontend for realtime traffic monitoring, alerting, and dashboard visualization.

Each folder contains its own `README.md` with module-specific details.

## Environment

Python scripts were developed with common scientific and web libraries including:

- `pandas`
- `numpy`
- `matplotlib`
- `scikit-learn`
- `flask`
- `flask-socketio`
- `sqlalchemy`
- `httpx`
- `opencv-python`
- `ultralytics`

The dashboard frontend is a React application located at:

```powershell
05_realtime_dashboard\frontend\traffic-interface
```

## Dashboard Setup

Set the backend environment variables before starting the server:

```powershell
$env:DB_URL="postgresql+psycopg2://user:password@localhost:5432/postgres"
$env:MAPS_API_KEY="your-google-maps-api-key"
python 05_realtime_dashboard\backend\realtime_dashboard_backend.py
```

Run the frontend:

```powershell
cd 05_realtime_dashboard\frontend\traffic-interface
npm install
npm start
```

## Notes

API keys, database credentials, and local environment files should not be committed. Use environment variables or a local `.env` file based on:

```powershell
05_realtime_dashboard\backend\.env.example
```
