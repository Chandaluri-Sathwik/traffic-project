# Dashboard Backend

Contains the Python backend for realtime congestion monitoring.

## Responsibilities

- Poll travel-time data from the API.
- Read route and threshold data from the database.
- Classify road segments into congestion states.
- Apply confirmation and anomaly-filtering logic.
- Stream updates to the frontend using Socket.IO.

## Main Files

- `realtime_dashboard_backend.py` - main backend server.
- `populate_route_baseline.py` - helper for inserting or preparing route baseline data.
- `fit_spatiotemporal_model.py` - model-fitting support used by dashboard workflows.
- `seis.py` - SEIS model support.
- `.env.example` - required environment variable template.

## Run

```powershell
$env:DB_URL="postgresql+psycopg2://user:password@localhost:5432/postgres"
$env:MAPS_API_KEY="your-google-maps-api-key"
python 05_realtime_dashboard\backend\realtime_dashboard_backend.py
```
