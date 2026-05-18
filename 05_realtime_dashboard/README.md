# Realtime Monitoring Dashboard

This module contains the realtime dashboard used to visualize congestion states, alerts, and prediction outputs.

## Purpose

The dashboard integrates route geometry, threshold data, API polling, validation logic, and prediction parameters into a single operational interface.

## Folder Guide

- `backend/` - Flask/Socket.IO backend for API polling, database access, alert classification, and realtime streaming.
- `frontend/` - React dashboard interface.
- `data/` - route, graph, cluster, and binned-state inputs used by the backend.
- `models/` - calibrated model parameter files used by dashboard logic.

## Backend

Set environment variables before running:

```powershell
$env:DB_URL="postgresql+psycopg2://user:password@localhost:5432/postgres"
$env:MAPS_API_KEY="your-google-maps-api-key"
python 05_realtime_dashboard\backend\realtime_dashboard_backend.py
```

## Frontend

```powershell
cd 05_realtime_dashboard\frontend\traffic-interface
npm install
npm start
```
