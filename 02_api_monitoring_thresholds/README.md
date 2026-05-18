# API Monitoring and Threshold Generation

This module implements the API-based traffic monitoring and congestion-threshold generation component of the project.

## Purpose

Historical API travel-time data is analyzed to construct route-specific congestion thresholds. These thresholds convert raw travel-time observations into interpretable congestion levels.

## Folder Guide

- `data/` - historical API datasets, threshold tables, route profiles, and time-cluster data.
- `source/` - clustering and threshold-generation scripts.
- `notebooks/` - exploratory threshold comparison notebooks.
- `outputs/` - plots and visualizations produced during threshold analysis.

## Typical Use

Use the scripts in `source/` to reproduce clustering and threshold calculations. The resulting CSV files in `data/` are used by the realtime dashboard and prediction pipeline.
