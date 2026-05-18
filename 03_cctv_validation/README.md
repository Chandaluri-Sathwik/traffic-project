# CCTV Validation

This module validates API-based congestion indicators using CCTV-derived traffic measurements.

## Purpose

CCTV footage is processed using vehicle detection, tracking, and calibrated counting regions. The extracted metrics are compared against API travel-time indicators to quantify agreement, delay, and reliability.

## Folder Guide

- `data/` - extracted CCTV metrics, API comparison data, calibration files, and vehicle logs.
- `source/` - detection, counting, and API-vs-CCTV validation scripts.
- `notebooks/` - exploratory CCTV/API analysis notebooks.
- `outputs/` - generated plots and processed analysis videos.
- `models/` - object-detection model weights.
- `raw_recordings/` - original video inputs used for validation.

## Typical Use

Run the scripts in `source/` after confirming that the required CSV inputs are present in `data/`. Validation plots are written to `outputs/`.
