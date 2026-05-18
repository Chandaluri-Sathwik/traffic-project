# Spatiotemporal Congestion Prediction

This module contains the network-aware congestion prediction component of the project.

## Purpose

Congestion is modelled as a propagation process over a road network using SIS and SEIS-inspired frameworks. The model uses route states, network connectivity, and learned parameters to estimate how congestion may spread over time.

## Folder Guide

- `data/` - road-network graphs, cluster data, binned states, simulation outputs, and validation reports.
- `source/` - SIS/SEIS fitting, validation, simulation, and visualization scripts.
- `notebooks/` - exploratory notebooks for model development.
- `models/` - learned model parameter JSON files.
- `outputs/` - heatmaps, model-fit plots, road-network figures, and simulation visualizations.
- `reports/` - prediction-specific report material.

## Typical Use

Use the scripts in `source/` to fit, validate, and simulate congestion propagation. Calibrated parameters are stored in `models/`, while plots and simulation figures are stored in `outputs/`.
