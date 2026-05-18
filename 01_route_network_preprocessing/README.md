# Route Network Preprocessing

This module prepares the study-area road network used by the API monitoring, prediction model, and dashboard.

## Purpose

The preprocessing stage converts survey and route data into usable road segments, performs coordinate conversion, and generates matched route outputs for later analysis.

## Folder Guide

- `data/` - DGPS data, road-segment definitions, route CSV files, and supporting text files.
- `source/` - Python scripts for coordinate conversion and map-matching tests.
- `notebooks/` - exploratory notebooks used during route preparation.
- `outputs/` - generated matched routes, snapped coordinates, GeoJSON files, plots, and map HTML outputs.

## Typical Use

Start with the route data in `data/`, inspect the scripts in `source/`, and use the generated files in `outputs/` as inputs for threshold generation and dashboard integration.
