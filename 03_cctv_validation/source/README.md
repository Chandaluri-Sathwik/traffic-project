# CCTV Validation Source

Contains scripts for vehicle detection, counting, calibration support, and API-vs-CCTV comparison.

Key files:
- `yolo_vehicle_detection.py` - YOLO-based vehicle detection workflow.
- `generate_counting_polygon.py` - counting-region polygon setup.
- `cctv_vehicle_tracking_pipeline.py` - main CCTV tracking and metric extraction pipeline.
- `cctv_api_metric_correlation.py` - compares CCTV metrics with API travel-time indicators.
- `api_cctv_delay_analysis.py` - estimates delay between CCTV-observed congestion and API response.

Validation plots are written to `../outputs/`.
