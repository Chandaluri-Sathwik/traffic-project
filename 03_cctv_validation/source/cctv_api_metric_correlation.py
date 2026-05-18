import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.preprocessing import MinMaxScaler 
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = MODULE_DIR / "data"
OUTPUT_DIR = MODULE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# -------------------------------
# CONFIGURATION
# -------------------------------
CCTV_FILE = DATA_DIR / "congestion_data_final (1).csv"
API_FILE = DATA_DIR / "apiData.csv"

# Parameters
ROUTE_NAME = 'hp_petrol_bunk_1'   
COMMON_DATE = '15-09-2025'        
RESAMPLE_SECONDS = 60
RESAMPLE_FREQ = f'{RESAMPLE_SECONDS}s'            

# -------------------------------
# 1. Load and Prepare CCTV Data
# -------------------------------
print("Loading CCTV Data...")
try:
    df_cctv = pd.read_csv(CCTV_FILE)

    # Attach Common Date
    df_cctv['timestamp_dt'] = pd.to_datetime(COMMON_DATE + ' ' + df_cctv['Actual_time'], dayfirst=True)
    df_cctv['timestamp_dt'] = df_cctv['timestamp_dt'].dt.tz_localize(None)

    # Set index
    df_cctv = df_cctv.set_index('timestamp_dt').sort_index()

    # Extract Series (Using the column names from your snippet)
    cctv_count = df_cctv['Total_Vehicle_Count'] 
    # Check for speed column variants
    if 'Space_Mean_Speed_kmh' in df_cctv.columns:
        cctv_speed = df_cctv['Space_Mean_Speed_kmh']
    elif 'Space_Mean_Speed' in df_cctv.columns:
        cctv_speed = df_cctv['Space_Mean_Speed']
    else:
        cctv_speed = None

    # Check for dwell column variants
    if 'Avg_Dwell_Time_s' in df_cctv.columns:
        cctv_dwell = df_cctv['Avg_Dwell_Time_s']
    elif 'Average_Dwell_Time' in df_cctv.columns:
        cctv_dwell = df_cctv['Average_Dwell_Time']
    else:
        cctv_dwell = None

    # Check for space variance column
    if 'Space_Variance' in df_cctv.columns:
        cctv_variance = df_cctv['Space_Variance']
    else:
        cctv_variance = None

    # Check for speed variance column
    if 'Speed_Variance' in df_cctv.columns:
        cctv_speed_variance = df_cctv['Speed_Variance']
    else:
        cctv_speed_variance = None

except Exception as e:
    print(f"Error loading CCTV Data: {e}")
    exit()

# -------------------------------
# 2. Load and Prepare API Data
# -------------------------------
print("Loading API Data...")
try:
    df_api = pd.read_csv(API_FILE)
    df_api_route = df_api[df_api['road_name'] == ROUTE_NAME].copy()

    if df_api_route.empty:
        print(f"WARNING: No data for '{ROUTE_NAME}'")
        api_series = None
    else:
        df_api_route['timestamp_dt'] = pd.to_datetime(df_api_route['timestamp'], dayfirst=True)
        df_api_route['timestamp_dt'] = df_api_route['timestamp_dt'].dt.tz_localize(None)
        df_api_route = df_api_route.set_index('timestamp_dt').sort_index()
        api_series = df_api_route['current_time']
except Exception as e:
    print(f"Error loading API Data: {e}")
    exit()

# -------------------------------
# 3. Resample Data
# -------------------------------
print(f"Resampling datasets to {RESAMPLE_FREQ} intervals...")

# Resample Main Metrics
cctv_count_res = cctv_count.resample(RESAMPLE_FREQ).mean()
cctv_speed_res = cctv_speed.resample(RESAMPLE_FREQ).mean() if cctv_speed is not None else pd.Series(dtype=float)
cctv_dwell_res = cctv_dwell.resample(RESAMPLE_FREQ).mean() if cctv_dwell is not None else pd.Series(dtype=float)
cctv_variance_res = cctv_variance.resample(RESAMPLE_FREQ).mean() if cctv_variance is not None else pd.Series(dtype=float)
cctv_speed_variance_res = cctv_speed_variance.resample(RESAMPLE_FREQ).mean() if cctv_speed_variance is not None else pd.Series(dtype=float)
api_res = api_series.resample(RESAMPLE_FREQ).mean() if api_series is not None else pd.Series(dtype=float)


# =========================================================
# PLOT 1: Space Mean Speed vs Total Vehicle Count
# =========================================================
print("Generating Plot 1: Speed vs Count...")

if not cctv_speed_res.empty:
    fig, ax1 = plt.subplots(figsize=(14, 7))

    # Axis 1: Space Mean Speed (Left)
    color_speed = 'tab:purple'
    ax1.set_xlabel('Time of Day (HH:MM)', fontsize=12)
    ax1.set_ylabel('Space Mean Speed (km/h)', color=color_speed, fontsize=12, fontweight='bold')
    ax1.plot(cctv_speed_res.index, cctv_speed_res, color=color_speed, linewidth=2, label='Space Mean Speed')
    ax1.tick_params(axis='y', labelcolor=color_speed)
    ax1.grid(True, alpha=0.3)

    # Axis 2: Total Vehicle Count (Right)
    ax2 = ax1.twinx()  # instantiate a second axes that shares the same x-axis
    color_count = 'tab:blue'
    ax2.set_ylabel('Total Vehicle Count (PCU)', color=color_count, fontsize=12, fontweight='bold')
    ax2.plot(cctv_count_res.index, cctv_count_res, color=color_count, linewidth=2, linestyle='--', label='Vehicle Count')
    ax2.tick_params(axis='y', labelcolor=color_count)

    plt.title(f'Relationship: Space Mean Speed vs Vehicle Count\nRoute: {ROUTE_NAME}', fontsize=14)
    
    # Combined Legend
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')

    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "speed_vs_count.png")
    print("Saved: speed_vs_count.png")


# =========================================================
# PLOT 2: Dwell Time vs Total Vehicle Count
# =========================================================
print("Generating Plot 2: Dwell Time vs Count...")

if not cctv_dwell_res.empty:
    fig, ax1 = plt.subplots(figsize=(14, 7))

    # Axis 1: Average Dwell Time (Left)
    color_dwell = 'tab:green'
    ax1.set_xlabel('Time of Day (HH:MM)', fontsize=12)
    ax1.set_ylabel('Avg Dwell Time (seconds)', color=color_dwell, fontsize=12, fontweight='bold')
    ax1.plot(cctv_dwell_res.index, cctv_dwell_res, color=color_dwell, linewidth=2, label='Avg Dwell Time')
    ax1.tick_params(axis='y', labelcolor=color_dwell)
    ax1.grid(True, alpha=0.3)

    # Axis 2: Total Vehicle Count (Right)
    ax2 = ax1.twinx()
    color_count = 'tab:blue'
    ax2.set_ylabel('Total Vehicle Count (PCU)', color=color_count, fontsize=12, fontweight='bold')
    ax2.plot(cctv_count_res.index, cctv_count_res, color=color_count, linewidth=2, linestyle='--', label='Vehicle Count')
    ax2.tick_params(axis='y', labelcolor=color_count)

    plt.title(f'Relationship: Avg Dwell Time vs Vehicle Count\nRoute: {ROUTE_NAME}', fontsize=14)
    
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')

    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "dwell_vs_count.png")
    print("Saved: dwell_vs_count.png")


# =========================================================
# PLOT 3: Space Mean Speed vs API Congestion (Travel Time)
# =========================================================
print("Generating Plot 3: Space Mean Speed vs API Data...")

if not cctv_speed_res.empty and not api_res.empty:
    fig, ax1 = plt.subplots(figsize=(14, 7))

    # Axis 1: Space Mean Speed (Left)
    color_speed = 'tab:purple'
    ax1.set_xlabel('Time of Day (HH:MM)', fontsize=12)
    ax1.set_ylabel('Space Mean Speed (km/h)', color=color_speed, fontsize=12, fontweight='bold')
    ax1.plot(cctv_speed_res.index, cctv_speed_res, color=color_speed, linewidth=2, label='CCTV Speed')
    ax1.tick_params(axis='y', labelcolor=color_speed)
    ax1.grid(True, alpha=0.3)

    # Axis 2: API Travel Time (Right)
    ax2 = ax1.twinx()
    color_api = 'tab:orange'
    ax2.set_ylabel('API Travel Time (seconds)', color=color_api, fontsize=12, fontweight='bold')
    # Note: Higher travel time usually correlates with LOWER speed.
    ax2.plot(api_res.index, api_res, color=color_api, linewidth=2, linestyle='-', label='API Travel Time')
    ax2.tick_params(axis='y', labelcolor=color_api)

    plt.title(f'Comparison: CCTV Speed vs API Travel Time\nRoute: {ROUTE_NAME}', fontsize=14)
    
    # Combined Legend
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper center')

    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "speed_vs_api.png")
    print("Saved: speed_vs_api.png")
else:
    print("Skipping Plot 3 (Missing Speed or API data)")


# =========================================================
# PLOT 4: Space Variance vs Time
# =========================================================
print("Generating Plot 4: Space Variance vs Time...")

if not cctv_variance_res.empty:
    fig, ax1 = plt.subplots(figsize=(14, 7))

    # Axis 1: Space Variance (Left)
    color_var = 'tab:red'
    ax1.set_xlabel('Time of Day (HH:MM)', fontsize=12)
    ax1.set_ylabel('Space Variance', color=color_var, fontsize=12, fontweight='bold')
    ax1.plot(cctv_variance_res.index, cctv_variance_res, color=color_var, linewidth=2, label='Space Variance')
    ax1.tick_params(axis='y', labelcolor=color_var)
    ax1.grid(True, alpha=0.3)

    # Note: We are only plotting Variance vs Time here as requested
    plt.title(f'Metric: Space Variance vs Time\nRoute: {ROUTE_NAME}', fontsize=14)
    ax1.legend(loc='upper left')

    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "space_variance_vs_time.png")
    print("Saved: space_variance_vs_time.png")
else:
    print("Skipping Plot 4 (Missing Space Variance data)")


# =========================================================
# PLOT 5: Speed Variance vs Avg Dwell Time
# =========================================================
print("Generating Plot 5: Speed Variance vs Avg Dwell Time...")

if not cctv_speed_variance_res.empty and not cctv_dwell_res.empty:
    fig, ax1 = plt.subplots(figsize=(14, 7))

    # Axis 1: Speed Variance (Left)
    color_var = 'tab:brown'
    ax1.set_xlabel('Time of Day (HH:MM)', fontsize=12)
    ax1.set_ylabel('Speed Variance', color=color_var, fontsize=12, fontweight='bold')
    ax1.plot(cctv_speed_variance_res.index, cctv_speed_variance_res, color=color_var, linewidth=2, label='Speed Variance')
    ax1.tick_params(axis='y', labelcolor=color_var)
    ax1.grid(True, alpha=0.3)

    # Axis 2: Avg Dwell Time (Right)
    ax2 = ax1.twinx()
    color_dwell = 'tab:green'
    ax2.set_ylabel('Avg Dwell Time (seconds)', color=color_dwell, fontsize=12, fontweight='bold')
    ax2.plot(cctv_dwell_res.index, cctv_dwell_res, color=color_dwell, linewidth=2, linestyle='--', label='Avg Dwell Time')
    ax2.tick_params(axis='y', labelcolor=color_dwell)

    plt.title(f'Relationship: Speed Variance vs Avg Dwell Time\nRoute: {ROUTE_NAME}', fontsize=14)
    
    # Combined Legend
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')

    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "speed_variance_vs_dwell.png")
    print("Saved: speed_variance_vs_dwell.png")
else:
    print("Skipping Plot 5 (Missing Speed Variance or Dwell data)")
