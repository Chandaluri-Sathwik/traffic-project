import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = MODULE_DIR / "data"
OUTPUT_DIR = MODULE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# --- 1. Load and Prepare CCTV Data ---
df_cctv = pd.read_csv(DATA_DIR / "OUTPUT.csv")
# Convert 'Actual_time' string to a full datetime object
# Assuming the date is 15-09-2025 like the API data
df_cctv['timestamp'] = pd.to_datetime('15-09-2025 ' + df_cctv['Actual_time'])
df_cctv['VehicleCount_Smooth'] = df_cctv['Occupancy_Percentage'].rolling(window=5, center=True, min_periods=1).mean()
df_cctv = df_cctv.set_index('timestamp')
cctv_proxy = df_cctv['VehicleCount_Smooth']

# --- 2. Load and Prepare API Data ---
df_api = pd.read_csv(DATA_DIR / "apiData.csv")
df_api = df_api[df_api['road_name'] == 'pazhavanthangal_1'].copy()
df_api['timestamp'] = pd.to_datetime(df_api['timestamp'])
df_api = df_api.set_index('timestamp')
api_proxy = df_api['congestion_ratio'] 

# --- 3. Resample and Align ---
resample_freq_minutes = 2  # Define your resample frequency here
cctv_resampled = cctv_proxy.resample(f'{resample_freq_minutes}min').mean()
api_resampled = api_proxy.resample(f'{resample_freq_minutes}min').mean()

df_combined = pd.concat([cctv_resampled, api_resampled], axis=1, keys=['CCTV_Count', 'API_Ratio'])
df_combined = df_combined.dropna()

print("--- Aligned Data Head ---")
print(df_combined.head())
print("\n")

# --- 4. Normalize Data ---
if not df_combined.empty:
    scaler = MinMaxScaler()
    df_combined_scaled = scaler.fit_transform(df_combined)
    
    df_scaled = pd.DataFrame(df_combined_scaled, 
                             columns=df_combined.columns, 
                             index=df_combined.index)

    # --- 5. Plot the Aligned Trends (Visual Check) ---
    plt.figure(figsize=(12, 6))
    plt.plot(df_scaled['CCTV_Count'], label='TotalEstimatedAream2 (Normalized)')
    plt.plot(df_scaled['API_Ratio'], label='API Congestion Ratio (Normalized)', linestyle='--')
    plt.title('Normalized Congestion: CCTV vs. API')
    plt.xlabel('Time')
    plt.ylabel('Normalized Congestion (0 to 1)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    # Save the first plot
    plt.savefig(OUTPUT_DIR / "aligned_trends_plot.png")

    # --- 6. Calculate Cross-Correlation to find the delay ---
    a = df_scaled['CCTV_Count']
    b = df_scaled['API_Ratio']
    
    a_std = a - a.mean()
    b_std = b - b.mean()
    
    corr = np.correlate(a_std, b_std, mode='full')
    
    # Create the 'lags' axis in steps
    lags = np.arange(-len(a) + 1, len(a))
    
    # --- FIX: Convert lag steps to minutes ---
    lags_minutes = lags * resample_freq_minutes

    # Find the lag with the highest correlation
    best_lag_index = corr.argmax()
    best_lag_minutes = lags_minutes[best_lag_index]
    
    print(f"--- Delay Calculation (Best Peak) ---")
    print(f"Best lag corresponds to: {best_lag_minutes} minutes.")
    
    # --- 7. NEW: Calculate "Average" Delay (Weighted Average of Peak) ---
    # We only care about positive lags (API behind CCTV)
    positive_lags = lags_minutes[lags_minutes >= 0]
    positive_corr = corr[lags_minutes >= 0]
    
    if len(positive_corr) > 0:
        # Find the main peak in the positive lags
        peak_index = positive_corr.argmax()
        peak_lag = positive_lags[peak_index]
        
        # Define a window around the peak to calculate the weighted average
        # e.g., +/- 3 steps (which is 3 * 2min = 6 minutes)
        window_size_steps = 3 
        start = max(0, peak_index - window_size_steps)
        end = min(len(positive_corr), peak_index + window_size_steps + 1)
        
        peak_lags = positive_lags[start:end]
        peak_corrs = positive_corr[start:end]
        
        # Calculate weighted average (centroid)
        # We use (corrs + 1) / 2 to make sure weights are positive
        weights = (peak_corrs - peak_corrs.min()) / (peak_corrs.max() - peak_corrs.min())
        
        if np.sum(weights) > 0:
            weighted_avg_lag = np.average(peak_lags, weights=weights)
            print(f"--- Delay Calculation (Robust Average) ---")
            print(f"The main delay peak is centered around: {peak_lag} minutes.")
            print(f"The robust 'weighted average' of this peak is: {weighted_avg_lag:.2f} minutes.")
        else:
            weighted_avg_lag = peak_lag # Fallback if weights are zero
            print("Could not calculate weighted average, using peak lag.")
            
    else:
        print("No positive correlation found.")

    # --- 8. NEW: Plot the Correlation Curve ---
    plt.figure(figsize=(12, 6))
    plt.plot(lags_minutes, corr, label='Cross-correlation')
    plt.axvline(best_lag_minutes, color='r', linestyle='--', label=f'Best Lag: {best_lag_minutes} min')
    if 'weighted_avg_lag' in locals():
        plt.axvline(weighted_avg_lag, color='g', linestyle='--', label=f'Weighted Avg Lag: {weighted_avg_lag:.2f} min')
    plt.title('Cross-Correlation of CCTV vs. API')
    plt.xlabel('Lag (Minutes)\n(Positive = API is behind CCTV)')
    plt.ylabel('Correlation Score')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    # Save the second plot
    plt.savefig(OUTPUT_DIR / "cross_correlation_plot.png")

else:
    print("Error: No overlapping data found between the CCTV and API datasets after resampling.")
