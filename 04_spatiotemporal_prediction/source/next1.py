import pandas as pd
import numpy as np
from scipy.integrate import odeint
from scipy.optimize import minimize
import json
import sys
from datetime import time

# --- 1. CONFIGURATION ---
CURVE_FILE = 'empirical_c_t_curve.csv'
TIME_COLUMN_NAME = 'TimeBin'
OUTPUT_FILE = 'dynamic_parameters.json'

# --- 2. DEFINE TIME-OF-DAY PERIODS ---
# Based on your data, we'll define three periods.
# You can adjust these times if you like.
PERIODS = {
    "AM_PEAK": (time(8, 0), time(11, 0)),
    "MID_DAY": (time(11, 15), time(17, 0)),
    "PM_PEAK": (time(17, 15), time(22, 0)) # Covers the rest of your data
}

# --- 3. MODEL AND OBJECTIVE FUNCTIONS (from your notebook) ---
def sis_model(c, t, params):
    beta, mu = params
    dcdt = beta * c * (1 - c) - mu * c
    return dcdt

def objective(params, t_data, c_data, c0):
    try:
        c_pred = odeint(sis_model, c0, t_data, args=(params,))
        c_pred_flat = c_pred.flatten()
        rss = np.sum((c_pred_flat - c_data)**2)
        return rss
    except Exception as e:
        return np.inf

# --- 4. FITTING FUNCTION ---
def fit_period(df, period_name):
    print(f"\n--- Fitting for period: {period_name} ---")
    
    # Filter data for the current period
    start_time, end_time = PERIODS[period_name]
    df_period = df[(df[TIME_COLUMN_NAME].dt.time >= start_time) & (df[TIME_COLUMN_NAME].dt.time <= end_time)].copy()
    
    if df_period.empty:
        print(f"No data found for period {period_name}. Skipping.")
        return None
    
    # Ensure we start from a non-zero infection point
    onset_index_list = df_period[df_period['c(t)'] > 0].index
    if len(onset_index_list) == 0:
        print(f"No congestion (c(t) > 0) found in period {period_name}. Skipping.")
        return None
        
    onset_index = onset_index_list[0]
    df_fit = df_period.loc[onset_index:].copy()

    # Calculate time in minutes *relative to the start of this period*
    t_start = df_fit[TIME_COLUMN_NAME].min()
    df_fit['TimeMinutes'] = (df_fit[TIME_COLUMN_NAME] - t_start).dt.total_seconds() / 60.0

    t_data = df_fit['TimeMinutes'].values
    c_data = df_fit['c(t)'].values
    c0 = c_data[0] # Initial condition for this period
    
    print(f"Data prepared: {len(t_data)} points, starting from c(0) = {c0:.4f}")

    # Run optimization
    initial_guess = [0.1, 0.1]
    bounds = [(0, None), (0, None)]
    
    result = minimize(
        objective, 
        initial_guess, 
        args=(t_data, c_data, c0),
        method='L-BFGS-B', 
        bounds=bounds
    )

    if result.success:
        beta_fit, mu_fit = result.x
        print(f"  Optimal Beta: {beta_fit:.6f}")
        print(f"  Optimal Mu:   {mu_fit:.6f}")
        return {"beta": beta_fit, "mu": mu_fit}
    else:
        print(f"  Optimization FAILED for this period: {result.message}")
        return None

# --- 5. MAIN EXECUTION ---
try:
    print(f"Loading '{CURVE_FILE}'...")
    df_curve = pd.read_csv(CURVE_FILE)
    df_curve[TIME_COLUMN_NAME] = pd.to_datetime(df_curve[TIME_COLUMN_NAME])
    
    fitted_params = {}
    
    for period in PERIODS:
        params = fit_period(df_curve, period)
        if params:
            fitted_params[period] = params
            
    if not fitted_params:
        print("\nNo parameters were successfully fitted. Exiting.")
        sys.exit()

    # Save parameters to a JSON file
    print(f"\nSaving fitted parameters to '{OUTPUT_FILE}'...")
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(fitted_params, f, indent=4)
        
    print("\n--- Dynamic Parameter Fitting Complete ---")
    print(f"Results saved to {OUTPUT_FILE}")
    print("You can now run 'validate_dynamic_model.py'")

except FileNotFoundError:
    print(f"FATAL ERROR: '{CURVE_FILE}' not found. Did Step 3 run correctly?")
    sys.exit()
except Exception as e:
    print(f"An error occurred: {e}")