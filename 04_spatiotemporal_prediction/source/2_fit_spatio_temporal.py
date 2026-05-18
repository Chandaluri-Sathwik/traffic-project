import pandas as pd
import numpy as np
from scipy.integrate import odeint
from scipy.optimize import minimize
import json
import sys
from datetime import time

# --- 1. CONFIGURATION ---
CLEAN_STATES_FILE = 'df_clean_binned_states.csv'
CLUSTERS_FILE = 'road_clusters.csv'
OUTPUT_FILE = 'spatiotemporal_parameters.json'
TIME_COLUMN_NAME = 'TimeBin'

# Number of clusters we created
NUM_CLUSTERS = 4

# --- 2. DEFINE TIME-OF-DAY PERIODS ---
PERIODS = {
    "AM_PEAK": (time(8, 0), time(11, 0)),
    "MID_DAY": (time(11, 15), time(17, 0)),
    "PM_PEAK": (time(17, 15), time(22, 0))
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
def fit_spatiotemporal_params(df_states, road_clusters, period_name, cluster_id):
    """
    Fits beta and mu for a specific time period AND a specific road cluster.
    """
    print(f"\n--- Fitting for: PERIOD={period_name}, CLUSTER={cluster_id} ---")
    
    # --- a. Filter by Cluster ---
    # Get the list of road IDs that belong to this cluster
    roads_in_cluster = road_clusters[road_clusters['Cluster'] == cluster_id].index
    if len(roads_in_cluster) == 0:
        print(f"No roads found for Cluster {cluster_id}. Skipping.")
        return None
    
    # Filter the main state dataframe to *only* include these roads
    df_cluster_states = df_states[df_states['Routeid'].isin(roads_in_cluster)]
    
    # --- b. Filter by Time ---
    start_time, end_time = PERIODS[period_name]
    df_period_states = df_cluster_states[
        (df_cluster_states[TIME_COLUMN_NAME].dt.time >= start_time) & 
        (df_cluster_states[TIME_COLUMN_NAME].dt.time <= end_time)
    ]
    
    if df_period_states.empty:
        print(f"No data found for this period/cluster combination. Skipping.")
        return None

    # --- c. Generate the specific c(t) curve ---
    # We group by TimeBin and calculate the fraction of *this cluster's* roads that are infected
    total_roads_in_cluster = len(roads_in_cluster)
    time_group = df_period_states.groupby(TIME_COLUMN_NAME)
    c_t_curve = time_group['State_Numeric'].sum() / total_roads_in_cluster
    c_t_curve = c_t_curve.to_frame(name='c(t)').reset_index()

    # --- d. Run Optimization ---
    onset_index_list = c_t_curve[c_t_curve['c(t)'] > 0].index
    if len(onset_index_list) == 0:
        print(f"No congestion (c(t) > 0) found for this period/cluster. Skipping.")
        return None
        
    onset_index = onset_index_list[0]
    df_fit = c_t_curve.loc[onset_index:].copy()

    t_start = df_fit[TIME_COLUMN_NAME].min()
    df_fit['TimeMinutes'] = (df_fit[TIME_COLUMN_NAME] - t_start).dt.total_seconds() / 60.0

    t_data = df_fit['TimeMinutes'].values
    c_data = df_fit['c(t)'].values
    c0 = c_data[0]
    
    print(f"Data prepared: {len(t_data)} points, {total_roads_in_cluster} roads, c(0) = {c0:.4f}")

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
        print(f"  Optimization FAILED: {result.message}")
        return None

# --- 5. MAIN EXECUTION ---
try:
    print(f"Loading '{CLEAN_STATES_FILE}'...")
    df_states = pd.read_csv(CLEAN_STATES_FILE, parse_dates=[TIME_COLUMN_NAME])
    # Convert 'I'/'S' to 1/0 for aggregation
    df_states['State_Numeric'] = df_states['State'].apply(lambda x: 1 if x == 'I' else 0)
    
    print(f"Loading '{CLUSTERS_FILE}'...")
    road_clusters = pd.read_csv(CLUSTERS_FILE, index_col='Routeid')
    
    # This will be our final dictionary, e.g., {"AM_PEAK": {"Cluster_0": {...}}}
    spatiotemporal_params = {}

    # --- Run the nested loop ---
    for period in PERIODS:
        spatiotemporal_params[period] = {} # Create a sub-dict for the period
        
        for cluster_id in range(NUM_CLUSTERS):
            params = fit_spatiotemporal_params(df_states, road_clusters, period, cluster_id)
            
            # Use Cluster_ID as the key, e.g., "Cluster_0"
            spatiotemporal_params[period][f"Cluster_{cluster_id}"] = params

    # --- 6. SAVE PARAMETERS ---
    print(f"\nSaving all {len(PERIODS) * NUM_CLUSTERS} parameter sets to '{OUTPUT_FILE}'...")
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(spatiotemporal_params, f, indent=4)
        
    print("\n--- Spatio-Temporal Parameter Fitting Complete ---")
    print(f"Results saved to {OUTPUT_FILE}")
    print("You can now run '3_validate_spatiotemporal_model.py'")

except FileNotFoundError as e:
    print(f"FATAL ERROR: Could not find data file: {e.filename}")
    print("Please make sure all required files are present.")
    sys.exit()
except Exception as e:
    print(f"An error occurred: {e}")
    sys.exit()