import pandas as pd
import numpy as np
import networkx as nx
import random
import sys
from scipy.optimize import minimize
import json
from datetime import time

# --- 1. CONFIGURATION ---
GRAPH_FILE = 'road_network_graph.graphml'
CLEAN_STATES_FILE = 'df_clean_binned_states.csv'
CLUSTERS_FILE = 'road_clusters.csv'
OUTPUT_FILE = 'spatiotemporal_parameters_GOLD.json' # <-- New "Gold Standard" file

TIME_COLUMN_NAME = 'TimeBin'
TIME_STEP_MINUTES = 1.0
SIM_STEPS_PER_INTERVAL = 15
NUM_CLUSTERS = 4
UPSTREAM_WEIGHT = 0.5  # Our best logic from Model 3.2
DOWNSTREAM_WEIGHT = 1.0

# --- 2. DEFINE TIME-OF-DAY PERIODS ---
PERIODS = {
    "AM_PEAK": (time(8, 0), time(11, 0)),
    "MID_DAY": (time(11, 15), time(17, 0)),
    "PM_PEAK": (time(17, 15), time(22, 0))
}

# --- 3. HELPER FUNCTIONS (Copied from our validation script) ---

def load_graph(filename):
    print(f"Loading graph from '{filename}'...")
    try:
        G = nx.read_graphml(filename, node_type=int)
        print(f"Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
        return G
    except FileNotFoundError:
        print(f"FATAL ERROR: Graph file '{filename}' not found.")
        return None

# This is our "Model 3.2" logic, which we are now using for fitting
def run_simulation_step(current_state, graph, p_infect, p_recover):
    next_state = current_state.copy()
    all_links = list(graph.nodes())
    
    # --- Phase 1: Recovery (I -> S) ---
    for link_id in all_links:
        if current_state.get(link_id, 'S') == 'I':
            if random.random() < p_recover:
                next_state[link_id] = 'S'
                
    # --- Phase 2: Infection (S -> I) ---
    for link_id in all_links:
        if current_state.get(link_id, 'S') == 'S':
            if p_infect == 0: 
                continue
            
            downstream_neighbors = list(graph.successors(link_id))
            upstream_neighbors = list(graph.predecessors(link_id))
            
            weighted_infected_count = 0.0
            for neighbor in downstream_neighbors:
                if current_state.get(neighbor, 'S') == 'I':
                    weighted_infected_count += DOWNSTREAM_WEIGHT
            for neighbor in upstream_neighbors:
                if current_state.get(neighbor, 'S') == 'I':
                    weighted_infected_count += UPSTREAM_WEIGHT
            
            if weighted_infected_count > 0:
                m = weighted_infected_count
                prob_of_infection = 1 - (1 - p_infect)**m
                
                if random.random() < prob_of_infection:
                    next_state[link_id] = 'I'
                    
    return next_state

# --- 4. NEW "GOLD STANDARD" OBJECTIVE FUNCTION ---
def objective(params, G, all_road_ids, df_period_cluster, time_bins, total_roads_in_cluster):
    """
    This function is called by the optimizer. It will run a simulation
    for the *entire period* (e.g., all 3 hours of AM_PEAK)
    and return the total error.
    """
    beta, mu = params
    if beta < 0 or mu < 0: # Ensure params are valid
        return np.inf

    # Calculate 1-min probabilities from these 'params'
    p_recover = 1 - np.exp(-mu * TIME_STEP_MINUTES)
    p_infect = 1 - np.exp(-beta * TIME_STEP_MINUTES)
    
    predictions = []
    
    try:
        # Loop from the first time bin to the second-to-last
        for i in range(len(time_bins) - 1):
            t_start = time_bins[i]
            
            # Get ACTUAL state at t_start
            df_start = df_period_cluster[df_period_cluster['TimeBin'] == t_start]
            start_state = {road: 'S' for road in all_road_ids}
            start_state.update(dict(zip(df_start['Routeid'], df_start['State'])))
            
            # Predict state for t_end by running 15 1-min steps
            predicted_state = start_state.copy()
            for _ in range(SIM_STEPS_PER_INTERVAL):
                predicted_state = run_simulation_step(predicted_state, G, p_infect, p_recover)
            
            # Calculate the predicted c(t) (fraction of infected roads in this cluster)
            infected_count = 0
            for road_id in all_road_ids:
                if predicted_state.get(road_id) == 'I':
                    infected_count += 1
            
            c_t_predicted = infected_count / total_roads_in_cluster
            predictions.append(c_t_predicted)
    
        # Compare our list of predictions against the actual c(t) values
        # (We skip the first c(t) value, as it was our starting point)
        c_t_actual = df_period_cluster.groupby('TimeBin')['State_Numeric'].sum() / total_roads_in_cluster
        c_t_actual = c_t_actual.iloc[1:].values 
        
        # Ensure we're comparing arrays of the same length
        len_preds = len(predictions)
        len_actual = len(c_t_actual)
        
        if len_preds == 0 or len_actual == 0:
            return np.inf # No data to compare
            
        min_len = min(len_preds, len_actual)
        
        # Calculate Residual Sum of Squares (RSS)
        rss = np.sum((predictions[:min_len] - c_t_actual[:min_len])**2)
        
        return rss
        
    except Exception as e:
        # print(f"Simulation failed with params {params}: {e}") # Uncomment for debugging
        return np.inf

# --- 5. MAIN FITTING SCRIPT ---
def fit_spatiotemporal_params_GOLD(df_states, road_clusters, G, period_name, cluster_id):
    """
    Prepares the data and calls the optimizer.
    """
    print(f"\n--- Fitting for: PERIOD={period_name}, CLUSTER={cluster_id} ---")
    
    # --- a. Filter by Cluster ---
    roads_in_cluster = road_clusters[road_clusters['Cluster'] == cluster_id].index
    if len(roads_in_cluster) == 0:
        print(f"No roads found for Cluster {cluster_id}. Skipping.")
        return None
    
    df_cluster_states = df_states[df_states['Routeid'].isin(roads_in_cluster)]
    
    # --- b. Filter by Time ---
    start_time, end_time = PERIODS[period_name]
    df_period_cluster = df_cluster_states[
        (df_cluster_states[TIME_COLUMN_NAME].dt.time >= start_time) & 
        (df_cluster_states[TIME_COLUMN_NAME].dt.time <= end_time)
    ]
    
    if df_period_cluster.empty:
        print(f"No data found for this period/cluster combination. Skipping.")
        return None
        
    time_bins = sorted(df_period_cluster['TimeBin'].unique())
    if len(time_bins) < 2:
        print("Not enough time steps to fit. Skipping.")
        return None

    total_roads_in_cluster = len(roads_in_cluster)
    all_graph_nodes = list(G.nodes()) # We need all nodes for the simulation logic
    
    print(f"Data prepared: {len(time_bins)} time steps, {total_roads_in_cluster} roads.")

    # --- c. Run Optimization ---
    # We are optimizing the 'objective' function
    initial_guess = [0.1, 0.1]
    bounds = [(0, None), (0, None)]
    
    # We pass all the data the 'objective' function needs as 'args'
    result = minimize(
        objective, 
        initial_guess, 
        args=(G, all_graph_nodes, df_period_cluster, time_bins, total_roads_in_cluster),
        method='L-BFGS-B', # A good, fast optimizer for this
        bounds=bounds,
        options={'eps': 0.01} # Use a larger step size for faster convergence
    )

    if result.success:
        beta_fit, mu_fit = result.x
        print(f"  Optimal Beta: {beta_fit:.6f}")
        print(f"  Optimal Mu:   {mu_fit:.6f}")
        print(f"  Final Error (RSS): {result.fun:.6f}")
        return {"beta": beta_fit, "mu": mu_fit}
    else:
        print(f"  Optimization FAILED: {result.message}")
        return None

# --- 6. MAIN EXECUTION ---
try:
    G = load_graph(GRAPH_FILE)
    if not G:
        sys.exit()

    print(f"Loading '{CLEAN_STATES_FILE}'...")
    df_states = pd.read_csv(CLEAN_STATES_FILE, parse_dates=[TIME_COLUMN_NAME])
    df_states['State_Numeric'] = df_states['State'].apply(lambda x: 1 if x == 'I' else 0)
    
    print(f"Loading '{CLUSTERS_FILE}'...")
    road_clusters = pd.read_csv(CLUSTERS_FILE, index_col='Routeid')
    
    spatiotemporal_params = {}

    print("\n--- STARTING GOLD STANDARD FIT (This will take a long time) ---")
    # --- Run the nested loop ---
    for period in PERIODS:
        spatiotemporal_params[period] = {}
        
        for cluster_id in range(NUM_CLUSTERS):
            params = fit_spatiotemporal_params_GOLD(df_states, road_clusters, G, period, cluster_id)
            spatiotemporal_params[period][f"Cluster_{cluster_id}"] = params

    # --- 7. SAVE PARAMETERS ---
    print(f"\nSaving all {len(PERIODS) * NUM_CLUSTERS} parameter sets to '{OUTPUT_FILE}'...")
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(spatiotemporal_params, f, indent=4)
        
    print("\n--- Spatio-Temporal 'Gold Standard' Fitting Complete ---")
    print(f"Results saved to {OUTPUT_FILE}")
    print("You can now run '3_validate_spatiotemporal_model.py', making sure to change the PARAM_FILE variable to this new .json file.")

except FileNotFoundError as e:
    print(f"FATAL ERROR: Could not find data file: {e.filename}")
    print("Please make sure all required files are present.")
    sys.exit()
except Exception as e:
    print(f"An error occurred: {e}")
    sys.exit()