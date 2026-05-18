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
OUTPUT_FILE = 'ultimate_spatiotemporal_parameters.json' # This will be trained on ALL data

TIME_COLUMN_NAME = 'TimeBin'
TIME_STEP_MINUTES = 1.0
SIM_STEPS_PER_INTERVAL = 15
NUM_CLUSTERS = 4
DOWNSTREAM_WEIGHT = 1.0

# --- 2. DEFINE TIME-OF-DAY PERIODS ---
PERIODS = {
    "AM_PEAK": (time(8, 0), time(11, 0)),
    "MID_DAY": (time(11, 15), time(17, 0)),
    "PM_PEAK": (time(17, 15), time(22, 0))
}

# --- 3. HELPER FUNCTIONS ---
def load_graph(filename):
    print(f"Loading graph from '{filename}'...")
    try:
        G = nx.read_graphml(filename, node_type=int)
        print(f"Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
        return G
    except FileNotFoundError:
        print(f"FATAL ERROR: Graph file '{filename}' not found.")
        return None

# --- Simulation Step (accepts upstream_weight) ---
def run_simulation_step(current_state, graph, p_infect, p_recover, upstream_weight):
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
                    weighted_infected_count += upstream_weight
            
            if weighted_infected_count > 0:
                m = weighted_infected_count
                prob_of_infection = 1 - (1 - p_infect)**m
                
                if random.random() < prob_of_infection:
                    next_state[link_id] = 'I'
                    
    return next_state

# --- 4. "ULTIMATE" OBJECTIVE FUNCTION (MODIFIED with 2x Penalty) ---
def objective(params, G, all_graph_nodes, roads_in_cluster_list, df_period_cluster, time_bins, total_roads_in_cluster):
    
    beta, mu, upstream_weight = params[0], params[1], params[2]
    
    p_recover = 1 - np.exp(-mu * TIME_STEP_MINUTES)
    p_infect = 1 - np.exp(-beta * TIME_STEP_MINUTES)
    
    total_error = 0.0
    
    try:
        for i in range(len(time_bins) - 1):
            t_start = time_bins[i]
            t_end = time_bins[i+1]
            
            # --- 1. Get Start State (t) for ALL nodes ---
            df_start = df_period_cluster[df_period_cluster['TimeBin'] == t_start]
            start_state = {road: 'S' for road in all_graph_nodes} 
            start_state.update(dict(zip(df_start['Routeid'], df_start['State']))) 
            
            # --- 2. Get Actual End State (t+1) for ONLY CLUSTER nodes ---
            df_end = df_period_cluster[df_period_cluster['TimeBin'] == t_end]
            actual_end_state = {road: 'S' for road in roads_in_cluster_list} 
            actual_end_state.update(dict(zip(df_end['Routeid'], df_end['State'])))

            # --- 3. Run Simulation on whole graph ---
            predicted_state = start_state.copy()
            for _ in range(SIM_STEPS_PER_INTERVAL):
                predicted_state = run_simulation_step(
                    predicted_state, G, p_infect, p_recover, upstream_weight 
                )
            
            # --- 4. Calculate Weighted Error (Link-by-Link) for CLUSTER nodes ---
            for road_id in roads_in_cluster_list:
                pred_s = predicted_state.get(road_id, 'S') 
                act_s = actual_end_state.get(road_id, 'S')
                
                if pred_s == 'S' and act_s == 'I':
                    # False Susceptible (False Negative) - HIGH PENALTY
                    total_error += 2.0  # <--- SET TO 2.0
                elif pred_s == 'I' and act_s == 'S':
                    # False Infected (False Positive) - LOW PENALTY
                    total_error += 1.0  
                # (Else, pred_s == act_s, error is 0)
        
        if total_error == 0:
            if len(time_bins) < 2: return np.inf
            return 0.0 
            
        return total_error
        
    except Exception as e:
        return np.inf

# --- 5. MAIN FITTING SCRIPT (MODIFIED with new bounds) ---
def fit_ultimate_params(df_states, road_clusters, G, period_name, cluster_id):
    print(f"\n--- Fitting for: PERIOD={period_name}, CLUSTER={cluster_id} ---")
    
    roads_in_cluster = road_clusters[road_clusters['Cluster'] == cluster_id].index
    if len(roads_in_cluster) == 0:
        print(f"No roads found for Cluster {cluster_id}. Skipping.")
        return None
    
    roads_in_cluster_list = list(roads_in_cluster)
    df_cluster_states = df_states[df_states['Routeid'].isin(roads_in_cluster)]
    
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
    all_graph_nodes = list(G.nodes())
    
    print(f"Data prepared: {len(time_bins)} time steps, {total_roads_in_cluster} roads.")

    # --- MODIFIED Optimizer Call ---
    # Initial guess: [beta, mu, upstream_weight]
    initial_guess = [0.1, 0.1, 0.5] 
    
    # --- *** NEW BOUNDS *** ---
    MIN_RATE_VALUE = 1e-6 
    MIN_WEIGHT_VALUE = 0.001
    MAX_WEIGHT_VALUE = 0.999

    # Bounds: beta > 1e-6, mu > 1e-6, 0.001 <= weight <= 0.999
    bounds = [
        (MIN_RATE_VALUE, None),           # beta
        (MIN_RATE_VALUE, None),           # mu
        (MIN_WEIGHT_VALUE, MAX_WEIGHT_VALUE)  # upstream_weight
    ] 
    
    result = minimize(
        objective, 
        initial_guess, 
        args=(G, all_graph_nodes, roads_in_cluster_list, df_period_cluster, time_bins, total_roads_in_cluster),
        method='L-BFGS-B', 
        bounds=bounds,
        options={'eps': 0.01, 'ftol': 1e-7} 
    )

    if result.success:
        beta_fit, mu_fit, weight_fit = result.x
        print(f"  Optimal Beta:    {beta_fit:.6f}")
        print(f"  Optimal Mu:      {mu_fit:.6f}")
        print(f"  Optimal Weight:  {weight_fit:.6f}")
        print(f"  Final Error (Weighted): {result.fun:.6f}")
        return {"beta": beta_fit, "mu": mu_fit, "upstream_weight": weight_fit}
    else:
        print(f"  Optimization FAILED: {result.message}")
        return None

# --- 6. MAIN EXECUTION (TRAINS ON ALL DATA) ---
try:
    G = load_graph(GRAPH_FILE)
    if not G:
        sys.exit()

    print(f"Loading '{CLEAN_STATES_FILE}'...")
    # Load all data for training
    df_states = pd.read_csv(CLEAN_STATES_FILE, parse_dates=[TIME_COLUMN_NAME])
    df_states['State_Numeric'] = df_states['State'].apply(lambda x: 1 if x == 'I' else 0)
    
    print(f"Training on all available data ({len(df_states[TIME_COLUMN_NAME].dt.date.unique())} days found).")
    
    print(f"Loading '{CLUSTERS_FILE}'...")
    road_clusters = pd.read_csv(CLUSTERS_FILE, index_col='Routeid')
    
    ultimate_params = {}

    print("\n--- STARTING 'ULTIMATE' FIT (This will take a very long time) ---")
    for period in PERIODS:
        ultimate_params[period] = {}
        
        for cluster_id in range(NUM_CLUSTERS):
            # Pass the full df_states (all data) to the fitting function
            params = fit_ultimate_params(df_states, road_clusters, G, period, cluster_id)
            ultimate_params[period][f"Cluster_{cluster_id}"] = params

    # --- 7. SAVE PARAMETERS ---
    print(f"\nSaving all parameter sets to '{OUTPUT_FILE}'...")
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(ultimate_params, f, indent=4)
        
    print("\n--- 'Ultimate' Parameter Fitting Complete ---")
    print(f"Results saved to {OUTPUT_FILE}")
    print("You can now run the validation or simulation script.")

except FileNotFoundError as e:
    print(f"FATAL ERROR: Could not find data file: {e.filename}")
    print("Please make sure all required files are present.")
    sys.exit()
except Exception as e:
    print(f"An error occurred: {e}")
    sys.exit()