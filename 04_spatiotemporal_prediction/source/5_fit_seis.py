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
CLEAN_STATES_FILE = 'df_clean_binned_states_SEIS.csv' # <-- Our new 3-state data
CLUSTERS_FILE = 'road_clusters.csv'
OUTPUT_FILE = 'ultimate_parameters_SEIS.json' # <-- Our new "Ultimate" brain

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

# --- NEW SEIS Simulation Step Function ---
def run_seis_simulation_step(current_state, graph, p_beta, p_sigma, p_mu, upstream_weight):
    next_state = current_state.copy()
    all_links = list(graph.nodes())
    
    # --- Process states in a specific order to prevent cascading errors ---
    # S -> E (Infection)
    # E -> I (Progression)
    # I -> S (Recovery)
    
    # Create a dictionary of infected neighbors first
    infected_neighbors_count = {}
    for link_id in all_links:
        weighted_infected_count = 0.0
        
        downstream_neighbors = list(graph.successors(link_id))
        upstream_neighbors = list(graph.predecessors(link_id))
        
        for neighbor in downstream_neighbors:
            if current_state.get(neighbor, 'S') == 'I': # Only 'I' state can infect
                weighted_infected_count += DOWNSTREAM_WEIGHT
        for neighbor in upstream_neighbors:
            if current_state.get(neighbor, 'S') == 'I':
                weighted_infected_count += upstream_weight
        
        infected_neighbors_count[link_id] = weighted_infected_count

    # --- Run transitions ---
    for link_id in all_links:
        state = current_state.get(link_id, 'S')
        
        if state == 'S':
            # S -> E (Infection)
            if p_beta > 0:
                m = infected_neighbors_count[link_id]
                if m > 0:
                    prob_of_infection = 1 - (1 - p_beta)**m
                    if random.random() < prob_of_infection:
                        next_state[link_id] = 'E'
        
        elif state == 'E':
            # E -> I (Progression to Full Infection)
            if random.random() < p_sigma:
                next_state[link_id] = 'I'
        
        elif state == 'I':
            # I -> S (Recovery)
            if random.random() < p_mu:
                next_state[link_id] = 'S'
                
    return next_state

# --- 4. "ULTIMATE" SEIS OBJECTIVE FUNCTION (Optimizes 4 params) ---
def objective(params, G, all_road_ids, df_period_cluster, time_bins, total_roads_in_cluster):
    
    # We are now fitting 4 parameters
    beta, sigma, mu, upstream_weight = params[0], params[1], params[2], params[3]
    
    if beta < 0 or sigma < 0 or mu < 0 or upstream_weight < 0: # Ensure params are valid
        return np.inf

    # Calculate 1-min probabilities from these 'params'
    p_beta = 1 - np.exp(-beta * TIME_STEP_MINUTES)  # S -> E
    p_sigma = 1 - np.exp(-sigma * TIME_STEP_MINUTES) # E -> I
    p_mu = 1 - np.exp(-mu * TIME_STEP_MINUTES)      # I -> S
    
    pred_c_t_E = [] # Predicted fraction of Exposed
    pred_c_t_I = [] # Predicted fraction of Infected
    
    try:
        for i in range(len(time_bins) - 1):
            t_start = time_bins[i]
            
            df_start = df_period_cluster[df_period_cluster['TimeBin'] == t_start]
            start_state = {road: 'S' for road in all_road_ids}
            start_state.update(dict(zip(df_start['Routeid'], df_start['State'])))
            
            predicted_state = start_state.copy()
            for _ in range(SIM_STEPS_PER_INTERVAL):
                predicted_state = run_seis_simulation_step(
                    predicted_state, G, p_beta, p_sigma, p_mu, upstream_weight
                )
            
            # Calculate the predicted c(t) for *both* E and I
            exposed_count = 0
            infected_count = 0
            for road_id in all_road_ids:
                state = predicted_state.get(road_id, 'S')
                if state == 'E':
                    exposed_count += 1
                elif state == 'I':
                    infected_count += 1
            
            pred_c_t_E.append(exposed_count / total_roads_in_cluster)
            pred_c_t_I.append(infected_count / total_roads_in_cluster)
    
        # --- Compare our predictions against the actual c(t) values ---
        
        # Get actual 'E' curve
        df_actual_E = df_period_cluster[df_period_cluster['State'] == 'E']
        c_t_actual_E = (df_actual_E.groupby('TimeBin')['State'].count() / total_roads_in_cluster).reindex(time_bins, fill_value=0)
        c_t_actual_E = c_t_actual_E.iloc[1:].values
        
        # Get actual 'I' curve
        df_actual_I = df_period_cluster[df_period_cluster['State'] == 'I']
        c_t_actual_I = (df_actual_I.groupby('TimeBin')['State'].count() / total_roads_in_cluster).reindex(time_bins, fill_value=0)
        c_t_actual_I = c_t_actual_I.iloc[1:].values
        
        # Ensure we're comparing arrays of the same length
        min_len = min(len(pred_c_t_I), len(c_t_actual_I))
        if min_len == 0:
            return np.inf

        # Calculate Total RSS (we care about both E and I errors)
        rss_E = np.sum((pred_c_t_E[:min_len] - c_t_actual_E[:min_len])**2)
        rss_I = np.sum((pred_c_t_I[:min_len] - c_t_actual_I[:min_len])**2)
        total_rss = rss_E + rss_I # Optimize to minimize total error
            
        return total_rss
        
    except Exception as e:
        return np.inf

# --- 5. MAIN FITTING SCRIPT ---
def fit_ultimate_seis_params(df_states, road_clusters, G, period_name, cluster_id):
    print(f"\n--- Fitting SEIS for: PERIOD={period_name}, CLUSTER={cluster_id} ---")
    
    roads_in_cluster = road_clusters[road_clusters['Cluster'] == cluster_id].index
    if len(roads_in_cluster) == 0:
        print(f"No roads found for Cluster {cluster_id}. Skipping.")
        return None
    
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

    # --- MODIFIED Optimizer Call (4 parameters) ---
    # Initial guess: [beta, sigma, mu, upstream_weight]
    initial_guess = [0.1, 0.1, 0.1, 0.5] # Start our guess at 0.5
    
    # Bounds: beta>0, sigma>0, mu>0, 0<=weight<=1
    bounds = [(0, None), (0, None), (0, None), (0.0, 1.0)] 
    
    result = minimize(
        objective, 
        initial_guess, 
        args=(G, all_graph_nodes, df_period_cluster, time_bins, total_roads_in_cluster),
        method='L-BFGS-B', 
        bounds=bounds,
        options={'eps': 0.01, 'ftol': 1e-7}
    )

    if result.success:
        beta, sigma, mu, weight = result.x
        print(f"  Optimal Beta (S->E):   {beta:.6f}")
        print(f"  Optimal Sigma (E->I):  {sigma:.6f}")
        print(f"  Optimal Mu (I->S):     {mu:.6f}")
        print(f"  Optimal Weight: {weight:.6f}")
        print(f"  Final Error (RSS): {result.fun:.6f}")
        return {"beta": beta, "sigma": sigma, "mu": mu, "upstream_weight": weight}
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
    # Note: We keep states as 'S', 'E', 'I' strings this time
    
    print(f"Loading '{CLUSTERS_FILE}'...")
    road_clusters = pd.read_csv(CLUSTERS_FILE, index_col='Routeid')
    
    ultimate_seis_params = {}

    print("\n--- STARTING 'ULTIMATE SEIS' FIT (This will take a very long time) ---")
    for period in PERIODS:
        ultimate_seis_params[period] = {}
        
        for cluster_id in range(NUM_CLUSTERS):
            params = fit_ultimate_seis_params(df_states, road_clusters, G, period, cluster_id)
            ultimate_seis_params[period][f"Cluster_{cluster_id}"] = params

    # --- 7. SAVE PARAMETERS ---
    print(f"\nSaving all parameter sets to '{OUTPUT_FILE}'...")
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(ultimate_seis_params, f, indent=4)
        
    print("\n--- 'Ultimate SEIS' Parameter Fitting Complete ---")
    print(f"Results saved to {OUTPUT_FILE}")
    print("You can now run the final validation script for the SEIS model.")

except FileNotFoundError as e:
    print(f"FATAL ERROR: Could not find data file: {e.filename}")
    print("Please make sure all required files are present.")
    sys.exit()
except Exception as e:
    print(f"An error occurred: {e}")
    sys.exit()