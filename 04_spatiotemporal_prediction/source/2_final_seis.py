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
CLEAN_STATES_FILE = 'df_clean_binned_states_SEIS.csv' # Our 3-state data
CLUSTERS_FILE = 'road_clusters.csv'
OUTPUT_FILE = 'final_SEIS_parameters.json' # <-- The FINAL parameter file

TIME_COLUMN_NAME = 'TimeBin'
TIME_STEP_MINUTES = 1.0
SIM_STEPS_PER_INTERVAL = 15
NUM_CLUSTERS = 4
UPSTREAM_WEIGHT = 0.5 # We'll keep our best-performing weight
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

# --- NEW SEI-S Simulation Step (sigma is removed) ---
def run_seis_simulation_step(current_state, graph, p_beta, p_mu):
    next_state = current_state.copy()
    all_links = list(graph.nodes())
    
    # --- 1. Get neighbor counts first ---
    infected_neighbors_count = {}
    for link_id in all_links:
        weighted_infected_count = 0.0
        # NOTE: We only check for 'I' neighbors to spread infection
        for neighbor in graph.successors(link_id):
            if current_state.get(neighbor, 'S') == 'I':
                weighted_infected_count += DOWNSTREAM_WEIGHT
        for neighbor in graph.predecessors(link_id):
            if current_state.get(neighbor, 'S') == 'I':
                weighted_infected_count += UPSTREAM_WEIGHT
        infected_neighbors_count[link_id] = weighted_infected_count

    # --- 2. Run transitions ---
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
            # E -> I (Progression)
            # THIS IS THE NEW RULE: It's 100% guaranteed.
            # We will handle this in the main 15-min step loop
            # For the 1-minute steps, we just keep it 'E'
            pass
        
        elif state == 'I':
            # I -> S (Recovery)
            if random.random() < p_mu:
                next_state[link_id] = 'S'
                
    return next_state

# --- 4. OBJECTIVE FUNCTION (Optimizes 2 params) ---
def objective(params, G, all_road_ids, df_period_cluster, time_bins, total_roads_in_cluster):
    
    # We are now fitting only 2 parameters
    beta, mu = params[0], params[1]
    
    if beta < 0 or mu < 0:
        return np.inf

    # Calculate 1-min probabilities
    p_beta = 1 - np.exp(-beta * TIME_STEP_MINUTES)
    p_mu = 1 - np.exp(-mu * TIME_STEP_MINUTES)
    
    pred_c_t_E = []
    pred_c_t_I = []
    
    try:
        for i in range(len(time_bins) - 1):
            t_start = time_bins[i]
            
            df_start = df_period_cluster[df_period_cluster['TimeBin'] == t_start]
            start_state = {road: 'S' for road in all_road_ids}
            start_state.update(dict(zip(df_start['Routeid'], df_start['State'])))
            
            predicted_state = start_state.copy()
            
            # Run the 1-minute simulation 15 times
            for _ in range(SIM_STEPS_PER_INTERVAL):
                predicted_state = run_seis_simulation_step(
                    predicted_state, G, p_beta, p_mu
                )

            # --- NEW E -> I LOGIC ---
            # After 15 1-min steps, any road *still* in 'E' state
            # is forced to 'I' for the final 15-min prediction.
            final_predicted_state = predicted_state.copy()
            for road_id, state in predicted_state.items():
                if state == 'E':
                    final_predicted_state[road_id] = 'I'
            # --- END NEW LOGIC ---
            
            exposed_count = 0
            infected_count = 0
            for road_id in all_road_ids:
                state = final_predicted_state.get(road_id, 'S')
                if state == 'E':
                    exposed_count += 1 # This should now be 0
                elif state == 'I':
                    infected_count += 1
            
            pred_c_t_E.append(exposed_count / total_roads_in_cluster)
            pred_c_t_I.append(infected_count / total_roads_in_cluster)
    
        # Get actual 'E' curve
        df_actual_E = df_period_cluster[df_period_cluster['State'] == 'E']
        c_t_actual_E = (df_actual_E.groupby('TimeBin')['State'].count() / total_roads_in_cluster).reindex(time_bins, fill_value=0)
        c_t_actual_E = c_t_actual_E.iloc[1:].values
        
        # Get actual 'I' curve
        df_actual_I = df_period_cluster[df_period_cluster['State'] == 'I']
        c_t_actual_I = (df_actual_I.groupby('TimeBin')['State'].count() / total_roads_in_cluster).reindex(time_bins, fill_value=0)
        c_t_actual_I = c_t_actual_I.iloc[1:].values
        
        min_len = min(len(pred_c_t_I), len(c_t_actual_I))
        if min_len == 0:
            return np.inf

        # Calculate Total RSS
        rss_E = np.sum((pred_c_t_E[:min_len] - c_t_actual_E[:min_len])**2)
        rss_I = np.sum((pred_c_t_I[:min_len] - c_t_actual_I[:min_len])**2)
        total_rss = rss_E + rss_I # The optimizer will now try to minimize both
            
        return total_rss
        
    except Exception as e:
        return np.inf

# --- 5. MAIN FITTING SCRIPT ---
def fit_final_seis_params(df_states, road_clusters, G, period_name, cluster_id):
    print(f"\n--- Fitting SEI-S for: PERIOD={period_name}, CLUSTER={cluster_id} ---")
    
    roads_in_cluster = road_clusters[road_clusters['Cluster'] == cluster_id].index
    if len(roads_in_cluster) == 0:
        print(f"No roads found. Skipping.")
        return None
    
    df_cluster_states = df_states[df_states['Routeid'].isin(roads_in_cluster)]
    
    start_time, end_time = PERIODS[period_name]
    df_period_cluster = df_cluster_states[
        (df_cluster_states[TIME_COLUMN_NAME].dt.time >= start_time) & 
        (df_cluster_states[TIME_COLUMN_NAME].dt.time <= end_time)
    ]
    
    if df_period_cluster.empty:
        print(f"No data found. Skipping.")
        return None
        
    time_bins = sorted(df_period_cluster['TimeBin'].unique())
    if len(time_bins) < 2:
        print("Not enough time steps. Skipping.")
        return None

    total_roads_in_cluster = len(roads_in_cluster)
    all_graph_nodes = list(G.nodes())
    
    print(f"Data prepared: {len(time_bins)} time steps, {total_roads_in_cluster} roads.")

    # --- MODIFIED Optimizer Call (2 parameters) ---
    # Initial guess: [beta, mu]
    initial_guess = [0.1, 0.1]
    
    # Bounds: beta>0, mu>0
    bounds = [(0, None), (0, None)] 
    
    result = minimize(
        objective, 
        initial_guess, 
        args=(G, all_graph_nodes, df_period_cluster, time_bins, total_roads_in_cluster),
        method='L-BFGS-B', 
        bounds=bounds,
        options={'eps': 0.01, 'ftol': 1e-7}
    )

    if result.success:
        beta, mu = result.x
        print(f"  Optimal Beta (S->E):   {beta:.6f}")
        print(f"  Optimal Mu (I->S):     {mu:.6f}")
        print(f"  (Using fixed Upstream Weight: {UPSTREAM_WEIGHT})")
        print(f"  Final Error (RSS): {result.fun:.6f}")
        # We store sigma as -1 to signal to our validation script
        # that we are using the "fixed rule"
        return {"beta": beta, "sigma": -1, "mu": mu, "upstream_weight": UPSTREAM_WEIGHT}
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
    
    print(f"Loading '{CLUSTERS_FILE}'...")
    road_clusters = pd.read_csv(CLUSTERS_FILE, index_col='Routeid')
    
    final_seis_params = {}

    print("\n--- STARTING 'FINAL SEI-S' FIT (This will take a long time) ---")
    for period in PERIODS:
        final_seis_params[period] = {}
        
        for cluster_id in range(NUM_CLUSTERS):
            params = fit_final_seis_params(df_states, road_clusters, G, period, cluster_id)
            final_seis_params[period][f"Cluster_{cluster_id}"] = params

    # --- 7. SAVE PARAMETERS ---
    print(f"\nSaving all parameter sets to '{OUTPUT_FILE}'...")
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(final_seis_params, f, indent=4)
        
    print("\n--- 'Final SEI-S' Parameter Fitting Complete ---")
    print(f"Results saved to {OUTPUT_FILE}")
    print("You can now run the final validation script for the SEI-S model.")

except FileNotFoundError as e:
    print(f"FATAL ERROR: Could not find data file: {e.filename}")
    print("Please make sure all required files are present.")
    sys.exit()
except Exception as e:
    print(f"An error occurred: {e}")
    sys.exit()