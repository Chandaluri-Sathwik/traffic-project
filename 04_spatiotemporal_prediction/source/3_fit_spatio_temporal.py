import pandas as pd
import numpy as np
import networkx as nx
import random
import sys
from sklearn.metrics import accuracy_score, confusion_matrix
import json
from datetime import time

# --- 1. CONFIGURATION ---
GRAPH_FILE = 'road_network_graph.graphml'
CLEAN_STATES_FILE = 'df_clean_binned_states.csv'
CLUSTERS_FILE = 'road_clusters.csv'
PARAM_FILE = 'spatiotemporal_parameters.json' # <-- Our new "brain"
STEP_BY_STEP_REPORT = 'step_by_step_SPATIOTEMPORAL_report.csv' # <-- New final report

TIME_STEP_MINUTES = 1.0
SIM_STEPS_PER_INTERVAL = 15
NUM_CLUSTERS = 4 # From Script 1

# --- 2. DEFINE TIME-OF-DAY PERIODS (Must match Script 2) ---
PERIODS = {
    "AM_PEAK": (time(8, 0), time(11, 0)),
    "MID_DAY": (time(11, 15), time(17, 0)),
    "PM_PEAK": (time(17, 15), time(22, 0))
}

# --- 3. Helper Functions ---
def load_graph(filename):
    print(f"Loading graph from '{filename}'...")
    try:
        G = nx.read_graphml(filename, node_type=int)
        print(f"Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
        return G
    except FileNotFoundError:
        print(f"FATAL ERROR: Graph file '{filename}' not found.")
        return None

# --- NEW: Function to get correct parameters for a specific TIME and ROAD ---
def get_params_for_road(timestamp, road_id, road_clusters, params_dict):
    current_time = timestamp.time()
    
    # Determine Time Period
    if PERIODS["AM_PEAK"][0] <= current_time <= PERIODS["AM_PEAK"][1]:
        period_key = "AM_PEAK"
    elif PERIODS["MID_DAY"][0] <= current_time <= PERIODS["MID_DAY"][1]:
        period_key = "MID_DAY"
    elif PERIODS["PM_PEAK"][0] <= current_time <= PERIODS["PM_PEAK"][1]:
        period_key = "PM_PEAK"
    else:
        # Default fallback (e.g., early morning)
        period_key = "MID_DAY" 
        
    # Determine Cluster
    try:
        cluster_id = road_clusters.loc[road_id, 'Cluster']
        cluster_key = f"Cluster_{cluster_id}"
    except KeyError:
        # Fallback if road_id isn't in cluster map
        cluster_key = "Cluster_0" 

    # Get the specific params
    params = params_dict.get(period_key, {}).get(cluster_key)
    
    if params:
        return params['beta'], params['mu']
    else:
        # Fallback in case a combination wasn't fitted (e.g., no congestion)
        # Use the "MID_DAY", "Cluster_0" params as a safe default
        try:
            return params_dict["MID_DAY"]["Cluster_0"]["beta"], params_dict["MID_DAY"]["Cluster_0"]["mu"]
        except:
             return 0.1, 0.1 # Absolute fallback

# --- MODIFIED Simulation Step Function ---
def run_simulation_step(current_state, graph, road_clusters, params_dict, timestamp):
    next_state = current_state.copy()
    all_links = list(graph.nodes())
    
    # --- Calculate all probabilities first (this is much faster) ---
    # Create a dictionary mapping each road_id to its (p_infect, p_recover)
    road_probs = {}
    for link_id in all_links:
        beta, mu = get_params_for_road(timestamp, link_id, road_clusters, params_dict)
        p_recover = 1 - np.exp(-mu * TIME_STEP_MINUTES)
        p_infect_per_neighbor = 1 - np.exp(-beta * TIME_STEP_MINUTES)
        road_probs[link_id] = (p_infect_per_neighbor, p_recover)

    # --- Phase 1: Recovery (I -> S) ---
    for link_id in all_links:
        if current_state.get(link_id, 'S') == 'I':
            _, p_recover = road_probs[link_id] # Get this road's specific p_recover
            if random.random() < p_recover:
                next_state[link_id] = 'S'
                
    # --- Phase 2: Infection (S -> I) ---
    for link_id in all_links:
        if current_state.get(link_id, 'S') == 'S':
            p_infect, _ = road_probs[link_id] # Get this road's specific p_infect
            if p_infect == 0: # Optimization: if beta is 0, can't be infected
                continue
                
            downstream_neighbors = list(graph.successors(link_id))
            if not downstream_neighbors:
                continue
            
            infected_neighbor_count = 0
            for neighbor in downstream_neighbors:
                if current_state.get(neighbor, 'S') == 'I':
                    infected_neighbor_count += 1
            
            if infected_neighbor_count > 0:
                m = infected_neighbor_count
                prob_of_infection = 1 - (1 - p_infect)**m
                
                if random.random() < prob_of_infection:
                    next_state[link_id] = 'I'
                    
    return next_state

# --- 4. Main Validation Loop (MODIFIED) ---
try:
    G = load_graph(GRAPH_FILE)
    if G:
        print(f"Loading ground-truth data from '{CLEAN_STATES_FILE}'...")
        df_truth = pd.read_csv(CLEAN_STATES_FILE, parse_dates=['TimeBin'])
        df_truth = df_truth.sort_values(by='TimeBin')
        
        print(f"Loading road clusters from '{CLUSTERS_FILE}'...")
        road_clusters = pd.read_csv(CLUSTERS_FILE, index_col='Routeid')

        print(f"Loading spatiotemporal parameters from '{PARAM_FILE}'...")
        with open(PARAM_FILE, 'r') as f:
            spatiotemporal_params = json.load(f)
        print("All files loaded successfully.")
        
        time_bins = sorted(df_truth['TimeBin'].unique())
        all_road_ids = list(G.nodes()) # Use nodes from graph for consistency
        
        validation_results = []
        
        print(f"\n--- Running {len(time_bins) - 1} one-step-ahead predictions ---")
        
        for i in range(len(time_bins) - 1):
            t_start = time_bins[i]
            t_end = time_bins[i+1]
            
            # --- a. Get ACTUAL state at t_start ---
            df_start = df_truth[df_truth['TimeBin'] == t_start]
            start_state = {road: 'S' for road in all_road_ids}
            start_state.update(dict(zip(df_start['Routeid'], df_start['State'])))
            
            # --- b. Predict state for t_end ---
            predicted_state = start_state.copy()
            
            # We must simulate each 1-minute step with the correct time
            sim_time = t_start
            for _ in range(SIM_STEPS_PER_INTERVAL):
                predicted_state = run_simulation_step(
                    predicted_state, G, road_clusters, spatiotemporal_params, sim_time
                )
                sim_time += pd.Timedelta(minutes=1) # Advance the 1-minute time
            
            # --- c. Get ACTUAL state at t_end ---
            df_end = df_truth[df_truth['TimeBin'] == t_end]
            actual_state = {road: 'S' for road in all_road_ids}
            actual_state.update(dict(zip(df_end['Routeid'], df_end['State'])))

            # --- d. Compare Prediction vs. Actual ---
            y_pred = [predicted_state.get(road, 'S') for road in all_road_ids]
            y_true = [actual_state.get(road, 'S') for road in all_road_ids]
            
            acc = accuracy_score(y_true, y_pred)
            cm = confusion_matrix(y_true, y_pred, labels=['S', 'I'])
            
            true_susceptible = cm[0, 0]
            true_infected = cm[1, 1]
            false_infected = cm[0, 1]
            false_susceptible = cm[1, 0]
            
            validation_results.append({
                'StartTime': t_start,
                'PredictionTime': t_end,
                'Accuracy': acc,
                'True_I': true_infected,
                'False_I (S->I Error)': false_infected,
                'False_S (I->S Error)': false_susceptible
            })
            
            print(f"  Predicted {t_end.time()}: "
                  f"Acc={acc*100:.2f}%  |  "
                  f"True 'I': {true_infected:3d}  |  "
                  f"False 'I': {false_infected:3d}  |  "
                  f"False 'S': {false_susceptible:3d}")

        # --- 5. Report Final Results ---
        print("\n--- Validation Complete ---")
        df_report = pd.DataFrame(validation_results)
        
        avg_accuracy = df_report['Accuracy'].mean()
        
        print("\n--- Overall Model Performance (SPATIO-TEMPORAL MODEL) ---")
        print(f"  Average 15-min Prediction Accuracy: {avg_accuracy*100:.2f}%")
        print("--------------------------------------------------")
        print(f"  Total S->I Errors (False Infected): {df_report['False_I (S->I Error)'].sum()}")
        print(f"  Total I->S Errors (False Susceptible): {df_report['False_S (I->S Error)'].sum()}")
        print("--------------------------------------------------")

        df_report.to_csv(STEP_BY_STEP_REPORT, index=False)
        print(f"\nDetailed step-by-step report saved to '{STEP_BY_STEP_REPORT}'")

except FileNotFoundError as e:
    print(f"\nFATAL ERROR: Could not find data file: {e.filename}")
    print("Please make sure all required files are present.")
    sys.exit()
except Exception as e:
    print(f"\nAn error occurred during the validation: {e}")
    sys.exit()