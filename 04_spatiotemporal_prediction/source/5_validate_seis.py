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
CLEAN_STATES_FILE = 'df_clean_binned_states_SEIS.csv' # <-- Our new 3-state data
CLUSTERS_FILE = 'road_clusters.csv'
PARAM_FILE = 'ultimate_parameters_SEIS.json' # <-- Our new "Ultimate" brain
STEP_BY_STEP_REPORT = 'step_by_step_ULTIMATE_SEIS_report.csv' # <-- The Final Report

TIME_STEP_MINUTES = 1.0
SIM_STEPS_PER_INTERVAL = 15
NUM_CLUSTERS = 4
DOWNSTREAM_WEIGHT = 1.0

# --- 2. DEFINE TIME-OF-DAY PERIODS (Must match Script 3) ---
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

# --- MODIFIED: Function to get all 4 SEIS parameters ---
def get_seis_params_for_road(timestamp, road_id, road_clusters, params_dict):
    current_time = timestamp.time()
    
    # Determine Time Period
    if PERIODS["AM_PEAK"][0] <= current_time <= PERIODS["AM_PEAK"][1]:
        period_key = "AM_PEAK"
    elif PERIODS["MID_DAY"][0] <= current_time <= PERIODS["MID_DAY"][1]:
        period_key = "MID_DAY"
    elif PERIODS["PM_PEAK"][0] <= current_time <= PERIODS["PM_PEAK"][1]:
        period_key = "PM_PEAK"
    else:
        period_key = "MID_DAY" # Default fallback
        
    # Determine Cluster
    try:
        cluster_id = road_clusters.loc[road_id, 'Cluster']
        cluster_key = f"Cluster_{cluster_id}"
    except KeyError:
        cluster_key = "Cluster_0" # Default fallback

    # Get the specific params
    params = params_dict.get(period_key, {}).get(cluster_key)
    
    if params:
        # Return all 4 learned parameters
        return params['beta'], params['sigma'], params['mu'], params['upstream_weight']
    else:
        # Fallback in case a combination wasn't fitted
        try:
            p_default = params_dict["MID_DAY"]["Cluster_0"]
            return p_default["beta"], p_default["sigma"], p_default["mu"], p_default["upstream_weight"]
        except:
             return 0.1, 0.1, 0.1, 0.5 # Absolute fallback

# --- MODIFIED: SEIS Simulation Step Function ---
def run_seis_simulation_step(current_state, graph, road_clusters, params_dict, timestamp):
    next_state = current_state.copy()
    all_links = list(graph.nodes())
    
    # --- Calculate probabilities and neighbor counts first ---
    road_params = {}
    infected_neighbors_count = {}
    
    for link_id in all_links:
        # Get all 4 parameters for this specific road at this specific time
        beta, sigma, mu, upstream_weight = get_seis_params_for_road(timestamp, link_id, road_clusters, params_dict)
        
        # Calculate this road's 1-min probabilities
        p_beta = 1 - np.exp(-beta * TIME_STEP_MINUTES)
        p_sigma = 1 - np.exp(-sigma * TIME_STEP_MINUTES)
        p_mu = 1 - np.exp(-mu * TIME_STEP_MINUTES)
        
        road_params[link_id] = (p_beta, p_sigma, p_mu, upstream_weight)
        
        # Calculate this road's infected neighbor count (from current state)
        weighted_infected_count = 0.0
        for neighbor in graph.successors(link_id):
            if current_state.get(neighbor, 'S') == 'I':
                weighted_infected_count += DOWNSTREAM_WEIGHT
        for neighbor in graph.predecessors(link_id):
            if current_state.get(neighbor, 'S') == 'I':
                weighted_infected_count += upstream_weight
        infected_neighbors_count[link_id] = weighted_infected_count

    # --- Run transitions ---
    for link_id in all_links:
        state = current_state.get(link_id, 'S')
        p_beta, p_sigma, p_mu, _ = road_params[link_id]
        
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

# --- 4. Main Validation Loop ---
try:
    G = load_graph(GRAPH_FILE)
    if G:
        print(f"Loading ground-truth data from '{CLEAN_STATES_FILE}'...")
        df_truth = pd.read_csv(CLEAN_STATES_FILE, parse_dates=['TimeBin'])
        df_truth = df_truth.sort_values(by='TimeBin')
        
        print(f"Loading road clusters from '{CLUSTERS_FILE}'...")
        road_clusters = pd.read_csv(CLUSTERS_FILE, index_col='Routeid')

        print(f"Loading 'ULTIMATE' parameters from '{PARAM_FILE}'...")
        with open(PARAM_FILE, 'r') as f:
            spatiotemporal_params = json.load(f)
        print("All files loaded successfully.")
        
        time_bins = sorted(df_truth['TimeBin'].unique())
        all_road_ids = list(G.nodes())
        
        validation_results = []
        
        print(f"\n--- Running {len(time_bins) - 1} one-step-ahead SEIS predictions ---")
        
        for i in range(len(time_bins) - 1):
            t_start = time_bins[i]
            t_end = time_bins[i+1]
            
            df_start = df_truth[df_truth['TimeBin'] == t_start]
            start_state = {road: 'S' for road in all_road_ids}
            start_state.update(dict(zip(df_start['Routeid'], df_start['State'])))
            
            predicted_state = start_state.copy()
            sim_time = t_start
            for _ in range(SIM_STEPS_PER_INTERVAL):
                predicted_state = run_seis_simulation_step(
                    predicted_state, G, road_clusters, spatiotemporal_params, sim_time
                )
                sim_time += pd.Timedelta(minutes=1) 
            
            df_end = df_truth[df_truth['TimeBin'] == t_end]
            actual_state = {road: 'S' for road in all_road_ids}
            actual_state.update(dict(zip(df_end['Routeid'], df_end['State'])))

            # --- MODIFIED: Compare S, E, and I ---
            y_pred = [predicted_state.get(road, 'S') for road in all_road_ids]
            y_true = [actual_state.get(road, 'S') for road in all_road_ids]
            
            acc = accuracy_score(y_true, y_pred)
            # Define all possible labels for the confusion matrix
            labels = ['S', 'E', 'I']
            cm = confusion_matrix(y_true, y_pred, labels=labels)
            
            # Get the diagonal (correct predictions)
            true_S = cm[0, 0]
            true_E = cm[1, 1]
            true_I = cm[2, 2]
            
            validation_results.append({
                'StartTime': t_start,
                'PredictionTime': t_end,
                'Accuracy': acc,
                'True_S': true_S,
                'True_E': true_E,
                'True_I': true_I
            })
            
            # --- MODIFIED: More detailed print ---
            print(f"  Predicted {t_end.time()}: "
                  f"Acc={acc*100:.2f}%  |  "
                  f"True S: {true_S:<3d} |  "
                  f"True E: {true_E:<3d} |  "
                  f"True I: {true_I:<3d}")

        # --- 5. Report Final Results ---
        print("\n--- Validation Complete ---")
        df_report = pd.DataFrame(validation_results)
        
        avg_accuracy = df_report['Accuracy'].mean()
        
        print("\n--- Overall Model Performance (ULTIMATE SEIS MODEL) ---")
        print(f"  Average 15-min Prediction Accuracy: {avg_accuracy*100:.2f}%")
        print("--------------------------------------------------")
        print(f"  Total Correct 'S' Predictions: {df_report['True_S'].sum()}")
        print(f"  Total Correct 'E' Predictions: {df_report['True_E'].sum()}")
        print(f"  Total Correct 'I' Predictions: {df_report['True_I'].sum()}")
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