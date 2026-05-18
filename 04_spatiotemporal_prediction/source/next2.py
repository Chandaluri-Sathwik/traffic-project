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
PARAM_FILE = 'dynamic_parameters.json' # <-- NEW: Load our parameters
STEP_BY_STEP_REPORT = 'step_by_step_DYNAMIC_report.csv' # <-- New report file

TIME_STEP_MINUTES = 1.0
SIM_STEPS_PER_INTERVAL = 15

# --- 2. DEFINE TIME-OF-DAY PERIODS (Must match Script 1) ---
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

# (Simulation function is unchanged)
def run_simulation_step(current_state, graph, p_infect, p_recover):
    next_state = current_state.copy()
    all_links = list(graph.nodes())
    
    for link_id in all_links:
        if current_state.get(link_id, 'S') == 'I':
            if random.random() < p_recover:
                next_state[link_id] = 'S'
                
    for link_id in all_links:
        if current_state.get(link_id, 'S') == 'S':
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

# --- NEW: Function to get correct parameters for the time ---
def get_params_for_time(timestamp, params_dict):
    current_time = timestamp.time()
    
    if PERIODS["AM_PEAK"][0] <= current_time <= PERIODS["AM_PEAK"][1]:
        return params_dict["AM_PEAK"]
    elif PERIODS["MID_DAY"][0] <= current_time <= PERIODS["MID_DAY"][1]:
        return params_dict["MID_DAY"]
    elif PERIODS["PM_PEAK"][0] <= current_time <= PERIODS["PM_PEAK"][1]:
        return params_dict["PM_PEAK"]
    else:
        # Default fallback (e.g., for early morning)
        return params_dict.get("MID_DAY", list(params_dict.values())[0])

# --- 4. Main Validation Loop (MODIFIED) ---
try:
    G = load_graph(GRAPH_FILE)
    if G:
        print(f"Loading ground-truth data from '{CLEAN_STATES_FILE}'...")
        df_truth = pd.read_csv(CLEAN_STATES_FILE, parse_dates=['TimeBin'])
        df_truth = df_truth.sort_values(by='TimeBin')
        
        print(f"Loading dynamic parameters from '{PARAM_FILE}'...")
        with open(PARAM_FILE, 'r') as f:
            dynamic_params = json.load(f)
        print("Parameters loaded successfully:")
        print(json.dumps(dynamic_params, indent=2))
        
        time_bins = sorted(df_truth['TimeBin'].unique())
        all_road_ids = sorted(df_truth['Routeid'].unique())
        
        validation_results = []
        
        print(f"\n--- Running {len(time_bins) - 1} one-step-ahead predictions ---")
        
        for i in range(len(time_bins) - 1):
            t_start = time_bins[i]
            t_end = time_bins[i+1]
            
            # --- a. Get ACTUAL state at t_start ---
            df_start = df_truth[df_truth['TimeBin'] == t_start]
            start_state = {road: 'S' for road in all_road_ids}
            start_state.update(dict(zip(df_start['Routeid'], df_start['State'])))
            
            # --- b. (MODIFIED) Get dynamic params and calculate probabilities ---
            params = get_params_for_time(t_start, dynamic_params)
            beta = params['beta']
            mu = params['mu']
            
            p_recover = 1 - np.exp(-mu * TIME_STEP_MINUTES)
            p_infect_per_neighbor = 1 - np.exp(-beta * TIME_STEP_MINUTES)
            
            # --- c. Predict state for t_end ---
            predicted_state = start_state.copy()
            for _ in range(SIM_STEPS_PER_INTERVAL):
                predicted_state = run_simulation_step(
                    predicted_state, G, p_infect_per_neighbor, p_recover
                )
            
            # --- d. Get ACTUAL state at t_end ---
            df_end = df_truth[df_truth['TimeBin'] == t_end]
            actual_state = {road: 'S' for road in all_road_ids}
            actual_state.update(dict(zip(df_end['Routeid'], df_end['State'])))

            # --- e. Compare Prediction vs. Actual ---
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
                'Beta_Used': beta,
                'Mu_Used': mu,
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
        
        print("\n--- Overall Model Performance (DYNAMIC MODEL) ---")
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
except Exception as e:
    print(f"\nAn error occurred during the validation: {e}")