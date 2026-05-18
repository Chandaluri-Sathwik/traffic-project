import pandas as pd
import numpy as np
import networkx as nx
import random
import sys
from sklearn.metrics import accuracy_score, confusion_matrix

# --- 1. CONFIGURATION ---

# These are the fitted rates (per minute) from your Step 4 (Cell 102)
YOUR_BETA_FIT = 1.144948
YOUR_MU_FIT = 1.075639

# These are the files your notebook uses/creates
GRAPH_FILE = 'road_network_graph.graphml'
CLEAN_STATES_FILE = 'df_clean_binned_states.csv' 
STEP_BY_STEP_REPORT = 'step_by_step_accuracy_report.csv'

TIME_STEP_MINUTES = 1.0  # We must use 1-minute steps for your beta/mu
SIM_STEPS_PER_INTERVAL = 15 # We run 15 1-minute steps to predict 15 mins ahead

# --- 2. Calculate 1-Minute Probabilities (Corrected) ---
dt = TIME_STEP_MINUTES
# P(event) = 1 - e^(-rate * dt)
p_recover = 1 - np.exp(-YOUR_MU_FIT * dt)
p_infect_per_neighbor = 1 - np.exp(-YOUR_BETA_FIT * dt)

print(f"--- Starting Step-by-Step Model Validation ---")
print(f"Using 1-minute probabilities based on fitted rates:")
print(f"  P(Infect per neighbor): {p_infect_per_neighbor:.4f}")
print(f"  P(Recover): {p_recover:.4f}")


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

# This is the same simulation function from before
def run_simulation_step(current_state, graph, p_infect, p_recover):
    next_state = current_state.copy()
    all_links = list(graph.nodes())
    
    # Phase 1: Recovery (I -> S)
    for link_id in all_links:
        if current_state.get(link_id, 'S') == 'I': # Use .get for safety
            if random.random() < p_recover:
                next_state[link_id] = 'S'
                
    # Phase 2: Infection (S -> I)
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

# --- 4. Main Validation Loop ---
try:
    G = load_graph(GRAPH_FILE)
    if G:
        print(f"Loading ground-truth data from '{CLEAN_STATES_FILE}'...")
        df_truth = pd.read_csv(CLEAN_STATES_FILE, parse_dates=['TimeBin'])
        df_truth = df_truth.sort_values(by='TimeBin')
        
        # Get all unique 15-minute time bins
        time_bins = sorted(df_truth['TimeBin'].unique())
        
        # Get all road IDs
        all_road_ids = sorted(df_truth['Routeid'].unique())
        num_roads = len(all_road_ids)
        
        validation_results = []
        
        print(f"\n--- Running {len(time_bins) - 1} one-step-ahead predictions ---")
        
        # Loop from the first time bin to the second-to-last
        for i in range(len(time_bins) - 1):
            t_start = time_bins[i]
            t_end = time_bins[i+1]
            
            # --- a. Get ACTUAL state at t_start ---
            df_start = df_truth[df_truth['TimeBin'] == t_start]
            start_state = {road: 'S' for road in all_road_ids}
            start_state.update(dict(zip(df_start['Routeid'], df_start['State'])))
            
            # --- b. Predict state for t_end ---
            predicted_state = start_state.copy()
            for _ in range(SIM_STEPS_PER_INTERVAL):
                predicted_state = run_simulation_step(
                    predicted_state, G, p_infect_per_neighbor, p_recover
                )
            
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
            false_infected = cm[0, 1] # Predicted I, was S
            false_susceptible = cm[1, 0] # Predicted S, was I
            
            validation_results.append({
                'StartTime': t_start,
                'PredictionTime': t_end,
                'Accuracy': acc,
                'True_S': true_susceptible,
                'True_I': true_infected,
                'False_I (S->I Error)': false_infected,
                'False_S (I->S Error)': false_susceptible
            })
            
            # --- THIS IS THE MODIFIED LINE ---
            print(f"  Predicted {t_end.time()}: "
                  f"Acc={acc*100:.2f}%  |  "
                  f"True 'I': {true_infected:3d}  |  "
                  f"False 'I' (Error): {false_infected:3d}  |  "
                  f"False 'S' (Error): {false_susceptible:3d}")

        # --- 5. Report Final Results ---
        print("\n--- Validation Complete ---")
        df_report = pd.DataFrame(validation_results)
        
        # Calculate overall average accuracy
        avg_accuracy = df_report['Accuracy'].mean()
        
        print("\n--- Overall Model Performance (One-Step-Ahead) ---")
        print(f"  Average 15-min Prediction Accuracy: {avg_accuracy*100:.2f}%")
        print("--------------------------------------------------")
        print(f"  Total S->I Errors (False Infected): {df_report['False_I (S->I Error)'].sum()}")
        print(f"  Total I->S Errors (False Susceptible): {df_report['False_S (I->S Error)'].sum()}")
        print("--------------------------------------------------")

        # Save the detailed report
        df_report.to_csv(STEP_BY_STEP_REPORT, index=False)
        print(f"\nDetailed step-by-step report saved to '{STEP_BY_STEP_REPORT}'")

except FileNotFoundError as e:
    print(f"\nFATAL ERROR: Could not find data file: {e.filename}")
    print("Please make sure 'df_clean_binned_states.csv' and 'road_network_graph.graphml' are in the same folder.")
except Exception as e:
    print(f"\nAn error occurred during the validation: {e}")