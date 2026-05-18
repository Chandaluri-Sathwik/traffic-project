import pandas as pd
import numpy as np
from scipy.integrate import odeint
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import networkx as nx
import random
import sys
from sklearn.metrics import mean_squared_error

# ==============================================================================
# === STEP 1: LOAD INITIAL DATA (from Cell 90) =================================
# ==============================================================================
print("--- Starting Step 1: Load Initial Data ---")
try:
    df = pd.read_csv('4July.csv', header=None)
    df.columns = ['TimeStamp', 'Route_name', 'TravelTime', 'UsualTime', 'CongestionLevel', 'Routeid', 'SentForConfirmation']
    print("Initial data '4July.csv' loaded successfully.")
except FileNotFoundError:
    print("FATAL ERROR: '4July.csv' not found. Script cannot continue.")
    sys.exit()
except Exception as e:
    print(f"An error occurred in Step 1: {e}")
    sys.exit()

# ==============================================================================
# === STEP 2a: EXTRACT T_min (from Cell 92) ====================================
# ==============================================================================
print("\n--- Starting Step 2a: Extract 'UsualTime' (T_min) ---")
try:
    df_sorted = df.sort_values(by=['Routeid', 'UsualTime'], ascending=True)
    df_min_usual_time = df_sorted.drop_duplicates(subset=['Routeid'], keep='first')
    usual_time_map_series = df_min_usual_time.set_index('Routeid')['UsualTime']
    usual_time_map_series.to_csv('route_id_usual_times.csv', header=True)
    print("'route_id_usual_times.csv' (T_min_map) saved successfully.")
except Exception as e:
    print(f"An error occurred in Step 2a: {e}")
    sys.exit()

# ==============================================================================
# === STEP 2b: CALCULATE THRESHOLDS (from Cells 93-98) =========================
# ==============================================================================
print("\n--- Starting Step 2b: Calculate Final Threshold Map ---")
try:
    thresholds = pd.read_csv('finalThresholdsUsingOnlyTravelTimeInSeconds.csv')
    thresholds.columns = ['Routeid', 'T1', 'T2']
    
    # Load the T_min map we just created
    usual_time_map_df = pd.read_csv('route_id_usual_times.csv')
    # Rename columns for clarity before merge/calc
    usual_time_map_df.columns = ['Routeid', 'UsualTime']
    
    # Merge T2 threshold
    usual_time_map_df['T2'] = thresholds['T2']
    
    # Calculate the final threshold column
    usual_time_map_df['Threshold'] = usual_time_map_df['T2'] / (60 * usual_time_map_df['UsualTime'])
    
    # Clean up and save
    usual_time_map_df.drop(['T2'], axis=1, inplace=True)
    usual_time_map_df.to_csv('finalUsualTimeMapWithT2.csv', header=True, index=False)
    print("'finalUsualTimeMapWithT2.csv' saved successfully.")
except FileNotFoundError:
    print("FATAL ERROR: 'finalThresholdsUsingOnlyTravelTimeInSeconds.csv' not found. Script cannot continue.")
    sys.exit()
except Exception as e:
    print(f"An error occurred in Step 2b: {e}")
    sys.exit()


# ==============================================================================
# === STEP 2c: SAVE PROPER DATA (from Cell 100) ================================
# ==============================================================================
print("\n--- Starting Step 2c: Saving Processed Raw Data ---")
try:
    df.to_csv("4thJulyDataproper.csv", header=True, index=False)
    print("'4thJulyDataproper.csv' saved successfully.")
except Exception as e:
    print(f"An error occurred in Step 2c: {e}")
    sys.exit()


# ==============================================================================
# === STEP 3: GENERATE c(t) CURVE & BINNED STATES (MODIFIED) ===================
# ==============================================================================
print(f"\n--- Starting Step 3: Generating 'c(t)' Curve AND Binned States File ---")
try:
    # --- Configuration ---
    RAW_DATA_FILE = '4thJulyDataproper.csv'
    DEFINITION_FILE = 'finalUsualTimeMapWithT2.csv'
    OUTPUT_FILE = 'empirical_c_t_curve.csv'
    # --- NEW FILE FOR YOUR REQUEST ---
    CLEAN_STATES_FILE = 'df_clean_binned_states.csv' 
    
    TIME_COLUMN_NAME = 'TimeStamp'
    ROUTE_ID_COLUMN_RAW = 'Routeid'
    ROUTE_ID_COLUMN_MAP = 'Routeid'
    USUAL_TIME_COLUMN = 'UsualTime'
    THRESHOLD_COLUMN = 'Threshold'
    TOTAL_ROADS = 124.0

    # --- 1. Load both files ---
    print("Loading data files...")
    df_raw = pd.read_csv(RAW_DATA_FILE)
    df_definitions = pd.read_csv(DEFINITION_FILE)
    print("Files loaded successfully.")

    # --- 2. Create the "Lookup Maps" ---
    print("Creating lookup maps...")
    df_definitions_indexed = df_definitions.set_index(ROUTE_ID_COLUMN_MAP)
    usual_time_map = df_definitions_indexed[USUAL_TIME_COLUMN]
    threshold_map = df_definitions_indexed[THRESHOLD_COLUMN]

    # --- 3. Apply the maps to the raw data ---
    print(f"Mapping definitions to {len(df_raw)} raw data records...")
    df_raw[USUAL_TIME_COLUMN] = df_raw[ROUTE_ID_COLUMN_RAW].map(usual_time_map)
    df_raw[THRESHOLD_COLUMN] = df_raw[ROUTE_ID_COLUMN_RAW].map(threshold_map)
    df_raw.dropna(subset=[USUAL_TIME_COLUMN, THRESHOLD_COLUMN], inplace=True)
    
    # --- 4. Apply the 'Infected' (I) vs 'Susceptible' (S) Rule ---
    print("Applying S/I state rules...")
    # --- MODIFIED: Use 'I' and 'S' strings ---
    df_raw['State'] = np.where(
        df_raw['TravelTime'] >= (df_raw[USUAL_TIME_COLUMN] * df_raw[THRESHOLD_COLUMN]), 
        'I',  # 'I' for Infected
        'S'   # 'S' for Susceptible
    )
    
    # --- 5. Convert TimeStamp to Datetime Objects ---
    print(f"Converting '{TIME_COLUMN_NAME}' to datetime objects...")
    df_raw[TIME_COLUMN_NAME] = pd.to_datetime(df_raw[TIME_COLUMN_NAME])
    
    # --- 6. Bin Timestamps to 15-minute intervals ---
    print("Binning timestamps to 15-minute intervals...")
    df_raw['TimeBin'] = df_raw[TIME_COLUMN_NAME].dt.floor('15T') # Using 15T for '15min'
    
    # --- 7. De-duplicate based on Bin and Road ---
    print("De-duplicating data: Keeping 1 entry per road per 15-min bin...")
    df_raw = df_raw.sort_values(by=TIME_COLUMN_NAME, ascending=True)
    df_clean = df_raw.drop_duplicates(
        subset=['TimeBin', ROUTE_ID_COLUMN_RAW], 
        keep='first'
    )
    
    # --- 8. (NEW) Save the clean, binned states for step-by-step validation ---
    print(f"Saving binned state data to '{CLEAN_STATES_FILE}'...")
    df_clean_to_save = df_clean[['TimeBin', ROUTE_ID_COLUMN_RAW, 'State']]
    df_clean_to_save.to_csv(CLEAN_STATES_FILE, index=False)
    print(f"Successfully saved '{CLEAN_STATES_FILE}'.")
    
    # --- 9. (MODIFIED) Calculate the c(t) Curve for subsequent steps ---
    print(f"Grouping by 'TimeBin' to build the aggregate curve...")
    # Must convert 'I'/'S' back to 1/0 for aggregation
    df_clean['State_Numeric'] = df_clean['State'].apply(lambda x: 1 if x == 'I' else 0)
    time_group = df_clean.groupby('TimeBin')
    c_t_curve = time_group['State_Numeric'].sum() / TOTAL_ROADS
    c_t_curve.name = 'c(t)'
    
    # --- 10. Save the final curve ---
    c_t_curve.to_csv(OUTPUT_FILE, header=True)
    print(f"\n--- Success! Step 3 complete ---")
    print(f"The 'ground truth' aggregate curve is saved to '{OUTPUT_FILE}'")
    print(f"The binned state data is saved to '{CLEAN_STATES_FILE}'")

except Exception as e:
    print(f"An error occurred in Step 3: {e}")
    sys.exit()

# ==============================================================================
# === STEP 4: FIT SIS MODEL (from Cell 102) ====================================
# ==============================================================================
print(f"\n--- Starting Step 4: Fitting SIS Model ---")

# --- Define the SIS Model Equation ---
def sis_model(c, t, params):
    beta, mu = params
    dcdt = beta * c * (1 - c) - mu * c
    return dcdt

# --- Define the Objective Function (to minimize) ---
def objective(params, t_data, c_data, c0):
    try:
        c_pred = odeint(sis_model, c0, t_data, args=(params,))
        c_pred_flat = c_pred.flatten()
        rss = np.sum((c_pred_flat - c_data)**2)
        return rss
    except Exception as e:
        return np.inf

# --- Initialize fitted parameter variables ---
beta_fit = 0.0
mu_fit = 0.0

try:
    print(f"Loading '{OUTPUT_FILE}'...")
    df_curve = pd.read_csv(OUTPUT_FILE)
    df_curve['TimeBin'] = pd.to_datetime(df_curve['TimeBin']) # Corrected column name
    df_curve = df_curve.sort_values(by='TimeBin')
    
    # Filter data to only include the main congestion period
    onset_index_list = df_curve[df_curve['c(t)'] > 0].index
    if len(onset_index_list) == 0:
        print("Error: No congestion (c(t) > 0) found in the data.")
    else:
        onset_index = onset_index_list[0]
        df_fit = df_curve.loc[onset_index:].copy()

        t_start = df_fit['TimeBin'].min()
        df_fit['TimeMinutes'] = (df_fit['TimeBin'] - t_start).dt.total_seconds() / 60.0

        t_data = df_fit['TimeMinutes'].values
        c_data = df_fit['c(t)'].values
        c0 = c_data[0] # The initial condition
    
        print(f"Data prepared. Fitting {len(t_data)} data points starting from c(0) = {c0:.4f}")

        # --- Run the Optimization ---
        print("Finding optimal Beta and Mu... (This may take a moment)")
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
            # --- Get and Print Results ---
            beta_fit, mu_fit = result.x  # <-- CAPTURE THE FIT PARAMETERS
            params_fit = (beta_fit, mu_fit)
            
            print(f"\n--- !! CALIBRATION COMPLETE !! ---")
            print(f"   Optimal Beta (Propagation Rate): {beta_fit:.6f}")
            print(f"   Optimal Mu (Recovery Rate):      {mu_fit:.6f}")
            print(f"------------------------------------")
            
            # --- Generate and Save Plot ---
            print("Generating fit validation plot...")
            c_fit = odeint(sis_model, c0, t_data, args=(params_fit,))

            plt.figure(figsize=(12, 6))
            plt.plot(t_data, c_data, 'o', label='Observed Data (c(t))', markersize=4)
            plt.plot(t_data, c_fit.flatten(), '-', label='Fitted SIS Model', color='red', linewidth=2)
            plt.legend()
            plt.xlabel('Time (minutes from congestion onset)')
            plt.ylabel('Fraction of Congested Links c(t)')
            plt.title('SIS Model Fit to Empirical Network Data (Step 4)')
            plt.grid(True, linestyle='--', alpha=0.6)
            
            plt.savefig('sis_model_fit.png')
            print(f"Success! Validation plot saved to 'sis_model_fit.png'")
            
        else:
            print(f"Error: Optimization failed. {result.message}")

except Exception as e:
    print(f"An error occurred during Step 4: {e}")
    sys.exit()

# ==============================================================================
# === STEP 5: PROBABILISTIC SIMULATION (from Cell 103, with FIXES) =============
# ==============================================================================
print(f"\n--- Starting Step 5: Probabilistic SIS Simulation (Corrected) ---")

# --- Simulation Parameters ---
GRAPH_FILE = 'road_network_graph.graphml'
TIME_STEP_MINUTES = 1.0  # <-- FIX 1: Run simulation per-minute
dt = TIME_STEP_MINUTES
TOTAL_ROADS = 124.0
SIM_START_TIME = '2025-07-04 08:00:00'
SIM_END_TIME = '2025-07-04 20:00:00'
INITIAL_INFECTED_LINKS = [1, 2, 3] # Example, change if needed
SIM_OUTPUT_FILE = 'simulation_output.csv'
SIM_RASTER_PLOT = 'simulation_raster_plot.png'
COMPARISON_PLOT = 'simulation_vs_observed_comparison.png'

# --- 2. Calculate Probabilities (FIXED) ---
# Use the fitted parameters from Step 4
# P(event) = 1 - e^(-rate * dt)
p_recover = 1 - np.exp(-mu_fit * dt)
p_infect_per_neighbor = 1 - np.exp(-beta_fit * dt)

print(f"Using fitted parameters from Step 4:")
print(f"Beta: {beta_fit:.4f} -> P(Infect per 1-min step): {p_infect_per_neighbor:.4f} (or {p_infect_per_neighbor*100:.1f}%)")
print(f"Mu:   {mu_fit:.4f} -> P(Recover per 1-min step): {p_recover:.4f} (or {p_recover*100:.1f}%)")

# --- 3. Helper Functions (FIXED) ---
def load_graph(filename):
    print(f"Loading graph from '{filename}'...")
    try:
        G = nx.read_graphml(filename, node_type=int)
        print(f"Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
        return G
    except FileNotFoundError:
        print(f"Error: Graph file '{filename}' not found. Script cannot continue.")
        return None

def initialize_state(all_links, seed_links):
    state = {link: 'S' for link in all_links}
    for link_id in seed_links:
        if link_id in state:
            state[link_id] = 'I'
            print(f"Seeding infection at link: {link_id}")
    return state

# --- run_simulation_step (FIXED) ---
def run_simulation_step(current_state, graph, p_infect, p_recover): # <-- Use new var names
    next_state = current_state.copy()
    all_links = list(graph.nodes())
    
    # Phase 1: Recovery (I -> S)
    for link_id in all_links:
        if current_state.get(link_id) == 'I': # Use .get for safety
            if random.random() < p_recover: # <-- Use correct p_recover
                next_state[link_id] = 'S'
                
    # Phase 2: Infection (S -> I)
    for link_id in all_links:
        if current_state.get(link_id) == 'S': # Use .get for safety
            downstream_neighbors = list(graph.successors(link_id))
            if not downstream_neighbors:
                continue
            
            infected_neighbor_count = 0
            for neighbor in downstream_neighbors:
                if current_state.get(neighbor) == 'I': # Use .get for safety
                    infected_neighbor_count += 1
            
            if infected_neighbor_count > 0:
                m = infected_neighbor_count
                # This formula is correct for combining probabilities
                prob_of_infection = 1 - (1 - p_infect)**m # <-- Use correct p_infect
                
                if random.random() < prob_of_infection:
                    next_state[link_id] = 'I'
                    
    return next_state

# --- 4. Main Simulation Loop (FIXED) ---
try:
    G = load_graph(GRAPH_FILE)
    if G:
        # Ensure all nodes in graph are in the state dictionary
        all_graph_nodes = list(G.nodes())
        initial_state_dict = initialize_state(all_graph_nodes, INITIAL_INFECTED_LINKS)
        
        # FIX: Change frequency to 1 minute ('1min')
        time_steps = pd.date_range(start=SIM_START_TIME, end=SIM_END_TIME, freq=f"{int(TIME_STEP_MINUTES)}min")
        
        print(f"\n--- Running simulation for {len(time_steps)} time steps (1-min intervals) ---")
        
        results = []
        simulation_curve = [] # To store the c(t) for comparison
        
        current_state = initial_state_dict.copy()
        for timestamp in time_steps:
            # FIX: Pass the correct probabilities
            next_state = run_simulation_step(current_state, G, p_infect_per_neighbor, p_recover)
            
            infected_count = sum(1 for state in next_state.values() if state == 'I')
            infected_fraction = infected_count / TOTAL_ROADS
            
            # Only print the ticker every 15 minutes to avoid spam
            if timestamp.minute % 15 == 0:
                bar = '█' * int(infected_fraction * 50) 
                print(f"  {timestamp} | Infected: {infected_count:3d} / {int(TOTAL_ROADS)} | {infected_fraction*100:4.1f}% | {bar}")
            
            for route_id, state in next_state.items():
                results.append((timestamp, route_id, state))
            
            simulation_curve.append({'TimeStamp': timestamp, 'c(t)_simulated': infected_fraction})
            current_state = next_state

        print("Simulation complete.")
        
        # --- 5. Save Results ---
        print("Saving full simulation results...")
        df_results = pd.DataFrame(results, columns=['TimeStamp', 'Routeid', 'PredictedState'])
        df_results.to_csv(SIM_OUTPUT_FILE, index=False)
        print(f"Full simulation output saved to '{SIM_OUTPUT_FILE}'")

        # --- 6. Generate Raster Plot ---
        print("\nGenerating visual simulation (Raster Plot)...")
        df_infected = df_results[df_results['PredictedState'] == 'I'].copy()
        
        if df_infected.empty:
            print("No infection was simulated. Raster plot will be empty.")
        else:
            df_infected['TimeStep'] = df_infected['TimeStamp'].factorize()[0]
            plt.figure(figsize=(16, 10))
            plt.scatter(
                df_infected['TimeStep'], 
                df_infected['Routeid'], 
                s=5, alpha=0.7, marker='s'
            )
            plt.title('Visual Simulation: Road Congestion Over Time (Raster Plot)', fontsize=16)
            plt.xlabel('Time Step (1-min intervals)', fontsize=12)
            plt.ylabel('Road ID (Segment)', fontsize=12)
            plt.yticks(np.arange(0, TOTAL_ROADS + 1, 10))
            plt.grid(True, linestyle='--', alpha=0.3)
            plt.savefig(SIM_RASTER_PLOT)
            print(f"Success! Visual simulation plot saved to '{SIM_RASTER_PLOT}'")
        
        # --- 7. Generate Comparison Plot (This is your "Training Error" check) ---
        print("\nGenerating comparison plot (Observed vs. Simulated)...")
        
        df_empirical = pd.read_csv('empirical_c_t_curve.csv', parse_dates=['TimeBin'])
        df_empirical = df_empirical.set_index('TimeBin') # Set index for joining
        
        df_simulated = pd.DataFrame(simulation_curve)
        
        # To compare, we must resample the 1-minute simulation data to 15-minute intervals
        df_sim_resampled = df_simulated.set_index('TimeStamp').resample('15T').mean()

        plt.figure(figsize=(12, 6))
        plt.plot(df_empirical.index, df_empirical['c(t)'], 'o', label='Observed Data (from Step 3)', markersize=6)
        plt.plot(df_sim_resampled.index, df_sim_resampled['c(t)_simulated'], 'r-', label='Simulated Curve (from Step 5)', linewidth=2, marker='.')
        plt.legend()
        plt.xlabel('Time')
        plt.ylabel('Fraction of Congested Links c(t)')
        plt.title('Observed Data vs. Simulated Model (Step 5)')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.savefig(COMPARISON_PLOT)
        print(f"Success! Comparison plot saved to '{COMPARISON_PLOT}'")

        # --- 8. Calculate MSE (NEW SECTION) ---
        print("\nCalculating Mean Squared Error (MSE)...")
        
        # Merge the two dataframes on their time index to align them perfectly
        df_comparison = df_empirical.join(df_sim_resampled, how='inner')
        
        # Drop any rows where data might be missing from one side
        df_comparison.dropna(inplace=True)

        if df_comparison.empty:
            print("Error: No overlapping data found to calculate MSE.")
        else:
            # Calculate MSE
            mse = mean_squared_error(df_comparison['c(t)'], df_comparison['c(t)_simulated'])
            
            print(f"\n--- !! SIMULATION FIT REPORT !! ---")
            print(f"   Mean Squared Error (MSE): {mse:.8f}")
            print(f"   (Compares 15-min observed data vs. 15-min simulated average)")
            print(f"   Compared {len(df_comparison)} overlapping data points.")
            print(f"------------------------------------")
        
        print("\n--- ALL STEPS COMPLETE ---")

except Exception as e:
    print(f"\nAn error occurred during the Step 5 simulation: {e}")
    sys.exit()