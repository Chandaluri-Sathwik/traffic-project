import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import sys

# --- 1. CONFIGURATION ---
SIMULATION_FILE = 'full_simulation_output_TEST_DAY.csv' # From script 5
ACTUAL_DATA_FILE = 'df_clean_binned_states.csv'
CLUSTERS_FILE = 'road_clusters.csv'

# --- !!! SET YOUR 7TH DAY'S DATE HERE !!! ---
# (Must be the SAME date as in the fitting/simulation scripts)
TEST_DATE_STR = '2025-11-07' # <--- CHANGE THIS TO YOUR 7TH DAY
# --------------------------------------------------

OUTPUT_SIM_HEATMAP = 'heatmap_simulation_DAY7.png'
OUTPUT_ACTUAL_HEATMAP = 'heatmap_actual_DAY7.png'

TIME_COLUMN_NAME = 'TimeBin'

# --- 2. HELPER FUNCTION ---
def prepare_heatmap_data(df, title):
    """Pivots and processes the data for plotting."""
    print(f"Pivoting data for {title}...")
    
    # Convert state 'S'/'I' to 0/1 for heatmap
    df['State_Num'] = df['State'].apply(lambda x: 1 if x == 'I' else 0)
    
    # Create the pivot table
    try:
        heatmap_data = df.pivot_table(
            index='Routeid', 
            columns='Time', 
            values='State_Num',
            fill_value=0 # Assume 'S' (0) if data is missing
        )
    except Exception as e:
        print(f"Error pivoting data: {e}")
        return None
        
    # Ensure columns are sorted by time
    heatmap_data = heatmap_data.reindex(sorted(heatmap_data.columns), axis=1)
    
    return heatmap_data

def create_heatmap(data, title, output_filename):
    """Generates and saves the heatmap."""
    if data is None or data.empty:
        print(f"No data to plot for {title}. Skipping heatmap.")
        return
        
    print(f"Generating heatmap for {title}...")
    
    num_roads = len(data.index)
    
    # Dynamically adjust figure size
    # Base height + height per road
    base_height = 8
    height_per_road = 0.15 
    dynamic_height = min(base_height + (num_roads * height_per_road), 40) # Max 40 inches
    
    plt.figure(figsize=(20, dynamic_height))
    
    # Use a clear color map: 0='white' (Susceptible), 1='red' (Infected)
    cmap = sns.color_palette("coolwarm", 2) 
    
    ax = sns.heatmap(
        data, 
        cmap=cmap, 
        cbar=False,  # No colorbar needed for 0/1
        yticklabels=True,
        xticklabels=True
    )
    
    # --- Format X-axis (Time) ---
    # Set major ticks to be every hour
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    
    # Set minor ticks to be every 15 minutes
    ax.xaxis.set_minor_locator(mdates.MinuteLocator(interval=15))
    
    # Improve tick visibility
    plt.xticks(rotation=45, ha='right')
    
    # --- Format Y-axis (Roads) ---
    # Show all road labels if < 100, otherwise skip
    if num_roads > 100:
        ax.set_yticklabels([]) # Hide labels if too many
        ax.set_ylabel(f"{num_roads} Roads (Labels Hidden)")
    else:
        ax.tick_params(axis='y', labelsize=8) # Smaller font for road IDs
        ax.set_ylabel("Road ID (Routeid)")

    
    ax.set_title(title, fontsize=16, pad=20)
    ax.set_xlabel("Time of Day")
    
    plt.tight_layout()
    plt.savefig(output_filename, dpi=150)
    print(f"Saved: {output_filename}")
    plt.close()

# --- 3. MAIN EXECUTION ---
try:
    # --- Load Simulation Data (Day 7) ---
    print(f"Loading simulation file: {SIMULATION_FILE}")
    df_sim = pd.read_csv(SIMULATION_FILE, parse_dates=['Time'])
    
    # --- Load Actual Data (All) and Filter for Day 7 ---
    print(f"Loading actual data file: {ACTUAL_DATA_FILE}")
    df_actual_all = pd.read_csv(ACTUAL_DATA_FILE, parse_dates=[TIME_COLUMN_NAME])
    
    test_date = pd.to_datetime(TEST_DATE_STR).date()
    df_actual = df_actual_all[df_actual_all[TIME_COLUMN_NAME].dt.date == test_date].copy()
    
    if df_actual.empty:
        print(f"FATAL: No 'actual' data found for test date {test_date}")
        sys.exit()
        
    # Rename time column for consistency
    df_actual.rename(columns={TIME_COLUMN_NAME: 'Time'}, inplace=True)
    
    # --- Load Cluster/Road Info ---
    print(f"Loading road info: {CLUSTERS_FILE}")
    df_clusters = pd.read_csv(CLUSTERS_FILE)
    
    # Get the list of all roads in our study
    all_study_roads = sorted(df_clusters['Routeid'].unique())
    
    # Filter both dataframes to only include these roads
    df_sim = df_sim[df_sim['Routeid'].isin(all_study_roads)]
    df_actual = df_actual[df_actual['Routeid'].isin(all_study_roads)]
    
    # Sort roads by cluster for a more organized heatmap
    road_order = df_clusters.sort_values(by='Cluster')['Routeid'].unique()

    # --- Prepare Data ---
    data_sim = prepare_heatmap_data(df_sim, "Simulation (Day 7)")
    data_actual = prepare_heatmap_data(df_actual, "Actual (Day 7)")
    
    # --- Reorder rows (roads) to match cluster sort ---
    if data_sim is not None:
        data_sim = data_sim.reindex(road_order).dropna(how='all')
    if data_actual is not None:
        data_actual = data_actual.reindex(road_order).dropna(how='all')

    # --- Generate Heatmaps ---
    create_heatmap(
        data_sim,
        f"Simulated Congestion (Test Day: {test_date})",
        OUTPUT_SIM_HEATMAP
    )
    
    create_heatmap(
        data_actual,
        f"Actual Congestion (Test Day: {test_date})",
        OUTPUT_ACTUAL_HEATMAP
    )
    
    print("\n--- Heatmap generation complete! ---")
    print(f"Compare '{OUTPUT_SIM_HEATMAP}' and '{OUTPUT_ACTUAL_HEATMAP}'")

except FileNotFoundError as e:
    print(f"FATAL ERROR: Could not find data file: {e.filename}")
    sys.exit()
except Exception as e:
    print(f"An error occurred: {e}")
    sys.exit()