import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import sys

# --- 1. CONFIGURATION ---
RAW_DATA_FILE = '4thJulyDataproper.csv'
DEFINITIONS_FILE = 'finalUsualTimeMapWithT2.csv'
CLEAN_STATES_FILE = 'df_clean_binned_states.csv' # From our previous script
OUTPUT_FILE = 'road_clusters.csv'

# Number of clusters to create
NUM_CLUSTERS = 4 

print(f"--- Starting Road Clustering (K={NUM_CLUSTERS}) ---")

try:
    # --- 2. LOAD DATA ---
    print("Loading datasets...")
    df_clean_states = pd.read_csv(CLEAN_STATES_FILE)
    df_definitions = pd.read_csv(DEFINITIONS_FILE)
    df_raw = pd.read_csv(RAW_DATA_FILE)
    
    print("Data loaded successfully.")

    # --- 3. FEATURE ENGINEERING ---
    print("Engineering features for 124 roads...")
    
    # Feature 1: Congestion Frequency
    # Convert 'I'/'S' to 1/0
    df_clean_states['State_Numeric'] = df_clean_states['State'].apply(lambda x: 1 if x == 'I' else 0)
    # Calculate the percentage of time each road is 'Infected'
    congestion_freq = df_clean_states.groupby('Routeid')['State_Numeric'].mean().to_frame(name='CongestionFreq')

    # Feature 2 & 3: Mean and Std Dev of Travel Time
    # We use the raw data for a more complete picture of travel time
    travel_time_stats = df_raw.groupby('Routeid')['TravelTime'].agg(['mean', 'std']).rename(columns={
        'mean': 'Mean_TravelTime',
        'std': 'Std_Dev_TravelTime'
    })
    # Fill NaN for roads with only one data point (can't have std dev)
    travel_time_stats.fillna(0, inplace=True)

    # Feature 4: UsualTime (as a proxy for road length/type)
    df_definitions.set_index('Routeid', inplace=True)
    usual_time = df_definitions[['UsualTime']]
    
    # --- 4. COMBINE FEATURES ---
    print("Combining features into a single table...")
    # Combine all features into one DataFrame
    features_df = usual_time.join(congestion_freq).join(travel_time_stats)
    
    # Ensure we have a complete 124-road table
    if len(features_df) > 124:
        features_df = features_df.loc[~features_df.index.duplicated(keep='first')]
    
    # Check for any remaining NaNs
    features_df.fillna(0, inplace=True)
    
    # Prepare the feature matrix X for clustering
    feature_columns = ['UsualTime', 'CongestionFreq', 'Mean_TravelTime', 'Std_Dev_TravelTime']
    X = features_df[feature_columns]

    # --- 5. SCALE FEATURES ---
    # K-Means is distance-based, so scaling is critical
    print("Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --- 6. RUN K-MEANS CLUSTERING ---
    print(f"Running K-Means to find {NUM_CLUSTERS} clusters...")
    kmeans = KMeans(n_clusters=NUM_CLUSTERS, random_state=42, n_init=10)
    features_df['Cluster'] = kmeans.fit_predict(X_scaled)
    
    # --- 7. SAVE & REPORT ---
    print("Clustering complete. Saving cluster assignments...")
    cluster_assignments = features_df[['Cluster']]
    cluster_assignments.to_csv(OUTPUT_FILE)
    
    print(f"Cluster assignments saved to '{OUTPUT_FILE}'")
    
    print("\n--- Cluster Analysis (Cluster Centroids) ---")
    # This shows you the "average" road in each cluster
    # To understand what the clusters mean, look at these values:
    # - Cluster with high 'UsualTime'/'Mean_TravelTime' = Highways/Long Roads
    # - Cluster with high 'CongestionFreq' = Bottlenecks
    # - Cluster with high 'Std_Dev_TravelTime' = Unpredictable roads
    # - Cluster with low values = Local/Quiet roads
    
    # We apply the scaler backwards to see the "real" values
    centroid_summary = scaler.inverse_transform(kmeans.cluster_centers_)
    df_summary = pd.DataFrame(centroid_summary, columns=feature_columns)
    
    # Add the count of roads in each cluster
    df_summary['RoadCount'] = features_df['Cluster'].value_counts().sort_index()
    
    print(df_summary.to_markdown(floatfmt=".3f"))
    
    print("\n--- Script 1 Complete ---")

except FileNotFoundError as e:
    print(f"\nFATAL ERROR: Could not find data file: {e.filename}")
    print("Please make sure all required files are present and you have run the main script first.")
    sys.exit()
except Exception as e:
    print(f"An error occurred: {e}")
    sys.exit()