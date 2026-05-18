import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import numpy as np
import warnings
from sklearn.exceptions import ConvergenceWarning
import matplotlib.pyplot as plt 
import matplotlib.ticker as ticker  # <--- Imported for controlling label density

# Suppress ConvergenceWarning for KMeans
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Load the data
try:
    df = pd.read_csv("4July.csv", header=None)
    print("Loaded 4July.csv")
except (FileNotFoundError, UnicodeDecodeError):
    try:
        df = pd.read_csv("traffic_data_25-27.csv", encoding="latin1")
        print("Loaded traffic_data_25-27.csv")
    except FileNotFoundError:
        print("Error: Could not find 4July.csv or traffic_data_25-27.csv")
        df = None

if df is not None:
    # Keep column 3 (normal_time)
    df.drop([4, 6], axis=1, inplace=True)
    df.columns = ['timestamp', 'route_name', 'current_time', 'normal_time', 'route_id']

    # Convert columns
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df['current_time'] = pd.to_numeric(df['current_time'], errors='coerce')
    df['normal_time'] = pd.to_numeric(df['normal_time'], errors='coerce')

    # Drop rows where ANY of the key columns are invalid (NaN/NaT)
    df.dropna(subset=['current_time', 'timestamp', 'normal_time'], inplace=True)

    # --- Round timestamps to nearest 15 minutes ---
    print("Rounding timestamps to the nearest 15-minute interval...")
    df['timestamp'] = df['timestamp'].dt.round('15min')
    
    # Create string column for categorical plotting
    df['time_str'] = df['timestamp'].dt.strftime('%H:%M')
    # ----------------------------------------------

    route_thresholds = []
    unique_routes = df['route_id'].unique()

    print(f"Processing {len(unique_routes)} unique routes...")

    for route_id in unique_routes:
        # Filter data for the current route
        route_data = df[df['route_id'] == route_id][['current_time']].copy()

        # Check if there's enough data and variability
        if len(route_data) < 3 or route_data['current_time'].nunique() < 3:
            route_thresholds.append({'route_id': route_id, 'T1': np.nan, 'T2': np.nan})
            continue

        # Scale the feature
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(route_data.values.reshape(-1, 1))

        # Apply K-Means with 3 clusters
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        kmeans.fit(X_scaled)

        # Ensure 3 distinct cluster centers were found
        if len(np.unique(kmeans.labels_)) < 3:
            route_thresholds.append({'route_id': route_id, 'T1': np.nan, 'T2': np.nan})
            continue

        # Get cluster centers in original scale
        centers_original_scale = scaler.inverse_transform(kmeans.cluster_centers_)

        # Sort centers (c1 < c2 < c3)
        sorted_centers = sorted(centers_original_scale.flatten())

        # Calculate thresholds as midpoints
        t1 = (sorted_centers[0] + sorted_centers[1]) / 2
        t2 = (sorted_centers[1] + sorted_centers[2]) / 2

        route_thresholds.append({'route_id': route_id, 'T1': t1, 'T2': t2})

    # Create DataFrame from results
    thresholds_df = pd.DataFrame(route_thresholds)
    thresholds_df.sort_values(by='route_id', inplace=True)

    # --- Display and Save Results ---
    print("\nCalculated Thresholds (T1 and T2) for current_time by route_id:")
    print(thresholds_df.head())

    output_filename = "current_time_thresholds_by_route2.csv"
    thresholds_df.to_csv(output_filename, index=False)
    print(f"\nThresholds saved to {output_filename}")

    # --- PLOTTING SECTION (MATPLOTLIB) ---
    print("\nGenerating plot for one route...")

    valid_routes_df = thresholds_df.dropna(subset=['T1', 'T2'])

    if not valid_routes_df.empty:
        # Pick a route to plot
        index_to_plot = 33 if len(valid_routes_df) > 33 else 0
        route_id_to_plot = valid_routes_df['route_id'].iloc[index_to_plot]
        
        # Get the thresholds for this route
        route_threshold_values = valid_routes_df[valid_routes_df['route_id'] == route_id_to_plot]
        t1_plot = route_threshold_values['T1'].values[0]
        t2_plot = route_threshold_values['T2'].values[0]

        print(f"Plotting for route_id: {route_id_to_plot} (T1={t1_plot:.2f}, T2={t2_plot:.2f})")

        # Filter original dataframe for this route
        df_plot = df[df['route_id'] == route_id_to_plot].copy()

        # Sort by timestamp so the x-axis is chronological
        df_plot.sort_values('timestamp', inplace=True)

        # --- Split data into clusters based on T1 and T2 ---
        # Cluster 1: Time < T1 (Low Traffic)
        cluster_low = df_plot[df_plot['current_time'] < t1_plot]
        
        # Cluster 2: T1 <= Time < T2 (Medium Traffic)
        cluster_med = df_plot[(df_plot['current_time'] >= t1_plot) & (df_plot['current_time'] < t2_plot)]
        
        # Cluster 3: Time >= T2 (High Traffic)
        cluster_high = df_plot[df_plot['current_time'] >= t2_plot]
        # ---------------------------------------------------

        # --- MATPLOTLIB PLOT ---
        plt.figure(figsize=(16, 8))

        # Plot each cluster separately to assign specific colors
        plt.scatter(cluster_low['time_str'], cluster_low['current_time'], 
                    alpha=0.7, s=60, color='green', label='Low Traffic')
        
        plt.scatter(cluster_med['time_str'], cluster_med['current_time'], 
                    alpha=0.7, s=60, color='orange', label='Medium Traffic')
        
        plt.scatter(cluster_high['time_str'], cluster_high['current_time'], 
                    alpha=0.7, s=60, color='red', label='High Traffic')

        # --- ADD THRESHOLD LINES HERE ---
        plt.axhline(y=t1_plot, color='blue', linestyle='--', linewidth=2, label=f'Threshold T1: {t1_plot:.1f}')
        plt.axhline(y=t2_plot, color='purple', linestyle='--', linewidth=2, label=f'Threshold T2: {t2_plot:.1f}')
        # --------------------------------

        # Formatting
        plt.title(f'Travel Time vs. Time (15m Intervals) for Route {route_id_to_plot}', fontsize=16)
        plt.xlabel('Time of Day (HH:MM)', fontsize=12)
        plt.ylabel('Current Travel Time (seconds)', fontsize=12)
        
        # --- REDUCE X-AXIS LABELS LOGIC ---
        # Get the current axes
        ax = plt.gca()
        
        # Determine total number of unique time slots
        n_unique_times = len(df_plot['time_str'].unique())
        
        # Calculate a step size to ensure we show roughly 12-15 labels max
        # e.g., if 100 intervals, step=6. If 20 intervals, step=1.
        step_size = max(1, n_unique_times // 12)
        
        # Use MultipleLocator to show only every 'step_size' tick
        ax.xaxis.set_major_locator(ticker.MultipleLocator(step_size))
        
        # Rotate labels
        plt.xticks(rotation=45)
        # ----------------------------------
        
        plt.legend(loc='upper left', fontsize=12)
        plt.tight_layout()

        # Save the chart
        chart_filename = f"route_{route_id_to_plot}_colored_clusters.png" 
        plt.savefig(chart_filename)
        print(f"Plot saved to {chart_filename}")
        # plt.show() 
        # -----------------------

    else:
        print("No routes with valid thresholds found. Skipping plot generation.")