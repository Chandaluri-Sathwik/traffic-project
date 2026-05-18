import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import numpy as np
import warnings
from sklearn.exceptions import ConvergenceWarning
import altair as alt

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
    # --- Data Cleaning & Preprocessing ---
    # Drop columns 4 and 6 (assuming specific input structure)
    df.drop([4, 6], axis=1, inplace=True)
    df.columns = ['timestamp', 'route_name', 'current_time', 'normal_time', 'route_id']

    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df['current_time'] = pd.to_numeric(df['current_time'], errors='coerce')
    df['normal_time'] = pd.to_numeric(df['normal_time'], errors='coerce')

    df.dropna(subset=['current_time', 'timestamp', 'normal_time'], inplace=True)

    route_thresholds = []
    unique_routes = df['route_id'].unique()
    print(f"Processing {len(unique_routes)} unique routes...")

    # --- Clustering & Threshold Calculation ---
    for route_id in unique_routes:
        route_data = df[df['route_id'] == route_id][['current_time']].copy()

        if len(route_data) < 3 or route_data['current_time'].nunique() < 3:
            route_thresholds.append({'route_id': route_id, 'T1': np.nan, 'T2': np.nan})
            continue

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(route_data.values.reshape(-1, 1))

        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        kmeans.fit(X_scaled)

        if len(np.unique(kmeans.labels_)) < 3:
            route_thresholds.append({'route_id': route_id, 'T1': np.nan, 'T2': np.nan})
            continue

        centers_original_scale = scaler.inverse_transform(kmeans.cluster_centers_)
        sorted_centers = sorted(centers_original_scale.flatten())

        t1 = (sorted_centers[0] + sorted_centers[1]) / 2
        t2 = (sorted_centers[1] + sorted_centers[2]) / 2

        route_thresholds.append({'route_id': route_id, 'T1': t1, 'T2': t2})

    thresholds_df = pd.DataFrame(route_thresholds)
    thresholds_df.sort_values(by='route_id', inplace=True)
    
    output_filename = "current_time_thresholds_by_route2.csv"
    thresholds_df.to_csv(output_filename, index=False)
    print(f"\nThresholds saved to {output_filename}")

    # --- Plotting Section ---
    valid_routes_df = thresholds_df.dropna(subset=['T1', 'T2'])

    if not valid_routes_df.empty:
        # Pick a route to plot (defaulting to the first available if index 75 doesn't exist)
        idx_to_plot = 75 if len(valid_routes_df) > 75 else 0
        route_id_to_plot = valid_routes_df['route_id'].iloc[idx_to_plot]
        
        route_vals = valid_routes_df[valid_routes_df['route_id'] == route_id_to_plot]
        t1_plot = route_vals['T1'].values[0]
        t2_plot = route_vals['T2'].values[0]

        print(f"Plotting for route_id: {route_id_to_plot} (T1={t1_plot:.2f}, T2={t2_plot:.2f})")

        df_plot = df[df['route_id'] == route_id_to_plot].copy()
        df_plot['rounded_time_hour'] = df_plot['timestamp'].dt.hour

        # Re-cluster for visualization colors
        scaler_plot = StandardScaler()
        X_scaled_plot = scaler_plot.fit_transform(df_plot[['current_time']].values)
        kmeans_plot = KMeans(n_clusters=3, random_state=42, n_init=10).fit(X_scaled_plot)
        df_plot['cluster'] = kmeans_plot.labels_

        # 1. Scatter Plot
        scatter = alt.Chart(df_plot).mark_circle().encode(
            x=alt.X('rounded_time_hour:O', title='Hour of Day'),
            y=alt.Y('current_time:Q', title='Current Travel Time'),
            color=alt.Color('cluster:N', title='Cluster'),
            tooltip=['timestamp', 'current_time', 'normal_time', 'cluster']
        ).properties(
            title=f'Travel Time vs. Hour for Route {route_id_to_plot}'
        )

        # 2. Threshold Lines (T1 and T2)
        threshold_lines_df = pd.DataFrame([
            {'threshold': t1_plot, 'label': f'T1: {t1_plot:.2f}'},
            {'threshold': t2_plot, 'label': f'T2: {t2_plot:.2f}'},
        ])
        
        rules = alt.Chart(threshold_lines_df).mark_rule(strokeDash=[5,5], size=2).encode(
            y='threshold:Q',
            color=alt.Color('label:N', title="Thresholds"),
            tooltip=['label']
        )

        final_chart = (scatter + rules).interactive()

        # Save plot (JSON is safer if drivers are missing, PNG requires altair_saver/vl-convert)
        chart_filename = f"route_{route_id_to_plot}_cluster_plot.json"
        final_chart.save(chart_filename)
        print(f"Plot saved to {chart_filename}")
        
        # Optional: Uncomment to try saving as PNG if you have altair_saver installed
        # final_chart.save(chart_filename.replace('.json', '.png'))
        
    else:
        print("No routes with valid thresholds found.")