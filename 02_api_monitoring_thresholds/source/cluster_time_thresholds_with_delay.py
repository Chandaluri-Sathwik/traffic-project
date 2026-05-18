import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import numpy as np
import warnings
from sklearn.exceptions import ConvergenceWarning
import altair as alt
import altair_saver  # Make sure this is imported

# Suppress ConvergenceWarning for KMeans
warnings.filterwarnings("ignore", category=ConvergenceWarning)
print("--- Starting Two-Level Route Profile Clustering ---")

# --- 1. LOAD AND PREPARE DATA ---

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
        # exit() # Exit if no data

if df is not None:
    # Set columns and clean data
    df.drop([4, 6], axis=1, inplace=True)
    df.columns = ['timestamp', 'route_name', 'current_time', 'normal_time', 'route_id']
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df['current_time'] = pd.to_numeric(df['current_time'], errors='coerce')
    df['normal_time'] = pd.to_numeric(df['normal_time'], errors='coerce')

    df.dropna(subset=['current_time', 'timestamp', 'normal_time'], inplace=True)

    # --- 2. ENGINEER 'delay_factor' FEATURE ---
    
    # Use a small epsilon to avoid potential division by zero
    epsilon = 1e-6 
    df['delay_factor'] = df['current_time'] / (df['normal_time'] + epsilon)

    # Clean up delay_factor
    df.dropna(subset=['delay_factor'], inplace=True)
    # Filter out unrealistic values (e.g., 10x slower) which can skew clustering
    df = df[(df['delay_factor'] > 0.1) & (df['delay_factor'] <= 10)] 

    print(f"Total valid data points: {len(df)}")

    # --- 3. LEVEL 1 CLUSTERING (PER-ROUTE) ---
    
    route_metrics = []
    unique_routes = df['route_id'].unique()
    print(f"\n--- Starting Level 1 ---")
    print(f"Processing {len(unique_routes)} unique routes...")

    for route_id in unique_routes:
        route_data = df[df['route_id'] == route_id].copy()
        route_factors = route_data['delay_factor']
        
        if len(route_factors) < 10 or route_factors.nunique() < 3:
            continue

        # --- A: Calculate Variability ---
        factor_mean = route_factors.mean()
        factor_std = route_factors.std()
        
        if factor_mean == 0 or pd.isna(factor_std) or pd.isna(factor_mean):
            continue
            
        variability_score = factor_std / factor_mean

        # --- B: Calculate T1/T2 Factors via Clustering ---
        route_data_for_cluster = route_factors.values.reshape(-1, 1)
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(route_data_for_cluster)
        
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        kmeans.fit(X_scaled)

        if len(np.unique(kmeans.labels_)) < 3:
            continue

        centers_original_scale = scaler.inverse_transform(kmeans.cluster_centers_)
        sorted_centers = sorted(centers_original_scale.flatten())

        t1_factor = (sorted_centers[0] + sorted_centers[1]) / 2
        t2_factor = (sorted_centers[1] + sorted_centers[2]) / 2

        # --- C: Store all metrics ---
        route_metrics.append({
            'route_id': route_id,
            'T1_factor': t1_factor,
            'T2_factor': t2_factor,
            'variability_score': variability_score
        })

    print(f"Successfully processed {len(route_metrics)} routes in Level 1.")

    # --- 4. PREPARE DATA FOR LEVEL 2 ---
    
    df_metrics = pd.DataFrame(route_metrics)

    df_route_info = df.groupby('route_id').agg(
        normal_time=('normal_time', 'mean'),
        route_name=('route_name', 'first')
    ).reset_index()

    df_profile = pd.merge(df_metrics, df_route_info, on='route_id')
    df_profile.dropna(inplace=True)

    print(f"\nPrepared {len(df_profile)} routes for Level 2 profile clustering.")

    # --- 5. LEVEL 2 CLUSTERING (CREATE PROFILES) ---
    print("\n--- Starting Level 2 ---")
    
    features_for_profiling = ['T1_factor', 'T2_factor', 'variability_score', 'normal_time']
    X = df_profile[features_for_profiling]

    # Initialize profile_summary as None in case clustering fails
    profile_summary = None

    if not X.empty:
        scaler_L2 = StandardScaler()
        X_scaled_L2 = scaler_L2.fit_transform(X)

        N_PROFILES = 4 
        kmeans_L2 = KMeans(n_clusters=N_PROFILES, random_state=42, n_init=10)
        df_profile['profile_group'] = kmeans_L2.fit_predict(X_scaled_L2)

        print(f"Successfully clustered routes into {N_PROFILES} profiles.")

        # --- 6. ANALYZE AND SAVE RESULTS ---
        
        profile_summary = df_profile.groupby('profile_group')[features_for_profiling].mean()

        print("\n=======================================================")
        print("          FINAL ROUTE PROFILE SUMMARY (MEANS)")
        print("=======================================================")
        print(profile_summary)

        print("\n--- Profile Counts ---")
        print(df_profile['profile_group'].value_counts().sort_index())

        output_filename = "route_profiles_and_factors.csv"
        df_profile.to_csv(output_filename, index=False)
        print(f"\nFinal route profiles saved to {output_filename}")

        summary_filename = "route_profile_summary.csv"
        profile_summary.to_csv(summary_filename)
        print(f"Profile summary saved to {summary_filename}")
        print("\n--- Process Complete ---")

    else:
        print("Error: No routes to cluster in Level 2.")

    # --- 7. NEW PLOTTING SECTION ---
    print("\n--- Generating New Plot ---")

    # Check if profiling was successful and we have routes to plot
    if profile_summary is not None and not df_profile.empty:
        
        # Pick one route to plot (e.g., the 10th route from the profile list)
        if len(df_profile) > 10:
             route_to_plot_info = df_profile.iloc[4]
        else:
             route_to_plot_info = df_profile.iloc[0] # Fallback to first route
             
        route_id_to_plot = route_to_plot_info['route_id']
        profile_group_of_route = route_to_plot_info['profile_group']

        # Get the 'adjusted thresholds' (the averages) for this route's profile
        profile_thresholds = profile_summary.loc[profile_group_of_route]
        t1_plot_factor = profile_thresholds['T1_factor']
        t2_plot_factor = profile_thresholds['T2_factor']

        print(f"Plotting for route_id: {route_id_to_plot} (Profile Group: {profile_group_of_route})")
        print(f"  ...Adjusted T1 Factor (from profile): {t1_plot_factor:.2f}")
        print(f"  ...Adjusted T2 Factor (from profile): {t2_plot_factor:.2f}")

        # Filter original dataframe for this route's points
        df_plot = df[df['route_id'] == route_id_to_plot].copy()
        
        # Add hour of day
        df_plot['rounded_time_hour'] = df_plot['timestamp'].dt.hour

        # --- Re-run Level 1 clustering to get point-by-point labels ---
        # This is to color the points as Low/Med/High
        route_data_plot = df_plot[['delay_factor']]
        scaler_plot = StandardScaler()
        X_scaled_plot = scaler_plot.fit_transform(route_data_plot.values.reshape(-1, 1))
        
        kmeans_plot = KMeans(n_clusters=3, random_state=42, n_init=10)
        kmeans_plot.fit(X_scaled_plot)
        
        df_plot['cluster'] = kmeans_plot.labels_

        # --- Create the Altair Chart ---
        
        # The main scatter plot (y-axis is now 'delay_factor')
        scatter = alt.Chart(df_plot).mark_circle().encode(
            x=alt.X('rounded_time_hour:O', title='Hour of Day'), # 'O' = Ordinal
            y=alt.Y('delay_factor:Q', 
                    title='Delay Factor (current_time / normal_time)',
                    scale=alt.Scale(domain=[0, 3]) # Set scale from 0 to 10
                   ),
            color=alt.Color('cluster:N', title='Delay Cluster'), # 'N' = Nominal
            tooltip=['timestamp', 'current_time', 'normal_time', 'delay_factor', 'cluster']
        ).properties(
            title=f'Delay Factor vs. Hour for Route {route_id_to_plot} (Profile {profile_group_of_route})'
        )

        # --- Create the threshold lines DataFrame ---
        # These are the 'adjusted' thresholds from the profile group
        threshold_lines_df = pd.DataFrame([
            {'threshold': t1_plot_factor, 'label': f'Profile T1 (Low/Med): {t1_plot_factor:.2f}'},
            {'threshold': t2_plot_factor, 'label': f'Profile T2 (Med/High): {t2_plot_factor:.2f}'},
            {'threshold': 1.0, 'label': 'Normal Time: 1.0'} # 'Adjusted Normal Time' is 1.0
        ])
        
        rules = alt.Chart(threshold_lines_df).mark_rule(strokeDash=[5,5]).encode(
            y='threshold:Q',
            color=alt.Color('label:N', title="Profile Thresholds"),
            tooltip=['label']
        )

        # Combine and save
        final_chart = (scatter + rules).interactive()

        chart_filename = f"route_{route_id_to_plot}_delay_factor_plot.png" 
        final_chart.save(chart_filename)
        print(f"\nPlot saved to {chart_filename}")

    else:
        print("Skipping plot generation: No route profiles were successfully created.")
else:
    print("Error: No data was loaded.")


#     Profile 1: "The Bottleneck" (Intersections)
# normal_time: 0.455 (The shortest routes, ~27 seconds)

# variability_score: 0.758 (The highest variability)

# T1/T2_factor: 2.05 / 4.93 (Insanely high thresholds)

# Inference: This is your intersection/bottleneck profile. These are very short routes (like a single block or light) where the normal time is tiny. However, the traffic is extremely unpredictable (high variability), and "high" congestion means the travel time can be 5 times longer than normal. This is a perfect match for your hypothesis.

# Profile 2: "The Highway" (Long-Haul Arterials)
# normal_time: 4.470 (The longest routes, ~4.5 minutes)

# variability_score: 0.201 (Low variability)

# T1/T2_factor: 1.12 / 1.55 (Modest thresholds)

# Inference: This is your highway or major arterial road profile. These are long, stable routes. Traffic is predictable (low variability), and even "high" congestion (T2) is only 1.55x the normal time. This makes sense; a 5-minute drive becoming 8 minutes is high traffic, but it's not the 5x spike you see at an intersection.

# Profile 3: "The Urban Road" (Stop-and-Go)
# normal_time: 0.519 (Short routes, ~31 seconds)

# variability_score: 0.403 (Medium-High variability)

# T1/T2_factor: 1.44 / 2.59 (High thresholds)

# Inference: This represents a typical congested urban route. These routes are short, but they suffer from significant, stop-and-go traffic (medium-high variability). "High" congestion is 2.6x the normal time. These are different from "The Bottleneck" because their congestion is high, but not as extreme, and they are slightly more predictable.

# Profile 0: "The Stable Route" (Predictable)
# normal_time: 0.845 (Short routes, ~50 seconds)

# variability_score: 0.138 (The lowest variability)

# T1/T2_factor: 0.99 / 1.27 (Very low thresholds)

# Inference: This profile is for highly predictable routes. The variability is the lowest of all groups. The thresholds are also tiny; "medium" traffic (T1) is right at the normal time, and "high" (T2) is only 27% over. These could be off-peak routes, simple residential roads, or routes where traffic just isn't a factor.