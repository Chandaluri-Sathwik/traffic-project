import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import sys
from matplotlib.colors import ListedColormap

# --- 1. CONFIGURATION ---
ACTUAL_DATA_FILE = 'df_clean_binned_states.csv' # Ground truth S/I data
PREDICTED_DATA_FILE = 'ultimate_predictions.csv' # Our model's predictions
OUTPUT_IMAGE = 'heatmap_actual_vs_predicted.png'

# --- 2. Function to load and pivot data ---
def load_and_pivot(filename):
    try:
        df = pd.read_csv(filename, parse_dates=['TimeBin'])
    except FileNotFoundError:
        print(f"FATAL ERROR: Cannot find file '{filename}'.")
        print("Please run the '4_validate_and_save_predictions.py' script first.")
        sys.exit()
        
    # Map states to numbers for coloring
    state_map = {'S': 0, 'I': 1}
    df['State_Num'] = df['State'].map(state_map).fillna(0)  # treat unknown as S (0)
    
    # Create pivot table
    try:
        pivot_df = df.pivot_table(index='Routeid', columns='TimeBin', values='State_Num')
        # --- fill missing times / roads with 0 (Susceptible / green) ---
        pivot_df = pivot_df.fillna(0)
        return pivot_df
    except Exception as e:
        print(f"Error pivoting data: {e}")
        sys.exit()

# --- 3. Load and Process Data ---
print("Loading and processing data for heatmaps...")
actual_pivot = load_and_pivot(ACTUAL_DATA_FILE)
pred_pivot = load_and_pivot(PREDICTED_DATA_FILE)

# Align data: Ensure both heatmaps have the same columns (times) and rows (roads)
common_cols = actual_pivot.columns.intersection(pred_pivot.columns)
common_rows = actual_pivot.index.intersection(pred_pivot.index)

actual_pivot = actual_pivot.loc[common_rows, common_cols].fillna(0)
pred_pivot = pred_pivot.loc[common_rows, common_cols].fillna(0)

print(f"Data aligned: {len(common_rows)} roads, {len(common_cols)} time steps.")

# --- 4. Generate the Plot ---
print("Generating comparison heatmaps...")
fig, axes = plt.subplots(1, 2, figsize=(24, 14), sharey=True)
fig.suptitle('Spatio-Temporal Congestion: Actual vs. Predicted (Ultimate Model 4.0)', fontsize=22, y=1.03)

# Use a ListedColormap so 0 -> green and 1 -> red exactly
cmap = ListedColormap(['#2ca02c', '#d62728'])

# Plot 1: Actual Ground Truth
sns.heatmap(actual_pivot, ax=axes[0], cmap=cmap, cbar=False, vmin=0, vmax=1)
axes[0].set_title('Actual Ground Truth', fontsize=18)
axes[0].set_ylabel('Road ID', fontsize=14)
axes[0].set_xlabel('')

# Plot 2: Model Prediction
sns.heatmap(pred_pivot, ax=axes[1], cmap=cmap, cbar=False, vmin=0, vmax=1)
axes[1].set_title('Model Prediction (93.82% Accurate)', fontsize=18)
axes[1].set_ylabel('')
axes[1].set_xlabel('')

# Format the X-axis (Time) to be readable
tick_labels = [ts.strftime('%H:%M') for ts in common_cols]
# show a label roughly every 2 hours (8 * 15-min intervals)
step = 8
axes[0].set_xticks(np.arange(len(tick_labels))[::step])
axes[0].set_xticklabels(tick_labels[::step], rotation=90, fontsize=10)
axes[1].set_xticks(np.arange(len(tick_labels))[::step])
axes[1].set_xticklabels(tick_labels[::step], rotation=90, fontsize=10)

fig.supxlabel('Time of Day (15-min intervals)', fontsize=14, y=0.02)

plt.tight_layout(rect=[0, 0.05, 1, 1.0])
plt.savefig(OUTPUT_IMAGE, dpi=300, bbox_inches='tight')
print(f"\n--- Success! ---")
print(f"Heatmap comparison saved to '{OUTPUT_IMAGE}'")
