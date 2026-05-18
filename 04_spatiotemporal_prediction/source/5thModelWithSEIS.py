import pandas as pd
import numpy as np
import sys

# --- 1. CONFIGURATION ---
RAW_DATA_FILE = '4July.csv'
THRESHOLDS_FILE = 'finalThresholdsUsingOnlyTravelTimeInSeconds.csv'
OUTPUT_FILE = 'df_clean_binned_states_SEIS.csv'

print(f"--- Starting SEIS Data Generation (3 States) ---")
print(f"Loading data from '{RAW_DATA_FILE}' and '{THRESHOLDS_FILE}'...")

try:
    # --- 2. LOAD DATA (WITH FIX) ---
    
    # Load raw data (from cell 90) - header=None is correct
    df_raw = pd.read_csv(RAW_DATA_FILE, header=None)
    df_raw.columns = ['TimeStamp', 'Route_name', 'TravelTime', 'UsualTime', 'CongestionLevel', 'Routeid', 'SentForConfirmation']
    
    # Load thresholds (from cell 93) - header=0 IS THE FIX
    # This tells pandas to read the first row as the column names
    df_thresholds = pd.read_csv(THRESHOLDS_FILE, header=0) 
    
    # Now we must rename the columns to be consistent
    # We assume the file has columns in the order: Routeid, T1, T2
    df_thresholds.columns = ['Routeid', 'T1_seconds', 'T2_seconds']
    
    print("Data loaded successfully.")

    # --- 3. MERGE DATA & CALCULATE THRESHOLD RATIOS ---
    print("Converting 'Routeid' columns to numeric for matching...")
    # This will now work as the header row is not part of the data
    df_raw['Routeid'] = pd.to_numeric(df_raw['Routeid'], errors='coerce')
    df_thresholds['Routeid'] = pd.to_numeric(df_thresholds['Routeid'], errors='coerce')
    
    print("Calculating T1 and T2 ratios for each road...")
    
    # This merge will now work
    df_raw = pd.merge(df_raw, df_thresholds, on='Routeid', how='left')
    
    # Drop any roads that didn't have thresholds or had bad data
    df_raw.dropna(subset=['T1_seconds', 'T2_seconds', 'UsualTime', 'Routeid'], inplace=True)

    # Calculate the T1 and T2 Ratios
    df_raw['T1_Ratio'] = df_raw['T1_seconds'] / (60 * df_raw['UsualTime'])
    df_raw['T2_Ratio'] = df_raw['T2_seconds'] / (60 * df_raw['UsualTime'])
    
    # Calculate the actual travel time ratio
    df_raw['TravelTime_Ratio'] = df_raw['TravelTime'] / df_raw['UsualTime']

    print(f"Applying S/E/I state rules...")

    # --- 4. ASSIGN S/E/I STATES ---
    conditions = [
        (df_raw['TravelTime_Ratio'] >= df_raw['T2_Ratio']), # If >= T2, it's 'I'
        (df_raw['TravelTime_Ratio'] >= df_raw['T1_Ratio'])  # Else if >= T1, it's 'E'
    ]
    choices = ['I', 'E'] # 'I' for Infected, 'E' for Exposed
    df_raw['State'] = np.select(conditions, choices, default='S')
    
    # --- 5. BIN & DE-DUPLICATE ---
    print(f"Converting 'TimeStamp' to datetime objects...")
    df_raw['TimeStamp'] = pd.to_datetime(df_raw['TimeStamp'])
    
    print("Binning timestamps to 15-minute intervals...")
    df_raw['TimeBin'] = df_raw['TimeStamp'].dt.floor('15T')
    
    print("De-duplicating data...")
    df_raw = df_raw.sort_values(by='TimeStamp', ascending=True)
    df_clean = df_raw.drop_duplicates(
        subset=['TimeBin', 'Routeid'], 
        keep='first'
    )
    
    # --- 6. SAVE THE NEW GROUND-TRUTH FILE ---
    print(f"Saving binned S/E/I state data to '{OUTPUT_FILE}'...")
    df_clean_to_save = df_clean[['TimeBin', 'Routeid', 'State']]
    df_clean_to_save.to_csv(OUTPUT_FILE, index=False)
    
    print("\n--- S/E/I Data Generation Complete ---")
    print(f"New ground-truth file saved as '{OUTPUT_FILE}'")
    
    # Show a report of the new state distribution
    state_distribution = df_clean_to_save['State'].value_counts(normalize=True) * 100
    print("\nNew State Distribution:")
    print(state_distribution.to_markdown(floatfmt=".2f"))

except FileNotFoundError as e:
    print(f"\nFATAL ERROR: Could not find data file: {e.filename}")
    print(f"Please make sure '{RAW_DATA_FILE}' and '{THRESHOLDS_FILE}' are in the same folder.")
    sys.exit()
except Exception as e:
    print(f"An error occurred: {e}")
    sys.exit()