import pandas as pd

CLEAN_STATES_FILE = 'df_clean_binned_states.csv'
TIME_COLUMN_NAME = 'TimeBin'

df = pd.read_csv(CLEAN_STATES_FILE, parse_dates=[TIME_COLUMN_NAME])
unique_dates = sorted(df[TIME_COLUMN_NAME].dt.date.unique())

print("Found these unique dates in your data:")
for date in unique_dates:
    print(date)

if unique_dates:
    test_date = unique_dates[-1] # Get the last day
    print(f"\nYour 7th day (test date) is: {test_date}")
    print(f"Set TEST_DATE_STR = '{test_date}' in the scripts.")