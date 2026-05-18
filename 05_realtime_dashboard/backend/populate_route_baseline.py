import pandas as pd
from sqlalchemy import create_engine, text
import os
import logging
from datetime import datetime

# --- CONFIG ---
# Use the same DB_URL as your main script
DB_URL = os.environ.get("DB_URL", "postgresql+psycopg2://postgres:Sathwik%40sql@localhost:5432/postgres")
# --- END CONFIG ---

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def create_baseline_table(engine):
    """Creates the route_baseline table if it doesn't exist."""
    logging.info("Ensuring route_baseline table structure is in place...")
    
    # We must use the central 'routes_geo' table to get the length_m for TPM calculation
    # when processing the central 'traffic_data' log table.
    
    with engine.connect() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS route_baseline (
                route_id INT NOT NULL,
                day_of_week INT NOT NULL,     -- 1=Monday, 7=Sunday (PostgreSQL DOW starts at 0=Sunday)
                hour_of_day INT NOT NULL,     -- 0 to 23
                segment_duration_min INT NOT NULL, -- 0, 5, 10, ..., 55
                
                avg_tpm NUMERIC,              -- Historical Average Time Per Meter
                stddev_tpm NUMERIC,           -- Standard Deviation of TPM
                p90_ratio NUMERIC,            -- 90th Percentile of Congestion Ratio
                count INT,                    -- Number of samples used for calculation
                
                PRIMARY KEY (route_id, day_of_week, hour_of_day, segment_duration_min)
            );
        """))
        conn.commit()
    logging.info("route_baseline table is ready.")

def populate_baseline_data(engine):
    """Fetches, aggregates, and inserts historical data into route_baseline."""
    
    logging.info("Starting historical data aggregation...")
    
    # 1. Fetch necessary data from traffic_data (logs) and routes_geo (metadata)
    # This query joins the traffic logs with the route details to get the length_m 
    # required for calculating time_per_meter (TPM) if it wasn't logged correctly.
    query = """
    SELECT
        t1.route_id,
        t1.timestamp,
        t1.traffic_time,         -- current_time_min
        t1.usual_time,           -- usual_time_min
        t1.congestion_ratio,
        r.length_m
    FROM 
        traffic_data t1
    JOIN 
        routes_geo r ON t1.route_id = r.route_id
    WHERE
        t1.traffic_time IS NOT NULL AND t1.usual_time IS NOT NULL AND r.length_m > 0;
    """
    
    try:
        with engine.connect() as conn:
            df = pd.read_sql(text(query), conn)
    except Exception as e:
        logging.error(f"Error reading historical data from DB: {e}")
        return

    if df.empty:
        logging.warning("No historical traffic data found to generate baseline.")
        return

    logging.info(f"Successfully loaded {len(df)} historical records.")

    # 2. Pre-process and engineer features in Pandas
    
    # Calculate Time Per Meter (TPM): (traffic_time in seconds / length_m)
    df['time_per_meter'] = (df['traffic_time'] * 60.0) / df['length_m']
    
    # Calculate Time-based keys
    # DOW: 1=Monday, 7=Sunday (matches PostgreSQL convention for later query consistency)
    df['day_of_week'] = df['timestamp'].dt.isocalendar().day.astype(int) 
    df['hour_of_day'] = df['timestamp'].dt.hour
    # Segment: 0, 5, 10, ..., 55
    df['segment_duration_min'] = (df['timestamp'].dt.minute // 5) * 5

    # 3. Aggregate data by the time slices
    
    # Group by Route, Day, Hour, and 5-minute Segment
    baseline_df = df.groupby(['route_id', 'day_of_week', 'hour_of_day', 'segment_duration_min']).agg(
        avg_tpm=('time_per_meter', 'mean'),
        stddev_tpm=('time_per_meter', 'std'),
        p90_ratio=('congestion_ratio', lambda x: x.quantile(0.90)), # Calculate 90th percentile
        count=('route_id', 'size')
    ).reset_index()

    # Fill NaNs (e.g., if only one sample exists, stddev will be NaN)
    baseline_df['stddev_tpm'] = baseline_df['stddev_tpm'].fillna(0)
    
    logging.info(f"Generated baseline for {len(baseline_df)} time segments.")

    # 4. Insert into the route_baseline table
    
    try:
        with engine.connect() as conn:
            # Use 'replace' if you plan to run this script periodically to update the baseline
            baseline_df.to_sql(
                'route_baseline', 
                conn, 
                if_exists='replace', # Replace the whole table to ensure fresh data
                index=False, 
                dtype={
                    'route_id': text('INT'),
                    'day_of_week': text('INT'),
                    'hour_of_day': text('INT'),
                    'segment_duration_min': text('INT')
                }
            )
        logging.info("Successfully inserted aggregated data into route_baseline.")
    except Exception as e:
        logging.error(f"Error inserting data into route_baseline: {e}")
        
def run_baseline_generation():
    """Main execution function."""
    try:
        engine = create_engine(DB_URL)
        create_baseline_table(engine)
        populate_baseline_data(engine)
        logging.info("Baseline generation complete.")
    except Exception as e:
        logging.critical(f"Fatal error during database connection or process: {e}")

# Call this function in your separate ipynb file to run the population script
run_baseline_generation()