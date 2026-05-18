import asyncio
import httpx
import time
import os
from datetime import datetime
from flask import Flask, request
from flask_cors import CORS
from flask_socketio import SocketIO
from sqlalchemy import create_engine, text
import pandas as pd
import logging
import eventlet
import eventlet.wsgi

# Runtime configuration
DB_URL = os.environ.get("DB_URL")
MAPS_API_KEY = os.environ.get("MAPS_API_KEY")
POLL_INTERVAL_SECONDS = int(os.environ.get("POLL_INTERVAL_SECONDS", 15))
CONFIRMATION_MULTIPLIER = 1.5
CONFIRMATION_CYCLES = 3
CONFIRMATION_SLEEP_SECONDS = 60
ANOMALY_SHORT_TERM_MINUTES = 15
ANOMALY_SHORT_TERM_TPM_FACTOR = 1.30
ANOMALY_SHORT_TERM_RATIO_FACTOR = 1.15
ANOMALY_TIER2_SIGMA = 2.0

# Updated by the frontend tolerance control.
TOLERANCE_THRESHOLD_PERCENT = 25


if DB_URL is None:
    raise RuntimeError("DB_URL is not set. Example: postgresql+psycopg2://user:password@localhost:5432/postgres")

if MAPS_API_KEY is None:
    raise RuntimeError("MAPS_API_KEY is not set. Set it before starting the realtime dashboard backend.")

app = Flask(__name__)
CORS(app, resources={r"/routes": {"origins": "*"}})

# Allow all origins for local development. Restrict this for deployment.
socketio = SocketIO(app, cors_allowed_origins="*")

engine = create_engine(DB_URL, pool_pre_ping=True)
def load_routes():
    query = """
    SELECT
        route_id,
        name,
        length_m,
        ST_Y(start_point) AS start_lat,
        ST_X(start_point) AS start_lon,
        ST_Y(end_point) AS end_lat,
        ST_X(end_point) AS end_lon,
        t1,
        t2,
        ST_AsGeoJSON(route_line)::json->'coordinates' AS coordinates
    FROM routes_geo;
    """
    with engine.connect() as conn:
        df = pd.read_sql(text(query), conn)
    if df.empty:
        app.logger.error("No routes found in routes_geo, exiting.")
        raise RuntimeError("No routes found in routes_geo")
    return df

ROUTES = load_routes()

def categorize(t1,t2,ratio):
    
    if ratio < t1:
        return "Green"
    elif ratio < t2:
        return "Orange"
    else:
        return "Red"
    

async def get_travel_times_async(client: httpx.AsyncClient, startlat, startlon, endlat, endlon):
    """Fetch current and usual travel times for a route segment."""
    url = "https://maps.googleapis.com/maps/api/distancematrix/json"
    params = {
        "origins": f"{startlat},{startlon}",
        "destinations": f"{endlat},{endlon}",
        "departure_time": "now",
        "key": MAPS_API_KEY
    }
    try:
        r = await client.get(url, params=params, timeout=30.0)
        data = r.json()
        if data.get("status") == "OK" and data["rows"][0]["elements"][0].get("status") == "OK":
            element = data["rows"][0]["elements"][0]
            return element["duration_in_traffic"]["value"] / 60.0, element["duration"]["value"] / 60.0
        else:
            app.logger.warning(f"Maps API response error for {startlat},{startlon}→{endlat},{endlon}: {data}")
    except Exception as e:
        app.logger.exception("Error calling Maps API: %s", e)
    return None, None


def write_measurement(conn, route_id, current_time, usual_time, sent_for_confirmation=False,color="Green"):
    """Store a traffic measurement in the central and per-route tables."""
    df=ROUTES
    row = df[df.route_id == route_id].iloc[0]
    t1=row.t1
    t2=row.t2
    length_m=row.length_m
    ratio = (current_time / usual_time) if (current_time and usual_time and usual_time > 0) else None
    time_per_meter = float((current_time*60)) if (current_time and length_m ) else None
   
    # Central measurement table.
    conn.execute(text("""
        CREATE TABLE IF NOT EXISTS traffic_data (
            id SERIAL PRIMARY KEY,
            route_id INT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            traffic_time NUMERIC,
            usual_time NUMERIC,
            congestion_ratio NUMERIC,
            time_per_meter NUMERIC,
            sent_for_confirmation BOOLEAN DEFAULT FALSE
        );
    """))

    conn.execute(text("""
        INSERT INTO traffic_data (route_id, timestamp, traffic_time, usual_time, congestion_ratio, time_per_meter, sent_for_confirmation)
        VALUES (:route_id, now(), :traffic_time, :usual_time, :ratio, :tpm, :sent)
    """), {
        "route_id": route_id,
        "traffic_time": current_time,
        "usual_time": usual_time,
        "ratio": ratio,
        "tpm": time_per_meter,
        "sent": sent_for_confirmation
    })

    # Per-route measurement table for short-term history checks.
    tbl = f"traffic_route_{route_id}"
    conn.execute(text(f"""
        CREATE TABLE IF NOT EXISTS {tbl} (
            id SERIAL PRIMARY KEY,
            measured_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
            current_time_min NUMERIC,
            usual_time_min NUMERIC,
            congestion_ratio NUMERIC,
            time_per_meter NUMERIC,
            sent_for_confirmation BOOLEAN DEFAULT FALSE
        );
    """))
    conn.execute(text(f"""
        INSERT INTO {tbl} (current_time_min, usual_time_min, congestion_ratio, time_per_meter, sent_for_confirmation)
        VALUES (:ct, :ut, :ratio, :tpm, :sent)
    """), {
        "ct": current_time,
        "ut": usual_time,
        "ratio": ratio,
        "tpm": time_per_meter,
        "sent": sent_for_confirmation
    })


# --- Core async processing function for one polling cycle ---
async def fetch_all_and_store():
    
    df=ROUTES
    # 2) Fetch travel times concurrently
    async with httpx.AsyncClient() as client:
        tasks = []
        for _, row in df.iterrows():
            tasks.append(get_travel_times_async(client, row.start_lat, row.start_lon, row.end_lat, row.end_lon))
        results = await asyncio.gather(*tasks, return_exceptions=True)
    # 3) Write to DB and check for congestion/confirmation
    outputs = []
    with engine.begin() as conn:  # auto-commit transaction
        # Ensure central traffic_data table exists
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS traffic_data (
                id SERIAL PRIMARY KEY,
                route_id INT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                traffic_time NUMERIC,
                usual_time NUMERIC,
                congestion_ratio NUMERIC,
                time_per_meter NUMERIC,
                sent_for_confirmation BOOLEAN DEFAULT FALSE
            );
        """))
        for i, (_, row) in enumerate(df.iterrows()):
            route_id = int(row.route_id)
            length_m=float(row.length_m)
            name = row['name']
            res = results[i]
            if isinstance(res, Exception):
                app.logger.exception("Exception for route %s: %s", route_id, res)
                continue
            current_time, usual_time = res
            if current_time is None or usual_time is None:
                # skip or record nulls
                write_measurement(conn, route_id, None, None, sent_for_confirmation=False)
                outputs.append({"route_id": route_id, "name": name, "status": "no_data"})
                continue
            
            # Core traffic metrics.
            time_per_meter = float((current_time * 60)  ) if length_m > 0 else 0
            congestion_ratio = (current_time / usual_time) if usual_time > 0 else 0

            # Short-term anomaly detection state.
            is_critical_anomaly = False
            is_tier1_triggered = False
	            
            # Tier 1: short-term statistical deviation check.
            
            if time_per_meter > 0 and congestion_ratio > 0:
                tbl = f"traffic_route_{route_id}"
                
                short_term_query = text(f"""
                    SELECT 
                        AVG(time_per_meter) AS avg_tpm_short,
                        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY congestion_ratio) AS median_ratio_short
                    FROM {tbl} 
                    WHERE measured_at >= NOW() - INTERVAL '{ANOMALY_SHORT_TERM_MINUTES} minutes';
                """)
                
                try:
                    short_data = conn.execute(short_term_query).fetchone()
                except Exception as e:
                    app.logger.warning(f"Skipping Tier 1 check for route {route_id}. Missing history.")
                    short_data = None
                
                is_sudden_tpm_spike = False
                is_sudden_ratio_spike = False
                
                if short_data and short_data.avg_tpm_short and short_data.median_ratio_short:
                    avg_tpm_short = float(short_data.avg_tpm_short)
                    median_ratio_short = float(short_data.median_ratio_short)
                    
                    if avg_tpm_short > 0:
                        if time_per_meter > (avg_tpm_short * ANOMALY_SHORT_TERM_TPM_FACTOR):
                            is_sudden_tpm_spike = True
	                            
                    if median_ratio_short > 0:
                        if congestion_ratio > (median_ratio_short * ANOMALY_SHORT_TERM_RATIO_FACTOR):
                            is_sudden_ratio_spike = True

                    is_tier1_triggered = is_sudden_tpm_spike and is_sudden_ratio_spike
	            
            # Dynamic threshold adjustment.
            t1 = float(row.t1)
            t2 = float(row.t2)
            
            tolerance_factor = 1 + (TOLERANCE_THRESHOLD_PERCENT / 100.0)
            
            t1_adjusted = t1 * tolerance_factor
            t2_adjusted = t2 * tolerance_factor

            color = categorize(t1_adjusted, t2_adjusted, time_per_meter)
	            
            write_measurement(conn, route_id, current_time, usual_time, sent_for_confirmation=False,color=color)

            is_potential = (time_per_meter > t2_adjusted)
            outputs.append({
                "route_id": route_id,
                "name": name,
                "current_time_min": current_time,
                "color":color,
                "usual_time_min": usual_time,
                "congestion_ratio": round(congestion_ratio, 3) if congestion_ratio > 0 else None,
                "potential_congestion": bool(is_potential),
                "is_critical_anomaly": is_tier1_triggered
            })

    confirmed = []
	    
    payload = {"timestamp": datetime.utcnow().isoformat(), "routes": outputs, "confirmed": confirmed}
    return payload

def trigger_immediate_update():
    """Run a single update and emit results after a tolerance change."""
    app.logger.info("Tolerance changed, triggering immediate data refresh.")
    try:
        payload = asyncio.run(fetch_all_and_store())
        socketio.emit("traffic_update", payload)
        app.logger.info("Immediate data refresh complete.")
    except Exception as e:
        app.logger.exception("Error during immediate data refresh: %s", e)


@socketio.on("set_tolerance")
def handle_set_tolerance(data):
    """Handle tolerance updates from the frontend."""
    global TOLERANCE_THRESHOLD_PERCENT
    try:
        new_threshold = int(data.get('threshold', 25))
        if 0 <= new_threshold <= 100:
            TOLERANCE_THRESHOLD_PERCENT = new_threshold-50
            app.logger.info(f"Alert tolerance updated to {TOLERANCE_THRESHOLD_PERCENT}% by client {request.sid}")
            socketio.start_background_task(trigger_immediate_update)
        else:
            app.logger.warning(f"Client {request.sid} sent invalid tolerance value: {data.get('threshold')}")
    except (ValueError, TypeError):
        app.logger.warning(f"Could not parse tolerance value from client {request.sid}: {data.get('threshold')}")


@socketio.on("connect")
def handle_connect():
    sid = request.sid
    app.logger.info("Client connected: %s", sid)
    socketio.emit("info", {"msg": "connected"}, to=sid)

    try:
        routes = [
            {
                "route_id": int(row.route_id),
                "name": row.name,
                "coordinates": row.coordinates,
            }
            for _, row in ROUTES.iterrows()
        ]
        socketio.emit("routes_data", {"routes": routes}, to=sid)
    except Exception as e:
        app.logger.exception("Failed to send routes_data: %s", e)

    try:
        # Initial status send on connect
        payload = asyncio.run(fetch_all_and_store())
        socketio.emit("traffic_update", payload, to=sid)
    except Exception as e:
        app.logger.exception("Failed to send initial traffic snapshot: %s", e)

@socketio.on("disconnect")
def handle_disconnect():
    sid = request.sid
    app.logger.info("Client disconnected: %s", sid)

# Health-check HTTP endpoint
@app.route("/health")
def health():
    return {"status": "ok", "time": datetime.utcnow().isoformat()}

def background_worker():
    app.logger.info("Starting background traffic worker...")
    eventlet.sleep(5) 
    while True:
        try:
            start = time.time()
            app.logger.info("Polling cycle started at %s", datetime.utcnow().isoformat())
            payload = asyncio.run(fetch_all_and_store())
            socketio.emit("traffic_update", payload)
            elapsed = time.time() - start
            sleep_for = max(0, POLL_INTERVAL_SECONDS - elapsed)
            app.logger.info("Polling cycle finished (%.2fs). Sleeping for %.2fs", elapsed, sleep_for)
            eventlet.sleep(sleep_for)
        except Exception as e:
            app.logger.exception("Error in background worker: %s", e)
            eventlet.sleep(5)

# --- App start ---
if __name__ == "__main__":
    socketio.start_background_task(background_worker)
    socketio.run(app, host="0.0.0.0", port=5000, debug=True, use_reloader=False)
