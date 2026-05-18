import eventlet
eventlet.monkey_patch()
import pandas as pd
import networkx as nx
import numpy as np
import json
import random
import os
from flask import Flask
from flask_socketio import SocketIO
from sqlalchemy import create_engine, text
from datetime import time, datetime, timedelta

# --- CONFIG ---
DB_URL = os.environ.get("DB_URL", "postgresql+psycopg2://postgres:Sathwik%40sql@localhost:5432/postgres")
GRAPH_FILE = 'road_network_graph.graphml'
CLUSTERS_FILE = 'road_clusters.csv'
PARAM_FILE = 'ultimate_spatiotemporal_parameters.json' # <--- USING MODEL 4 BRAIN

# Simulation Speed: 1 real second = 5 simulation minutes
SIM_SPEED_SECONDS = 1.0 
TIME_STEP_MINUTES = 5.0 

# --- STRESS TEST CONFIG ---
INJECTION_COUNT = 75  # <--- INJECT 75 ROADS
IS_PAUSED = False

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")
engine = create_engine(DB_URL)

# --- 1. LOAD DATA ---
def load_static_data():
    # 1. Routes
    query = "SELECT route_id, name, length_m, ST_AsGeoJSON(route_line)::json->'coordinates' AS coordinates FROM routes_geo;"
    with engine.connect() as conn:
        routes_df = pd.read_sql(text(query), conn)
    
    # 2. Graph & Clusters
    G = nx.read_graphml(GRAPH_FILE, node_type=int)
    clusters = pd.read_csv(CLUSTERS_FILE, index_col='Routeid')
    
    # 3. Model 4 Parameters
    print(f"Loading Ultimate Parameters from {PARAM_FILE}...")
    with open(PARAM_FILE, 'r') as f:
        params = json.load(f)
    
    return routes_df, G, clusters, params

ROUTES_DF, G, CLUSTERS, PARAMS = load_static_data()

PERIODS = {
    "AM_PEAK": (time(8, 0), time(11, 0)),
    "MID_DAY": (time(11, 15), time(17, 0)),
    "PM_PEAK": (time(17, 15), time(22, 0))
}

# --- MODEL 4 LOGIC (Learned Weights) ---
def get_params_ultimate(timestamp, road_id):
    current_time = timestamp.time()
    period_key = "MID_DAY"
    for key, (start, end) in PERIODS.items():
        if start <= current_time <= end:
            period_key = key
            break
    try:
        c_id = CLUSTERS.loc[road_id, 'Cluster']
        cluster_key = f"Cluster_{c_id}"
    except: 
        cluster_key = "Cluster_0"
    
    # Retrieve Beta, Mu, AND Learned Weight
    p = PARAMS.get(period_key, {}).get(cluster_key, {"beta": 0.1, "mu": 0.1, "upstream_weight": 0.5})
    return p['beta'], p['mu'], p.get('upstream_weight', 0.5)

def run_simulation_step(current_state, timestamp):
    next_state = current_state.copy()
    all_links = list(G.nodes())
    
    # Pre-calculate params for every road
    road_data = {}
    for link in all_links:
        beta, mu, w = get_params_ultimate(timestamp, link)
        road_data[link] = {
            "p_inf": 1 - np.exp(-beta * TIME_STEP_MINUTES),
            "p_rec": 1 - np.exp(-mu * TIME_STEP_MINUTES),
            "weight": w
        }

    # 1. Recovery (I -> S)
    for link in all_links:
        if current_state.get(link) == 'I':
            if random.random() < road_data[link]["p_rec"]:
                next_state[link] = 'S'

    # 2. Infection (S -> I) - USING LEARNED WEIGHTS
    for link in all_links:
        if current_state.get(link) == 'S':
            data = road_data[link]
            p_inf = data["p_inf"]
            if p_inf == 0: continue
            
            weighted_inf = 0.0
            
            # Downstream = 1.0 (Fixed Physics)
            for n in G.successors(link):
                if current_state.get(n) == 'I': 
                    weighted_inf += 1.0
            
            # Upstream = Learned Weight (The AI Brain)
            learned_w = data["weight"]
            for n in G.predecessors(link):
                if current_state.get(n) == 'I': 
                    weighted_inf += learned_w
            
            if weighted_inf > 0:
                prob = 1 - (1 - p_inf)**weighted_inf
                if random.random() < prob:
                    next_state[link] = 'I'
                    
    return next_state

# --- STRESS TEST WORKER ---
def stress_test_loop():
    print(f"Starting Model 4 Stress Test: Injecting {INJECTION_COUNT} Infections...")
    
    # 1. Init Clean Slate
    current_state = {node: 'S' for node in G.nodes()}
    
    # 2. INJECT 75 ROADS
    all_nodes = list(G.nodes())
    if len(all_nodes) > INJECTION_COUNT:
        infected_nodes = random.sample(all_nodes, INJECTION_COUNT)
    else:
        infected_nodes = all_nodes
        
    for node in infected_nodes:
        current_state[node] = 'I'
        
    print(f"--- INJECTION COMPLETE: {len(infected_nodes)} Roads set to RED ---")
    
    sim_time = datetime.now().replace(hour=8, minute=0, second=0)

    while True:
        # --- PAUSE CHECK ---
        if IS_PAUSED:
            socketio.emit("info", {"msg": "Simulation Paused"})
            eventlet.sleep(1.0)
            continue
        # -------------------

        # 1. Run Logic
        current_state = run_simulation_step(current_state, sim_time)
        sim_time += timedelta(minutes=TIME_STEP_MINUTES)
        
        # 2. Output
        outputs = []
        infected_count = 0
        
        for _, row in ROUTES_DF.iterrows():
            rid = int(row['route_id'])
            state = current_state.get(rid, 'S')
            
            usual_time = row['length_m'] / 10.0 / 60.0 
            if usual_time == 0: usual_time = 1
            
            if state == 'I':
                infected_count += 1
                col = "Red"
                curr_time = usual_time * 3.0
                ratio = 3.0
            else:
                col = "Green"
                curr_time = usual_time
                ratio = 1.0

            outputs.append({
                "route_id": rid,
                "name": row['name'],
                "color": col,
                "current_time_min": curr_time,
                "usual_time_min": usual_time,
                "congestion_ratio": ratio,
                "potential_congestion": (state == 'I'),
                "is_critical_anomaly": False
            })

        payload = {
            "timestamp": sim_time.isoformat(),
            "routes": outputs,
            "info": f"Model 4 Stress Test: {sim_time.strftime('%H:%M')} | Active Jams: {infected_count}"
        }
        
        socketio.emit("traffic_update", payload)
        eventlet.sleep(SIM_SPEED_SECONDS)

# --- HANDLERS ---
@socketio.on("connect")
def handle_connect():
    routes_data = [{"route_id": r.route_id, "name": r.name, "coordinates": r.coordinates} for _, r in ROUTES_DF.iterrows()]
    socketio.emit("routes_data", {"routes": routes_data})

@socketio.on("toggle_pause")
def handle_pause(data):
    global IS_PAUSED
    IS_PAUSED = data.get("paused", False)
    print(f"--- PAUSE STATE: {IS_PAUSED} ---")

if __name__ == "__main__":
    socketio.start_background_task(stress_test_loop)
    socketio.run(app, port=5000)