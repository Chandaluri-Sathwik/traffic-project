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
PARAM_FILE = 'ultimate_parameters_SEIS.json' # <--- SEIS PARAMETERS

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
    
    # 3. SEIS Parameters
    print(f"Loading SEIS Parameters from {PARAM_FILE}...")
    try:
        with open(PARAM_FILE, 'r') as f:
            params = json.load(f)
    except FileNotFoundError:
        print("WARNING: Param file not found. Using defaults.")
        params = {}
    
    return routes_df, G, clusters, params

ROUTES_DF, G, CLUSTERS, PARAMS = load_static_data()

PERIODS = {
    "AM_PEAK": (time(8, 0), time(11, 0)),
    "MID_DAY": (time(11, 15), time(17, 0)),
    "PM_PEAK": (time(17, 15), time(22, 0))
}

# --- SEIS MODEL LOGIC ---
def get_params_seis(timestamp, road_id):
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
    
    # Retrieve SEIS Params: Beta (S->E), Sigma (E->I), Mu (I->S), Weight
    p = PARAMS.get(period_key, {}).get(cluster_key, {
        "beta": 0.1, 
        "sigma": 0.1, 
        "mu": 0.1, 
        "upstream_weight": 0.5
    })
    return p['beta'], p['sigma'], p['mu'], p.get('upstream_weight', 0.5)

def run_seis_step(current_state, timestamp):
    next_state = current_state.copy()
    all_links = list(G.nodes())
    
    # Pre-calculate params for every road
    road_data = {}
    for link in all_links:
        beta, sigma, mu, w = get_params_seis(timestamp, link)
        road_data[link] = {
            "p_beta": 1 - np.exp(-beta * TIME_STEP_MINUTES),   # S -> E
            "p_sigma": 1 - np.exp(-sigma * TIME_STEP_MINUTES), # E -> I
            "p_mu": 1 - np.exp(-mu * TIME_STEP_MINUTES),       # I -> S
            "weight": w
        }

    # 1. Calculate Infected Neighbors Impact (Weighted)
    # We need to know who is 'I' to infect 'S' -> 'E'
    infected_pressure = {}
    for link in all_links:
        if current_state.get(link, 'S') == 'S':
            w_count = 0.0
            upstream_w = road_data[link]['weight']
            
            # Downstream neighbors (Traffic ahead is backed up) -> High Impact
            for n in G.successors(link):
                if current_state.get(n, 'S') == 'I':
                    w_count += 1.0
            
            # Upstream neighbors (Traffic behind is pushing) -> Weighted Impact
            for n in G.predecessors(link):
                if current_state.get(n, 'S') == 'I':
                    w_count += upstream_w
            
            infected_pressure[link] = w_count

    # 2. Run Transitions
    for link in all_links:
        state = current_state.get(link, 'S')
        params = road_data[link]
        
        if state == 'S':
            # Susceptible -> Exposed (Green -> Orange)
            m = infected_pressure.get(link, 0)
            if m > 0:
                prob = 1 - (1 - params['p_beta'])**m
                if random.random() < prob:
                    next_state[link] = 'E'
        
        elif state == 'E':
            # Exposed -> Infected (Orange -> Red)
            # This is "Progression" (incubation period of a traffic jam)
            if random.random() < params['p_sigma']:
                next_state[link] = 'I'
                
        elif state == 'I':
            # Infected -> Susceptible (Red -> Green)
            # Recovery
            if random.random() < params['p_mu']:
                next_state[link] = 'S'
                    
    return next_state

# --- WORKER ---
def stress_test_loop():
    print(f"Starting SEIS Stress Test: Injecting {INJECTION_COUNT} Infections...")
    
    # 1. Clean Slate (All Green)
    current_state = {node: 'S' for node in G.nodes()}
    
    # 2. Inject 'I' (Red)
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
        
        # 1. Run SEIS Logic
        current_state = run_seis_step(current_state, sim_time)
        sim_time += timedelta(minutes=TIME_STEP_MINUTES)
        
        # 2. Output
        outputs = []
        counts = {'S': 0, 'E': 0, 'I': 0}
        
        for _, row in ROUTES_DF.iterrows():
            rid = int(row['route_id'])
            state = current_state.get(rid, 'S')
            counts[state] += 1
            
            usual_time = row['length_m'] / 10.0 / 60.0 
            if usual_time == 0: usual_time = 1
            
            # --- COLOR MAPPING ---
            if state == 'I':
                col = "Red"
                ratio = 3.0
                curr_time = usual_time * 3.0
            elif state == 'E':
                col = "Orange"  # <--- THE NEW STATE
                ratio = 1.5     # Slow traffic, but not stopped
                curr_time = usual_time * 1.5
            else:
                col = "Green"
                ratio = 1.0
                curr_time = usual_time

            outputs.append({
                "route_id": rid,
                "name": row['name'],
                "color": col,
                "current_time_min": curr_time,
                "usual_time_min": usual_time,
                "congestion_ratio": ratio,
                "potential_congestion": (state == 'I' or state == 'E'), # Warn on E too
                "is_critical_anomaly": False
            })

        payload = {
            "timestamp": sim_time.isoformat(),
            "routes": outputs,
            "info": f"SEIS Model: Green({counts['S']}) | Orange({counts['E']}) | Red({counts['I']})"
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