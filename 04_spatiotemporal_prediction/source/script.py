import pandas as pd
import networkx as nx
import numpy as np

# A function to calculate the Haversine distance between two (lat, lon) points in meters
def haversine(lat1, lon1, lat2, lon2):
    """
    Calculate the great-circle distance between two points 
    on the earth (specified in decimal degrees)
    """
    R = 6371000  # Earth radius in meters
    
    # Convert decimal degrees to radians 
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    delta_phi = np.radians(lat2 - lat1)
    delta_lambda = np.radians(lon2 - lon1)
    
    # Haversine formula
    a = np.sin(delta_phi / 2.0)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2.0)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    
    distance = R * c # Output distance in meters
    return distance

# --- 1. Load your CSV file ---
try:
    df = pd.read_csv('final routes 125.csv')
except FileNotFoundError:
    print("Error: 'final routes 125.csv' not found. Make sure it's in the same directory.")
    exit()

# --- 2. Create an empty Directed Graph ---
# A DiGraph is used because traffic flows in one direction (A -> B)
G = nx.DiGraph()

# --- 3. Add all 125 routes as nodes ---
# We store the road's name and length as attributes of the node
for index, row in df.iterrows():
    G.add_node(row['route_id'], name=row['name'], length=row['length_m'])

print(f"Added {G.number_of_nodes()} nodes (road segments) to the graph.")

# --- 4. Find and add the edges (connections) ---
# This threshold defines an "intersection"
# If end of road A is within 20m of start of road B, we connect them
CONNECTION_THRESHOLD_METERS = 20

edge_count = 0
# Iterate through every possible pair of roads
for i, row_a in df.iterrows():
    for j, row_b in df.iterrows():
        if i == j:
            continue  # A road can't connect to itself
        
        # Get the end point of road A
        end_a = (row_a['end_lat'], row_a['end_lon'])
        
        # Get the start point of road B
        start_b = (row_b['start_lat'], row_b['start_lon'])
        
        # Calculate the distance between them
        distance = haversine(end_a[0], end_a[1], start_b[0], start_b[1])
        
        # If they are very close, create a directed edge from A to B
        if distance < CONNECTION_THRESHOLD_METERS:
            # Add an edge from A -> B, representing the flow of traffic
            G.add_edge(row_a['route_id'], row_b['route_id'])
            edge_count += 1

print(f"Found and added {edge_count} edges (connections) to the graph.")

# --- 5. Show examples of the graph structure ---
print("\n--- Graph Examples ---")
# G.successors(id) = "downstream" neighbors (where traffic flows TO)
# G.predecessors(id) = "upstream" neighbors (where traffic flows FROM)

# This "predecessors" list is what you will use for your infection rule!
for route_id in [1, 2, 5]: # Using IDs from your file
     if route_id in G:
        downstream_neighbors = list(G.successors(route_id))
        upstream_neighbors = list(G.predecessors(route_id))
        
        print(f"\n--- Route {route_id} ('{G.nodes[route_id]['name']}') ---")
        print(f"   -> Flows INTO (Downstream): {downstream_neighbors}")
        print(f"   <- Is fed BY (Upstream):   {upstream_neighbors}")
        if upstream_neighbors:
            print(f"   (If Route {route_id} gets congested, it can 'infect' {upstream_neighbors})")


# --- 6. Save the graph to a file ---
# We use .graphml as it's a standard, portable format
nx.write_graphml(G, "road_network_graph.graphml")

print(f"\n--- Success! ---")
print("Your network graph is built and saved as 'road_network_graph.graphml'")
print("You can now load this file in your main simulation script.")