import networkx as nx
import matplotlib.pyplot as plt
import sys

# --- CONFIGURATION ---
GRAPH_FILE = 'road_network_graph.graphml'
OUTPUT_IMAGE = 'road_network_map.png'

# --- MAIN SCRIPT ---
try:
    print(f"Loading graph from '{GRAPH_FILE}'...")
    # Load the graph, specifying node_type=int as in your fitting scripts
    G = nx.read_graphml(GRAPH_FILE, node_type=int)
    print(f"Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
    
    # --- Create the visualization ---
    print("Generating network layout... (This might take a moment)")
    
    # Use kamada_kawai_layout, which is often good for spatial-like networks.
    # It tries to space nodes out based on their network distance.
    pos = nx.kamada_kawai_layout(G)
    
    print("Plotting graph...")
    plt.figure(figsize=(12, 12))
    
    # Draw the graph with presentation-ready settings
    nx.draw_networkx(
        G,
        pos=pos,
        with_labels=True,  # Labels would be unreadable with 124 nodes
        node_size=50,       # Small nodes
        node_color='#1f78b4', # A professional blue
        edge_color='#999999', # Light gray for edges
        width=0.5,          # Thin edges
        arrows=True        # Don't show direction; it would be too cluttered
    )
    
    plt.title("Visualization of the Road Network Graph", fontsize=16)
    plt.axis('off') # Remove the x/y axes
    
    # Save the figure
    plt.savefig(OUTPUT_IMAGE, dpi=300, bbox_inches='tight')
    
    print("\n--- Success! ---")
    print(f"Network map saved to: {OUTPUT_IMAGE}")

except FileNotFoundError:
    print(f"FATAL ERROR: Could not find graph file: {GRAPH_FILE}")
    print("Please make sure the file is in the same directory.")
    sys.exit()
except Exception as e:
    print(f"An error occurred: {e}")
    sys.exit()