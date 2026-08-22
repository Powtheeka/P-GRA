import os
import osmnx as ox

# -----------------------------------
# STEP 1: Define output folders
# -----------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
GRAPH_DIR = os.path.join(BASE_DIR, "graphs")

os.makedirs(RAW_DATA_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)


# -----------------------------------
# STEP 2: Define study area
# -----------------------------------

bbox = (
    80.235,  # minimum longitude
    12.965,  # minimum latitude
    80.285,  # maximum longitude
    13.025   # maximum latitude
)


# -----------------------------------
# STEP 3: Download walking network
# -----------------------------------

print("Downloading road network...")

G = ox.graph.graph_from_bbox(
    bbox,
    network_type="walk"
)

print("Road network downloaded successfully!")
print("Number of nodes:", len(G.nodes))
print("Number of edges:", len(G.edges))


# -----------------------------------
# STEP 4: Save original graph
# -----------------------------------

graph_path = os.path.join(GRAPH_DIR, "road_network.graphml")

ox.save_graphml(G, graph_path)

print("\nGraph saved successfully!")
print(graph_path)


# -----------------------------------
# STEP 5: Convert graph to tables
# -----------------------------------

nodes, edges = ox.graph_to_gdfs(G)


# -----------------------------------
# STEP 6: Create clean nodes.csv
# -----------------------------------

nodes_clean = nodes.reset_index()

nodes_clean = nodes_clean[
    ["osmid", "y", "x", "street_count"]
]

nodes_clean.columns = [
    "node_id",
    "latitude",
    "longitude",
    "street_count"
]

nodes_path = os.path.join(RAW_DATA_DIR, "nodes.csv")

nodes_clean.to_csv(
    nodes_path,
    index=False
)

print("\nnodes.csv created successfully!")
print(nodes_path)


# -----------------------------------
# STEP 7: Create clean edges.csv
# -----------------------------------

edges_clean = edges.reset_index()

edges_clean = edges_clean[
    ["u", "v", "key", "highway", "length"]
]

edges_clean.columns = [
    "source",
    "target",
    "key",
    "road_type",
    "length"
]

# Create our own edge ID
edges_clean.insert(
    0,
    "edge_id",
    range(1, len(edges_clean) + 1)
)

edges_path = os.path.join(RAW_DATA_DIR, "edges.csv")

edges_clean.to_csv(
    edges_path,
    index=False
)

print("\nedges.csv created successfully!")
print(edges_path)


# -----------------------------------
# STEP 8: Show graph
# -----------------------------------

ox.plot_graph(G)