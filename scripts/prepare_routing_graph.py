import pandas as pd
import networkx as nx
import os


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

NODE_FILE = "data/processed/gnn/nodes_normalized.csv"
EDGE_FILE = "data/processed/gnn/edges_normalized.csv"
RAW_EDGE_FILE = "data/processed/final_edges.csv"

OUTPUT_FILE = "graphs/routing_graph.graphml"


# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

print("Loading node and edge data...")

nodes = pd.read_csv(NODE_FILE)
edges = pd.read_csv(EDGE_FILE)
raw_edges = pd.read_csv(RAW_EDGE_FILE)

print(f"Nodes: {nodes.shape}")
print(f"Normalized edges: {edges.shape}")
print(f"Raw edges: {raw_edges.shape}")


# --------------------------------------------------
# 3. Basic validation
# --------------------------------------------------

required_node_columns = [
    "node_id",
    "latitude",
    "longitude"
]

required_edge_columns = [
    "edge_id",
    "source",
    "target",
    "length"
]

for col in required_node_columns:
    if col not in nodes.columns:
        raise ValueError(f"Missing node column: {col}")

for col in required_edge_columns:
    if col not in edges.columns:
        raise ValueError(f"Missing edge column: {col}")


# --------------------------------------------------
# 4. Create lookup for original edge lengths
# --------------------------------------------------

raw_length_lookup = dict(
    zip(
        raw_edges["edge_id"].astype(int),
        raw_edges["length"].astype(float)
    )
)

print("Raw edge lengths loaded:", len(raw_length_lookup))






# --------------------------------------------------
# 4. Create directed multigraph
# --------------------------------------------------

G = nx.MultiDiGraph()


# --------------------------------------------------
# 5. Add nodes
# --------------------------------------------------

for _, row in nodes.iterrows():

    node_id = int(row["node_id"])

    G.add_node(
        node_id,
        latitude=float(row["latitude"]),
        longitude=float(row["longitude"])
    )


# --------------------------------------------------
# 6. Add edges
# --------------------------------------------------

for _, row in edges.iterrows():

    edge_id = int(row["edge_id"])
    source = int(row["source"])
    target = int(row["target"])

    if edge_id not in raw_length_lookup:
        raise ValueError(
        f"Missing original length for edge {edge_id}"
    )

    length = raw_length_lookup[edge_id]

    G.add_edge(
        source,
        target,
        key=edge_id,
        edge_id=edge_id,
        length=length
    )


# --------------------------------------------------
# 7. Validation
# --------------------------------------------------

print("\nRouting graph created")

print("Number of nodes:", G.number_of_nodes())
print("Number of edges:", G.number_of_edges())

# Check physical edge lengths

lengths = []

for u, v, key, data in G.edges(
    keys=True,
    data=True
):
    lengths.append(float(data["length"]))

print("\nLength statistics")
print("Minimum length :", min(lengths))
print("Maximum length :", max(lengths))
print("Mean length    :", sum(lengths) / len(lengths))

if min(lengths) <= 0:
    raise ValueError(
        "Invalid non-positive edge length detected!"
    )


# Check edge IDs
edge_ids = []

for u, v, key, data in G.edges(keys=True, data=True):
    edge_ids.append(data["edge_id"])

print("Unique edge IDs:", len(set(edge_ids)))

if len(edge_ids) != len(set(edge_ids)):
    raise ValueError("Duplicate edge IDs detected!")


# Check source/target validity
invalid_edges = 0

for u, v, key in G.edges(keys=True):

    if u not in G.nodes:
        invalid_edges += 1

    if v not in G.nodes:
        invalid_edges += 1

print("Invalid edges:", invalid_edges)

if invalid_edges != 0:
    raise ValueError("Invalid source/target nodes found!")


# --------------------------------------------------
# 8. Save
# --------------------------------------------------

os.makedirs("graphs", exist_ok=True)

nx.write_graphml(G, OUTPUT_FILE)

print("\nSaved routing graph:")
print(OUTPUT_FILE)

print("\nAll routing graph checks passed.")