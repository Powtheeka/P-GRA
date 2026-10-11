import os
import numpy as np
import pandas as pd
import torch

from torch_geometric.data import Data


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

NODES_FILE = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "gnn",
    "nodes_normalized.csv"
)

EDGES_FILE = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "gnn",
    "edges_normalized.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "gnn"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "graph_data.pt"
)


# ============================================================
# 1. LOAD DATA
# ============================================================

print("=" * 60)
print("LOADING NORMALIZED DATA")
print("=" * 60)

nodes = pd.read_csv(NODES_FILE)
edges = pd.read_csv(EDGES_FILE)

print(f"Nodes: {nodes.shape}")
print(f"Edges: {edges.shape}")


# ============================================================
# 2. CREATE NODE ID → INTEGER INDEX MAPPING
# ============================================================

print("\n" + "=" * 60)
print("CREATING NODE INDEX MAPPING")
print("=" * 60)

# Neural networks work with continuous integer indices:
#
# 0, 1, 2, 3, ...
#
# But OSM node IDs may be arbitrary values.
#
# Therefore:
#
# OSM node ID → GNN node index

node_id_to_index = {
    node_id: index
    for index, node_id in enumerate(nodes["node_id"])
}

print(
    f"Number of mapped nodes: "
    f"{len(node_id_to_index)}"
)


# ============================================================
# 3. CONVERT SOURCE/TARGET IDs
# ============================================================

print("\n" + "=" * 60)
print("CREATING EDGE CONNECTIVITY")
print("=" * 60)

source_indices = []
target_indices = []

invalid_edges = 0

for _, row in edges.iterrows():

    source = row["source"]
    target = row["target"]

    if source not in node_id_to_index:
        invalid_edges += 1
        continue

    if target not in node_id_to_index:
        invalid_edges += 1
        continue

    source_indices.append(
        node_id_to_index[source]
    )

    target_indices.append(
        node_id_to_index[target]
    )


if invalid_edges > 0:
    raise ValueError(
        f"Found {invalid_edges} edges "
        f"with invalid node references."
    )


# PyTorch Geometric format:
#
# edge_index =
#
# [[source1, source2, source3, ...],
#  [target1, target2, target3, ...]]

edge_index = torch.tensor(
    [
        source_indices,
        target_indices
    ],
    dtype=torch.long
)

print(
    f"edge_index shape: "
    f"{tuple(edge_index.shape)}"
)


# ============================================================
# 4. CREATE NODE FEATURE MATRIX
# ============================================================

print("\n" + "=" * 60)
print("CREATING NODE FEATURES")
print("=" * 60)

node_feature_columns = [
    "latitude",
    "longitude",
    "street_count",
    "elevation"
]

x = torch.tensor(
    nodes[node_feature_columns].values,
    dtype=torch.float32
)

print(f"Node feature matrix shape: {tuple(x.shape)}")

# Expected:
#
# (3953, 4)


# ============================================================
# 5. CREATE EDGE FEATURE MATRIX
# ============================================================

print("\n" + "=" * 60)
print("CREATING EDGE FEATURES")
print("=" * 60)

edge_feature_columns = [
    "length",
    "terrain_difficulty",
    "traffic_proxy",
    "safety_proxy",
    "crowd_density_proxy"
]

edge_attr = torch.tensor(
    edges[edge_feature_columns].values,
    dtype=torch.float32
)

print(
    f"Edge feature matrix shape: "
    f"{tuple(edge_attr.shape)}"
)

# Expected:
#
# (10490, 5)


# ============================================================
# 6. CREATE PYTORCH GEOMETRIC DATA OBJECT
# ============================================================

print("\n" + "=" * 60)
print("CREATING GRAPH OBJECT")
print("=" * 60)

graph_data = Data(
    x=x,
    edge_index=edge_index,
    edge_attr=edge_attr
)

print(graph_data)


# ============================================================
# 7. BASIC VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("GRAPH VALIDATION")
print("=" * 60)

print(
    f"Number of nodes : "
    f"{graph_data.num_nodes}"
)

print(
    f"Number of edges : "
    f"{graph_data.num_edges}"
)

print(
    f"Node features   : "
    f"{graph_data.num_node_features}"
)

print(
    f"Edge features   : "
    f"{graph_data.edge_attr.shape[1]}"
)

if graph_data.num_nodes != len(nodes):
    raise ValueError(
        "Node count mismatch!"
    )

if graph_data.num_edges != len(edges):
    raise ValueError(
        "Edge count mismatch!"
    )

if graph_data.edge_attr.shape[0] != len(edges):
    raise ValueError(
        "Edge feature count mismatch!"
    )

if graph_data.x.isnan().any():
    raise ValueError(
        "NaN found in node features!"
    )

if graph_data.edge_attr.isnan().any():
    raise ValueError(
        "NaN found in edge features!"
    )

print("\nAll graph checks passed.")


# ============================================================
# 8. SAVE GRAPH
# ============================================================

torch.save(
    graph_data,
    OUTPUT_FILE
)

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)

print(
    f"Graph saved to:\n{OUTPUT_FILE}"
)