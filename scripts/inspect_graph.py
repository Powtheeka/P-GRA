import os
import pandas as pd


# -----------------------------------
# STEP 1: Find project folders
# -----------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")

nodes_path = os.path.join(RAW_DATA_DIR, "nodes.csv")
edges_path = os.path.join(RAW_DATA_DIR, "edges.csv")


# -----------------------------------
# STEP 2: Load datasets
# -----------------------------------

nodes = pd.read_csv(nodes_path)
edges = pd.read_csv(edges_path)

print("\n========== BASIC INFORMATION ==========")

print("\nNodes shape:", nodes.shape)
print("Edges shape:", edges.shape)

print("\nNodes columns:")
print(nodes.columns.tolist())

print("\nEdges columns:")
print(edges.columns.tolist())


# -----------------------------------
# STEP 3: Check missing values
# -----------------------------------

print("\n========== MISSING VALUES ==========")

print("\nMissing values in nodes:")
print(nodes.isnull().sum())

print("\nMissing values in edges:")
print(edges.isnull().sum())


# -----------------------------------
# STEP 4: Check duplicate nodes
# -----------------------------------

print("\n========== DUPLICATE CHECK ==========")

duplicate_nodes = nodes["node_id"].duplicated().sum()

print("Duplicate node IDs:", duplicate_nodes)


# -----------------------------------
# STEP 5: Check duplicate edges
# -----------------------------------

duplicate_edges = edges.duplicated().sum()

print("Duplicate complete edge rows:", duplicate_edges)


# -----------------------------------
# STEP 6: Validate source nodes
# -----------------------------------

print("\n========== GRAPH CONNECTION CHECK ==========")

node_ids = set(nodes["node_id"])

invalid_sources = edges[
    ~edges["source"].isin(node_ids)
]

invalid_targets = edges[
    ~edges["target"].isin(node_ids)
]

print("Invalid source nodes:", len(invalid_sources))
print("Invalid target nodes:", len(invalid_targets))


# -----------------------------------
# STEP 7: Road type distribution
# -----------------------------------

print("\n========== ROAD TYPE DISTRIBUTION ==========")

print(
    edges["road_type"]
    .value_counts(dropna=False)
)


# -----------------------------------
# STEP 8: Edge length summary
# -----------------------------------

print("\n========== EDGE LENGTH SUMMARY ==========")

print(edges["length"].describe())

# -----------------------------------
# STEP 9: Process road types
# -----------------------------------

def clean_road_type(value):
    # If the value is already a normal string
    if not isinstance(value, str):
        return str(value)

    # Handle values stored like:
    # "['footway', 'residential']"
    if value.startswith("[") and value.endswith("]"):
        value = value.strip("[]")
        value = value.split(",")[0]
        value = value.strip().strip("'").strip('"')

    return value


edges_processed = edges.copy()

edges_processed["road_type"] = (
    edges_processed["road_type"]
    .apply(clean_road_type)
)


# -----------------------------------
# STEP 10: Remove unnecessary column
# -----------------------------------

edges_processed = edges_processed[
    [
        "edge_id",
        "source",
        "target",
        "road_type",
        "length"
    ]
]


# -----------------------------------
# STEP 11: Copy nodes as processed
# -----------------------------------

nodes_processed = nodes.copy()


# -----------------------------------
# STEP 12: Save processed datasets
# -----------------------------------

PROCESSED_DATA_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed"
)

os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)


nodes_processed_path = os.path.join(
    PROCESSED_DATA_DIR,
    "nodes_processed.csv"
)

edges_processed_path = os.path.join(
    PROCESSED_DATA_DIR,
    "edges_processed.csv"
)


nodes_processed.to_csv(
    nodes_processed_path,
    index=False
)

edges_processed.to_csv(
    edges_processed_path,
    index=False
)


print("\n========== PROCESSED DATA SAVED ==========")

print("Processed nodes saved to:")
print(nodes_processed_path)

print("\nProcessed edges saved to:")
print(edges_processed_path)


# -----------------------------------
# STEP 13: Verify cleaned road types
# -----------------------------------

print("\n========== CLEANED ROAD TYPES ==========")

print(
    edges_processed["road_type"]
    .value_counts()
)