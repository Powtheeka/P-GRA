import os
import random
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NODES_FILE = os.path.join(
    BASE_DIR, "data", "processed", "nodes_with_clean_elevation.csv"
)

EDGES_FILE = os.path.join(
    BASE_DIR, "data", "processed", "final_edges.csv"
)

TARGETS_FILE = os.path.join(
    BASE_DIR, "data", "processed", "gnn_training_targets.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "data", "processed", "gnn"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 1. LOAD DATA
# ============================================================

print("=" * 60)
print("LOADING DATA")
print("=" * 60)

nodes = pd.read_csv(NODES_FILE)
edges = pd.read_csv(EDGES_FILE)
targets = pd.read_csv(TARGETS_FILE)

print(f"Nodes   : {nodes.shape}")
print(f"Edges   : {edges.shape}")
print(f"Targets : {targets.shape}")


# ============================================================
# 2. VALIDATE NODE DATA
# ============================================================

print("\n" + "=" * 60)
print("VALIDATING NODE DATA")
print("=" * 60)

node_features = [
    "latitude",
    "longitude",
    "street_count",
    "elevation"
]

required_node_columns = ["node_id"] + node_features

missing_node_columns = [
    col for col in required_node_columns
    if col not in nodes.columns
]

if missing_node_columns:
    raise ValueError(
        f"Missing node columns: {missing_node_columns}"
    )

if nodes["node_id"].duplicated().any():
    raise ValueError("Duplicate node IDs found.")

if nodes[node_features].isnull().any().any():
    raise ValueError("Missing values found in node features.")

print("Node validation: PASSED")


# ============================================================
# 3. VALIDATE EDGE DATA
# ============================================================

print("\n" + "=" * 60)
print("VALIDATING EDGE DATA")
print("=" * 60)

edge_features = [
    "length",
    "terrain_difficulty",
    "traffic_proxy",
    "safety_proxy",
    "crowd_density_proxy"
]

required_edge_columns = [
    "edge_id",
    "source",
    "target"
] + edge_features

missing_edge_columns = [
    col for col in required_edge_columns
    if col not in edges.columns
]

if missing_edge_columns:
    raise ValueError(
        f"Missing edge columns: {missing_edge_columns}"
    )

if edges["edge_id"].duplicated().any():
    raise ValueError("Duplicate edge IDs found.")

if edges[edge_features].isnull().any().any():
    raise ValueError("Missing values found in edge features.")

# Check whether source/target nodes exist
node_ids = set(nodes["node_id"])

invalid_sources = ~edges["source"].isin(node_ids)
invalid_targets = ~edges["target"].isin(node_ids)

if invalid_sources.any():
    raise ValueError("Some edge source nodes do not exist.")

if invalid_targets.any():
    raise ValueError("Some edge target nodes do not exist.")

print("Edge validation: PASSED")


# ============================================================
# 4. VALIDATE TARGET DATA
# ============================================================

print("\n" + "=" * 60)
print("VALIDATING TARGET DATA")
print("=" * 60)

target_required_columns = [
    "scenario_id",
    "user_id",
    "date",
    "edge_id",
    "source",
    "target",
    "personalized_edge_cost"
]

missing_target_columns = [
    col for col in target_required_columns
    if col not in targets.columns
]

if missing_target_columns:
    raise ValueError(
        f"Missing target columns: {missing_target_columns}"
    )

if targets["personalized_edge_cost"].isnull().any():
    raise ValueError(
        "Missing personalized edge costs."
    )

duplicate_target_rows = targets.duplicated(
    subset=["scenario_id", "edge_id"]
).sum()

if duplicate_target_rows > 0:
    raise ValueError(
        f"Duplicate scenario-edge combinations: "
        f"{duplicate_target_rows}"
    )

print("Target validation: PASSED")


# ============================================================
# 5. NORMALIZE NODE FEATURES
# ============================================================

print("\n" + "=" * 60)
print("NORMALIZING NODE FEATURES")
print("=" * 60)

node_scaler = StandardScaler()

nodes_normalized = nodes.copy()

nodes_normalized[node_features] = node_scaler.fit_transform(
    nodes[node_features]
)

print("Node features:")
print(node_features)

print("\nNormalized node feature statistics:")

for col in node_features:
    print(
        f"{col:20s} "
        f"mean={nodes_normalized[col].mean():.4f}, "
        f"std={nodes_normalized[col].std():.4f}"
    )


# ============================================================
# 6. NORMALIZE EDGE FEATURES
# ============================================================

print("\n" + "=" * 60)
print("NORMALIZING EDGE FEATURES")
print("=" * 60)

edge_scaler = StandardScaler()

edges_normalized = edges.copy()

edges_normalized[edge_features] = edge_scaler.fit_transform(
    edges[edge_features]
)

print("Edge features:")
print(edge_features)

print("\nNormalized edge feature statistics:")

for col in edge_features:
    print(
        f"{col:25s} "
        f"mean={edges_normalized[col].mean():.4f}, "
        f"std={edges_normalized[col].std():.4f}"
    )


# ============================================================
# 7. CREATE SCENARIO SPLIT
# ============================================================

print("\n" + "=" * 60)
print("CREATING SCENARIO-LEVEL SPLIT")
print("=" * 60)

unique_scenarios = targets[
    "scenario_id"
].drop_duplicates().values

print(f"Total scenarios: {len(unique_scenarios)}")

# First split:
# 90% temporary
# 10% final test

train_val_scenarios, test_scenarios = train_test_split(
    unique_scenarios,
    test_size=0.10,
    random_state=SEED
)

# Then split the remaining 90%:
# 80% training
# 10% validation

train_scenarios, val_scenarios = train_test_split(
    train_val_scenarios,
    test_size=0.111111,
    random_state=SEED
)

print(f"Training scenarios   : {len(train_scenarios)}")
print(f"Validation scenarios : {len(val_scenarios)}")
print(f"Test scenarios       : {len(test_scenarios)}")


# ============================================================
# 8. CREATE SPLIT DATASETS
# ============================================================

train_targets = targets[
    targets["scenario_id"].isin(train_scenarios)
].copy()

val_targets = targets[
    targets["scenario_id"].isin(val_scenarios)
].copy()

test_targets = targets[
    targets["scenario_id"].isin(test_scenarios)
].copy()

print("\nTarget rows:")
print(f"Training   : {len(train_targets)}")
print(f"Validation : {len(val_targets)}")
print(f"Test       : {len(test_targets)}")


# ============================================================
# 9. SAVE NORMALIZED DATA
# ============================================================

print("\n" + "=" * 60)
print("SAVING DATA")
print("=" * 60)

nodes_normalized_file = os.path.join(
    OUTPUT_DIR,
    "nodes_normalized.csv"
)

edges_normalized_file = os.path.join(
    OUTPUT_DIR,
    "edges_normalized.csv"
)

train_file = os.path.join(
    OUTPUT_DIR,
    "train_targets.csv"
)

val_file = os.path.join(
    OUTPUT_DIR,
    "val_targets.csv"
)

test_file = os.path.join(
    OUTPUT_DIR,
    "test_targets.csv"
)

nodes_normalized.to_csv(
    nodes_normalized_file,
    index=False
)

edges_normalized.to_csv(
    edges_normalized_file,
    index=False
)

train_targets.to_csv(
    train_file,
    index=False
)

val_targets.to_csv(
    val_file,
    index=False
)

test_targets.to_csv(
    test_file,
    index=False
)


# ============================================================
# 10. SAVE FEATURE INFORMATION
# ============================================================

feature_info = {
    "node_features": node_features,
    "edge_features": edge_features,
    "target": "personalized_edge_cost",
    "seed": SEED,
    "train_scenarios": len(train_scenarios),
    "validation_scenarios": len(val_scenarios),
    "test_scenarios": len(test_scenarios)
}

feature_info_file = os.path.join(
    OUTPUT_DIR,
    "feature_info.txt"
)

with open(feature_info_file, "w") as f:

    f.write("GNN DATASET INFORMATION\n")
    f.write("=======================\n\n")

    f.write("Node features:\n")
    for feature in node_features:
        f.write(f"- {feature}\n")

    f.write("\nEdge features:\n")
    for feature in edge_features:
        f.write(f"- {feature}\n")

    f.write("\nTarget:\n")
    f.write("- personalized_edge_cost\n")

    f.write("\nScenario split:\n")
    f.write(f"- Training: {len(train_scenarios)}\n")
    f.write(f"- Validation: {len(val_scenarios)}\n")
    f.write(f"- Test: {len(test_scenarios)}\n")

    f.write(f"\nRandom seed: {SEED}\n")


# ============================================================
# 11. FINAL VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("FINAL VALIDATION")
print("=" * 60)

# Check scenario overlap
train_set = set(train_scenarios)
val_set = set(val_scenarios)
test_set = set(test_scenarios)

print(
    "Train ∩ Validation:",
    len(train_set & val_set)
)

print(
    "Train ∩ Test:",
    len(train_set & test_set)
)

print(
    "Validation ∩ Test:",
    len(val_set & test_set)
)

# Check total scenarios
total_split_scenarios = (
    len(train_set)
    + len(val_set)
    + len(test_set)
)

print(
    "Total split scenarios:",
    total_split_scenarios
)

if total_split_scenarios != len(unique_scenarios):
    raise ValueError(
        "Scenario split does not contain all scenarios."
    )

if (
    len(train_set & val_set) != 0
    or
    len(train_set & test_set) != 0
    or
    len(val_set & test_set) != 0
):
    raise ValueError(
        "Scenario leakage detected!"
    )

print("\nScenario leakage: NONE")

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)

print(f"\nPrepared files saved in:")
print(OUTPUT_DIR)