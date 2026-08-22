import os
import pandas as pd


# -----------------------------------
# STEP 1: Find project folders
# -----------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(BASE_DIR, "data")


NODES_PATH = os.path.join(
    DATA_DIR,
    "processed",
    "nodes_with_clean_elevation.csv"
)


EDGES_PATH = os.path.join(
    DATA_DIR,
    "processed",
    "edges_processed.csv"
)

OUTPUT_PATH = os.path.join(
    DATA_DIR,
    "processed",
    "edges_with_slope.csv"
)


# -----------------------------------
# STEP 2: Load datasets
# -----------------------------------

print("Loading nodes and edges...")

nodes = pd.read_csv(NODES_PATH)
edges = pd.read_csv(EDGES_PATH)

print("\nChecking elevation data:")
print(nodes["elevation"].describe())

print("\nInvalid -32768 values:")
print((nodes["elevation"] == -32768).sum())

print("Number of nodes:", len(nodes))
print("Number of edges:", len(edges))


# -----------------------------------
# STEP 3: Create elevation lookup
# -----------------------------------

elevation_lookup = dict(
    zip(nodes["node_id"], nodes["elevation"])
)


# -----------------------------------
# STEP 4: Get source elevation
# -----------------------------------

edges["source_elevation"] = edges["source"].map(
    elevation_lookup
)


# -----------------------------------
# STEP 5: Get target elevation
# -----------------------------------

edges["target_elevation"] = edges["target"].map(
    elevation_lookup
)


# -----------------------------------
# STEP 6: Calculate elevation change
# -----------------------------------

edges["elevation_change"] = (
    edges["target_elevation"]
    - edges["source_elevation"]
)


# -----------------------------------
# STEP 7: Calculate slope
# -----------------------------------

edges["slope"] = (
    edges["elevation_change"]
    / edges["length"]
)


# -----------------------------------
# STEP 8: Calculate absolute slope
# -----------------------------------

edges["absolute_slope"] = (
    edges["slope"].abs()
)


# -----------------------------------
# STEP 9: Convert slope to percentage
# -----------------------------------

edges["slope_percent"] = (
    edges["slope"] * 100
)

edges["absolute_slope_percent"] = (
    edges["absolute_slope"] * 100
)


# -----------------------------------
# STEP 10: Save result
# -----------------------------------

edges.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nSlope calculation completed!")

print("\nSample data:")

print(
    edges[
        [
            "edge_id",
            "source",
            "target",
            "length",
            "source_elevation",
            "target_elevation",
            "elevation_change",
            "slope_percent"
        ]
    ].head()
)

print("\nOutput saved to:")
print(OUTPUT_PATH)