import os
import pandas as pd


# -----------------------------------
# STEP 1: Project paths
# -----------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(BASE_DIR, "data")

INPUT_PATH = os.path.join(
    DATA_DIR,
    "processed",
    "edges_with_slope.csv"
)

OUTPUT_PATH = os.path.join(
    DATA_DIR,
    "processed",
    "edges_with_terrain.csv"
)


# -----------------------------------
# STEP 2: Load data
# -----------------------------------

print("Loading edge data...")

edges = pd.read_csv(INPUT_PATH)

print("Number of edges:", len(edges))


# -----------------------------------
# STEP 3: Cap extreme slopes
# -----------------------------------

MAX_SLOPE = 20

edges["capped_slope_percent"] = (
    edges["absolute_slope_percent"]
    .clip(upper=MAX_SLOPE)
)


# -----------------------------------
# STEP 4: Normalize slope
# -----------------------------------

edges["terrain_difficulty"] = (
    edges["capped_slope_percent"]
    / MAX_SLOPE
)


# -----------------------------------
# STEP 5: Save dataset
# -----------------------------------

edges.to_csv(
    OUTPUT_PATH,
    index=False
)


# -----------------------------------
# STEP 6: Display results
# -----------------------------------

print("\nTerrain feature created successfully!")

print("\nSample:")

print(
    edges[
        [
            "edge_id",
            "road_type",
            "length",
            "slope_percent",
            "absolute_slope_percent",
            "capped_slope_percent",
            "terrain_difficulty"
        ]
    ].head(10)
)


print("\nTerrain difficulty statistics:")

print(
    edges["terrain_difficulty"].describe()
)


print("\nEdges capped at 20%:")

print(
    (edges["absolute_slope_percent"] > MAX_SLOPE).sum()
)


print("\nOutput saved to:")
print(OUTPUT_PATH)