import os
import pandas as pd


# -----------------------------------
# STEP 1: Find project folders
# -----------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(BASE_DIR, "data")

ELEVATION_PATH = os.path.join(
    DATA_DIR,
    "processed",
    "nodes_with_elevation.csv"
)


# -----------------------------------
# STEP 2: Load data
# -----------------------------------

nodes = pd.read_csv(ELEVATION_PATH)

print("========== ELEVATION STATISTICS ==========")

print(nodes["elevation"].describe())


# -----------------------------------
# STEP 3: Find suspicious values
# -----------------------------------

print("\n========== LOWEST ELEVATION VALUES ==========")

print(
    nodes[
        ["node_id", "latitude", "longitude", "elevation"]
    ]
    .sort_values("elevation")
    .head(20)
)


# -----------------------------------
# STEP 4: Check likely NoData values
# -----------------------------------

print("\n========== POSSIBLE INVALID VALUES ==========")

invalid_nodes = nodes[
    nodes["elevation"] < -100
]

print("Number of suspicious nodes:", len(invalid_nodes))

print(
    invalid_nodes[
        ["node_id", "latitude", "longitude", "elevation"]
    ].head(20)
)