import os
import pandas as pd


# -----------------------------------
# STEP 1: Find project folders
# -----------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(BASE_DIR, "data")

SLOPE_PATH = os.path.join(
    DATA_DIR,
    "processed",
    "edges_with_slope.csv"
)


# -----------------------------------
# STEP 2: Load slope data
# -----------------------------------

print("Loading slope data...")

edges = pd.read_csv(SLOPE_PATH)

print("Number of edges:", len(edges))


# -----------------------------------
# STEP 3: Check missing values
# -----------------------------------

print("\n========== MISSING VALUES ==========")

print(
    edges[
        [
            "source_elevation",
            "target_elevation",
            "slope_percent",
            "absolute_slope_percent"
        ]
    ].isnull().sum()
)


# -----------------------------------
# STEP 4: Slope statistics
# -----------------------------------

print("\n========== SLOPE STATISTICS ==========")

print(
    edges["slope_percent"].describe()
)


print("\n========== ABSOLUTE SLOPE STATISTICS ==========")

print(
    edges["absolute_slope_percent"].describe()
)


# -----------------------------------
# STEP 5: Find steepest edges
# -----------------------------------

print("\n========== TOP 10 STEEPEST EDGES ==========")

steepest_edges = edges.nlargest(
    10,
    "absolute_slope_percent"
)

print(
    steepest_edges[
        [
            "edge_id",
            "road_type",
            "length",
            "source_elevation",
            "target_elevation",
            "elevation_change",
            "slope_percent",
            "absolute_slope_percent"
        ]
    ]
)


# -----------------------------------
# STEP 6: Count flat edges
# -----------------------------------

flat_edges = edges[
    edges["slope_percent"] == 0
]

print("\n========== FLAT EDGES ==========")

print("Number of completely flat edges:", len(flat_edges))

print(
    "Percentage of flat edges:",
    round(len(flat_edges) / len(edges) * 100, 2),
    "%"
)