import os
import pandas as pd
import numpy as np


# -----------------------------------
# STEP 1: Find project folders
# -----------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(BASE_DIR, "data")

INPUT_PATH = os.path.join(
    DATA_DIR,
    "processed",
    "nodes_with_elevation.csv"
)

OUTPUT_PATH = os.path.join(
    DATA_DIR,
    "processed",
    "nodes_with_clean_elevation.csv"
)


# -----------------------------------
# STEP 2: Load node data
# -----------------------------------

print("Loading node elevation data...")

nodes = pd.read_csv(INPUT_PATH)

print("Total nodes:", len(nodes))


# -----------------------------------
# STEP 3: Replace invalid elevation
# -----------------------------------

INVALID_VALUE = -32768

nodes["elevation"] = nodes["elevation"].replace(
    INVALID_VALUE,
    np.nan
)

print(
    "Invalid elevation values found:",
    nodes["elevation"].isna().sum()
)


# -----------------------------------
# STEP 4: Fill missing values
# -----------------------------------

# Since only a few values are missing,
# use the median elevation of valid nodes

median_elevation = nodes["elevation"].median()

nodes["elevation"] = nodes["elevation"].fillna(
    median_elevation
)


# -----------------------------------
# STEP 5: Save cleaned dataset
# -----------------------------------

nodes.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nCleaning completed!")

print("Median elevation used:", median_elevation)

print("Remaining missing values:")
print(nodes["elevation"].isna().sum())

print("\nCleaned elevation statistics:")
print(nodes["elevation"].describe())

print("\nOutput saved to:")
print(OUTPUT_PATH)