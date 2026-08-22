import os
import pandas as pd
import rasterio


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
    "nodes_processed.csv"
)

ELEVATION_PATH = os.path.join(
    DATA_DIR,
    "raw",
    "elevation",
    "output_SRTMGL1.tif"
)

OUTPUT_PATH = os.path.join(
    DATA_DIR,
    "processed",
    "nodes_with_elevation.csv"
)


# -----------------------------------
# STEP 2: Load nodes
# -----------------------------------

print("Loading nodes...")

nodes = pd.read_csv(NODES_PATH)

print("Number of nodes:", len(nodes))


# -----------------------------------
# STEP 3: Open elevation raster
# -----------------------------------

print("Opening elevation dataset...")

with rasterio.open(ELEVATION_PATH) as src:

    elevations = []

    for _, row in nodes.iterrows():

        longitude = row["longitude"]
        latitude = row["latitude"]

        # Get elevation at this geographic location
        elevation = next(
            src.sample([(longitude, latitude)])
        )[0]

        elevations.append(elevation)


# -----------------------------------
# STEP 4: Add elevation column
# -----------------------------------

nodes["elevation"] = elevations


# -----------------------------------
# STEP 5: Save result
# -----------------------------------

nodes.to_csv(OUTPUT_PATH, index=False)

print("\nElevation extraction completed!")
print("Output saved to:")
print(OUTPUT_PATH)

print("\nSample data:")
print(
    nodes[
        ["node_id", "latitude", "longitude", "elevation"]
    ].head()
)