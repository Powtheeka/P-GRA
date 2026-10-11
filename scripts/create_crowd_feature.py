import osmnx as ox
import geopandas as gpd
import pandas as pd
import numpy as np

print("=" * 60)
print("CROWD DENSITY PROXY CREATION")
print("=" * 60)

# ---------------------------------------------------------
# 1. Load road network
# ---------------------------------------------------------

graph_path = "graphs/road_network.graphml"

G = ox.load_graphml(graph_path)

nodes, edges = ox.graph_to_gdfs(G)

print("\nRoad network:")
print("Nodes:", len(nodes))
print("Edges:", len(edges))

# Keep original edge order
edges = edges.reset_index(drop=True)


# ---------------------------------------------------------
# 2. Define study area
# ---------------------------------------------------------

bbox = (
    80.235,   # west
    12.965,   # south
    80.285,   # east
    13.025    # north
)


# ---------------------------------------------------------
# 3. Download relevant OSM POIs
# ---------------------------------------------------------

tags = {
    "amenity": [
        "restaurant",
        "cafe",
        "fast_food",
        "school",
        "college",
        "university",
        "hospital",
        "clinic",
        "marketplace",
        "bus_station",
        "parking"
    ],
    "shop": True,
    "leisure": [
        "park",
        "sports_centre",
        "stadium",
        "fitness_centre"
    ],
    "tourism": [
        "attraction",
        "museum"
    ],
    "public_transport": [
        "platform",
        "station",
        "stop_position"
    ]
}

print("\nDownloading OSM POIs...")

pois = ox.features_from_bbox(
    bbox=bbox,
    tags=tags
)

print("Total OSM features retrieved:", len(pois))


# ---------------------------------------------------------
# 4. Convert polygons to representative points
# ---------------------------------------------------------

pois = pois.copy()

pois["geometry"] = pois.geometry.representative_point()

pois = pois[pois.geometry.notna()]

print("Usable POIs:", len(pois))


# ---------------------------------------------------------
# 5. Assign crowd weights
# ---------------------------------------------------------

def get_crowd_weight(row):

    amenity = row.get("amenity")
    shop = row.get("shop")
    leisure = row.get("leisure")
    tourism = row.get("tourism")
    public_transport = row.get("public_transport")

    if public_transport in [
        "platform",
        "station",
        "stop_position"
    ]:
        return 1.5

    if amenity in [
        "school",
        "college",
        "university"
    ]:
        return 1.5

    if tourism in [
        "attraction",
        "museum"
    ]:
        return 1.5

    if amenity == "hospital":
        return 1.2

    if amenity in [
        "restaurant",
        "cafe",
        "fast_food",
        "marketplace"
    ]:
        return 1.0

    if amenity == "clinic":
        return 0.8

    if shop is not None:
        return 1.0

    if leisure in [
        "park",
        "sports_centre",
        "stadium",
        "fitness_centre"
    ]:
        return 0.8

    if amenity == "parking":
        return 0.5

    return 0.5


pois["crowd_weight"] = pois.apply(
    get_crowd_weight,
    axis=1
)

print("\nPOI weight statistics:")
print(pois["crowd_weight"].describe())


# ---------------------------------------------------------
# 6. Check coordinate systems
# ---------------------------------------------------------

print("\nCoordinate systems:")
print("Road network CRS:", edges.crs)
print("POI CRS:", pois.crs)


# ---------------------------------------------------------
# 7. Convert both datasets to metric CRS
# ---------------------------------------------------------

# Chennai study area
# EPSG:32644 = WGS84 / UTM zone 44N

edges_projected = edges.to_crs(epsg=32644)
pois_projected = pois.to_crs(epsg=32644)


print("\nProjected coordinate systems:")
print("Road network CRS:", edges_projected.crs)
print("POI CRS:", pois_projected.crs)


# ---------------------------------------------------------
# 8. Create edge midpoints
# ---------------------------------------------------------

edge_midpoints = edges_projected.geometry.interpolate(
    0.5,
    normalized=True
)

midpoints = gpd.GeoDataFrame(
    {
        "edge_id": range(len(edges_projected))
    },
    geometry=edge_midpoints,
    crs=edges_projected.crs
)


# ---------------------------------------------------------
# 9. Create 250 m buffers
# ---------------------------------------------------------

midpoints["geometry"] = midpoints.geometry.buffer(250)


# ---------------------------------------------------------
# 10. Spatial join
# ---------------------------------------------------------

print("\nCalculating nearby POIs...")

# Important:
# Buffers are the left dataframe.
# POIs are the right dataframe.
#
# This makes index_right refer to the POI index.

joined = gpd.sjoin(
    midpoints,
    pois_projected[["crowd_weight", "geometry"]],
    how="left",
    predicate="contains"
)

print("POI-edge matches:", joined["crowd_weight"].notna().sum())


# ---------------------------------------------------------
# 11. Calculate weighted crowd score
# ---------------------------------------------------------

crowd_scores = (
    joined
    .groupby("edge_id")["crowd_weight"]
    .sum()
)

midpoints["crowd_raw"] = (
    midpoints["edge_id"]
    .map(crowd_scores)
    .fillna(0)
)


# ---------------------------------------------------------
# 12. Normalize crowd score
# ---------------------------------------------------------

max_crowd = midpoints["crowd_raw"].max()

if max_crowd > 0:

    midpoints["crowd_density_proxy"] = (
        midpoints["crowd_raw"] / max_crowd
    )

else:

    midpoints["crowd_density_proxy"] = 0


# ---------------------------------------------------------
# 13. Merge with existing edge dataset
# ---------------------------------------------------------

edges_clean = pd.read_csv(
    "data/processed/edges_with_safety.csv"
)

edges_clean = edges_clean.reset_index(drop=True)

midpoints = midpoints.reset_index(drop=True)

# Safety check
if len(edges_clean) != len(midpoints):

    raise ValueError(
        "Edge count mismatch between safety dataset and crowd calculation."
    )

edges_clean["crowd_raw"] = midpoints["crowd_raw"]

edges_clean["crowd_density_proxy"] = (
    midpoints["crowd_density_proxy"]
)


# ---------------------------------------------------------
# 14. Validation
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("CROWD DENSITY RESULTS")
print("=" * 60)

print("\nOutput shape:")
print(edges_clean.shape)

print("\nMissing values:")

print(
    edges_clean[
        ["crowd_raw", "crowd_density_proxy"]
    ].isna().sum()
)


print("\nCrowd proxy statistics:")

print(
    edges_clean["crowd_density_proxy"].describe()
)


print("\nEdges with zero crowd proxy:")

print(
    (edges_clean["crowd_density_proxy"] == 0).sum()
)


print("\nHighest crowd-density edges:")

print(
    edges_clean
    .sort_values(
        "crowd_density_proxy",
        ascending=False
    )
    .head(10)[
        [
            "edge_id",
            "source",
            "target",
            "road_type",
            "length",
            "crowd_raw",
            "crowd_density_proxy"
        ]
    ]
)


print("\nLowest crowd-density edges:")

print(
    edges_clean
    .sort_values(
        "crowd_density_proxy"
    )
    .head(10)[
        [
            "edge_id",
            "source",
            "target",
            "road_type",
            "length",
            "crowd_raw",
            "crowd_density_proxy"
        ]
    ]
)


# ---------------------------------------------------------
# 15. Save
# ---------------------------------------------------------

output_path = (
    "data/processed/edges_with_crowd.csv"
)

edges_clean.to_csv(
    output_path,
    index=False
)

print("\nSaved to:")
print(output_path)

print("\nCrowd density feature creation completed successfully!")