import pandas as pd
import numpy as np

print("=" * 60)
print("EDGE FEATURE INTEGRATION")
print("=" * 60)

# ---------------------------------------------------------
# 1. Load processed feature files
# ---------------------------------------------------------

terrain = pd.read_csv(
    "data/processed/edges_with_terrain.csv"
)

traffic = pd.read_csv(
    "data/processed/edges_with_traffic.csv"
)

safety = pd.read_csv(
    "data/processed/edges_with_safety.csv"
)

crowd = pd.read_csv(
    "data/processed/edges_with_crowd.csv"
)

print("\nInput shapes:")
print("Terrain :", terrain.shape)
print("Traffic :", traffic.shape)
print("Safety  :", safety.shape)
print("Crowd   :", crowd.shape)


# ---------------------------------------------------------
# 2. Keep only required columns
# ---------------------------------------------------------

terrain = terrain[
    [
        "edge_id",
        "source",
        "target",
        "road_type",
        "length",
        "terrain_difficulty"
    ]
]

traffic = traffic[
    [
        "edge_id",
        "traffic_proxy"
    ]
]

safety = safety[
    [
        "edge_id",
        "safety_proxy"
    ]
]

crowd = crowd[
    [
        "edge_id",
        "crowd_raw",
        "crowd_density_proxy"
    ]
]


# ---------------------------------------------------------
# 3. Merge traffic
# ---------------------------------------------------------

final_edges = terrain.merge(
    traffic,
    on="edge_id",
    how="left",
    validate="one_to_one"
)


# ---------------------------------------------------------
# 4. Merge safety
# ---------------------------------------------------------

final_edges = final_edges.merge(
    safety,
    on="edge_id",
    how="left",
    validate="one_to_one"
)


# ---------------------------------------------------------
# 5. Merge crowd
# ---------------------------------------------------------

final_edges = final_edges.merge(
    crowd,
    on="edge_id",
    how="left",
    validate="one_to_one"
)


# ---------------------------------------------------------
# 6. Check number of edges
# ---------------------------------------------------------

print("\nFinal shape:")
print(final_edges.shape)

if len(final_edges) != 10490:
    raise ValueError(
        f"Expected 10490 edges, found {len(final_edges)}"
    )


# ---------------------------------------------------------
# 7. Check duplicate edge IDs
# ---------------------------------------------------------

duplicates = final_edges["edge_id"].duplicated().sum()

print("\nDuplicate edge IDs:", duplicates)

if duplicates > 0:
    raise ValueError("Duplicate edge IDs detected!")


# ---------------------------------------------------------
# 8. Check missing values
# ---------------------------------------------------------

print("\nMissing values:")

print(final_edges.isna().sum())


# ---------------------------------------------------------
# 9. Check feature ranges
# ---------------------------------------------------------

print("\nFeature ranges:")

features = [
    "length",
    "terrain_difficulty",
    "traffic_proxy",
    "safety_proxy",
    "crowd_density_proxy"
]

for feature in features:

    print(
        f"{feature:25s}",
        f"min={final_edges[feature].min():.4f}",
        f"max={final_edges[feature].max():.4f}"
    )


# ---------------------------------------------------------
# 10. Validate normalized features
# ---------------------------------------------------------

normalized_features = [
    "terrain_difficulty",
    "traffic_proxy",
    "safety_proxy",
    "crowd_density_proxy"
]

for feature in normalized_features:

    if (
        final_edges[feature].min() < 0
        or final_edges[feature].max() > 1
    ):
        raise ValueError(
            f"{feature} is outside the expected 0-1 range!"
        )


# ---------------------------------------------------------
# 11. Display summary
# ---------------------------------------------------------

print("\nFeature summary:")

print(
    final_edges[features].describe()
)


# ---------------------------------------------------------
# 12. Save final edge dataset
# ---------------------------------------------------------

output_path = (
    "data/processed/final_edges.csv"
)

final_edges.to_csv(
    output_path,
    index=False
)

print("\nSaved to:")
print(output_path)

print("\n" + "=" * 60)
print("EDGE FEATURE INTEGRATION COMPLETED SUCCESSFULLY")
print("=" * 60)