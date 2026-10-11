import pandas as pd
import os

# --------------------------------------------------
# 1. Load processed road edges
# --------------------------------------------------

input_file = "data/processed/edges_processed.csv"
output_file = "data/processed/edges_with_traffic.csv"

df = pd.read_csv(input_file)

print("=" * 60)
print("TRAFFIC FEATURE CREATION")
print("=" * 60)

print("\nInput shape:")
print(df.shape)


# --------------------------------------------------
# 2. Define traffic proxy based on road type
# --------------------------------------------------

traffic_mapping = {

    # Pedestrian / very low traffic
    "footway": 0.05,
    "path": 0.05,
    "steps": 0.05,
    "pedestrian": 0.05,

    # Very low vehicle traffic
    "track": 0.10,

    # Local roads
    "living_street": 0.20,
    "service": 0.25,
    "residential": 0.35,
    "unclassified": 0.40,

    # Moderate traffic
    "tertiary": 0.60,
    "tertiary_link": 0.65,

    # Higher traffic
    "secondary": 0.75,
    "secondary_link": 0.80,

    # Major roads
    "primary": 0.90,
    "primary_link": 0.95
}


# --------------------------------------------------
# 3. Assign traffic proxy
# --------------------------------------------------

df["traffic_proxy"] = df["road_type"].map(
    traffic_mapping
)


# --------------------------------------------------
# 4. Check unmapped road types
# --------------------------------------------------

unmapped = df[df["traffic_proxy"].isnull()]

print("\nUnmapped road types:")

if len(unmapped) == 0:
    print("None")
else:
    print(
        unmapped["road_type"]
        .value_counts()
    )


# --------------------------------------------------
# 5. Validate traffic values
# --------------------------------------------------

print("\nTraffic proxy statistics:")
print(
    df["traffic_proxy"].describe()
)


# --------------------------------------------------
# 6. Traffic distribution by road type
# --------------------------------------------------

print("\nTraffic proxy by road type:")

print(
    df.groupby("road_type")["traffic_proxy"]
      .first()
      .sort_values()
)


# --------------------------------------------------
# 7. Save processed dataset
# --------------------------------------------------

os.makedirs(
    os.path.dirname(output_file),
    exist_ok=True
)

df.to_csv(
    output_file,
    index=False
)


# --------------------------------------------------
# 8. Display sample
# --------------------------------------------------

print("\nSample records:")

print(
    df[
        [
            "edge_id",
            "source",
            "target",
            "road_type",
            "length",
            "traffic_proxy"
        ]
    ].head(10)
)

print("\nSaved to:")
print(output_file)

print("\nTraffic feature creation completed successfully!")