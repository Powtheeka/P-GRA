import pandas as pd
import os

# --------------------------------------------------
# 1. Load traffic/road dataset
# --------------------------------------------------

input_file = "data/processed/edges_with_traffic.csv"
output_file = "data/processed/edges_with_safety.csv"

df = pd.read_csv(input_file)

print("=" * 60)
print("PEDESTRIAN SAFETY FEATURE CREATION")
print("=" * 60)

print("\nInput shape:")
print(df.shape)


# --------------------------------------------------
# 2. Define pedestrian safety proxy
# --------------------------------------------------

safety_mapping = {

    # Strongly pedestrian-oriented
    "footway": 0.95,
    "path": 0.95,
    "pedestrian": 0.95,
    "steps": 0.90,

    # Lower vehicle interaction
    "track": 0.75,
    "living_street": 0.70,
    "service": 0.60,

    # Mixed local roads
    "residential": 0.55,
    "unclassified": 0.50,

    # Higher-order roads
    "tertiary": 0.40,
    "tertiary_link": 0.35,
    "secondary": 0.30,
    "secondary_link": 0.25,

    # Major roads
    "primary": 0.15,
    "primary_link": 0.10
}


# --------------------------------------------------
# 3. Assign safety proxy
# --------------------------------------------------

df["safety_proxy"] = df["road_type"].map(
    safety_mapping
)


# --------------------------------------------------
# 4. Check for unmapped road types
# --------------------------------------------------

unmapped = df[df["safety_proxy"].isnull()]

print("\nUnmapped road types:")

if len(unmapped) == 0:
    print("None")
else:
    print(
        unmapped["road_type"].value_counts()
    )


# --------------------------------------------------
# 5. Validate
# --------------------------------------------------

print("\nSafety proxy statistics:")
print(
    df["safety_proxy"].describe()
)


# --------------------------------------------------
# 6. Safety distribution by road type
# --------------------------------------------------

print("\nSafety proxy by road type:")

print(
    df.groupby("road_type")["safety_proxy"]
      .agg(["count", "mean", "min", "max"])
      .sort_values("mean", ascending=False)
)


# --------------------------------------------------
# 7. Highest safety edges
# --------------------------------------------------

print("\nHighest safety edges:")

print(
    df.nlargest(
        10,
        "safety_proxy"
    )[
        [
            "edge_id",
            "source",
            "target",
            "road_type",
            "length",
            "traffic_proxy",
            "safety_proxy"
        ]
    ]
)


# --------------------------------------------------
# 8. Lowest safety edges
# --------------------------------------------------

print("\nLowest safety edges:")

print(
    df.nsmallest(
        10,
        "safety_proxy"
    )[
        [
            "edge_id",
            "source",
            "target",
            "road_type",
            "length",
            "traffic_proxy",
            "safety_proxy"
        ]
    ]
)


# --------------------------------------------------
# 9. Save
# --------------------------------------------------

os.makedirs(
    os.path.dirname(output_file),
    exist_ok=True
)

df.to_csv(
    output_file,
    index=False
)

print("\nSaved to:")
print(output_file)

print("\nSafety feature creation completed successfully!")