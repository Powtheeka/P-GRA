import pandas as pd

file_path = "data/processed/edges_with_traffic.csv"

df = pd.read_csv(file_path)

print("=" * 60)
print("TRAFFIC FEATURE INSPECTION")
print("=" * 60)

print("\nShape:")
print(df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nTraffic proxy statistics:")
print(df["traffic_proxy"].describe())

print("\nTraffic proxy distribution:")
print(df["traffic_proxy"].value_counts().sort_index())

print("\nTraffic proxy by road type:")

print(
    df.groupby("road_type")["traffic_proxy"]
      .agg(["count", "mean", "min", "max"])
      .sort_values("mean")
)

print("\nHighest traffic edges:")

print(
    df.nlargest(
        10,
        "traffic_proxy"
    )[
        [
            "edge_id",
            "source",
            "target",
            "road_type",
            "length",
            "traffic_proxy"
        ]
    ]
)