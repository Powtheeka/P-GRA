import pandas as pd

file_path = "data/processed/edges_processed.csv"

df = pd.read_csv(file_path)

print("=" * 60)
print("TRAFFIC-RELATED ROAD DATA INSPECTION")
print("=" * 60)

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nRoad type distribution:")
print(
    df["road_type"]
    .value_counts()
)

# Check whether optional traffic-related columns
# exist in the processed dataset.

for column in ["lanes", "maxspeed", "highway", "name"]:

    if column in df.columns:

        print(f"\n{column} distribution:")
        print(df[column].value_counts().head(20))

        print(f"\nMissing {column}:")
        print(df[column].isnull().sum())