import pandas as pd

file_path = "data/raw/pollution/pollution_measurements.csv"

df = pd.read_csv(file_path)

print("=" * 60)
print("POLLUTION DATASET")
print("=" * 60)

print("\nShape:")
print(df.shape)

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nPM2.5 statistics:")
print(df["pm25"].describe())

print("\nPM10 statistics:")
print(df["pm10"].describe())

print("\nHighest PM2.5 values:")
print(
    df.nlargest(10, "pm25")[
        ["date", "pm25", "pm10"]
    ]
)

print("\nHighest PM10 values:")
print(
    df.nlargest(10, "pm10")[
        ["date", "pm25", "pm10"]
    ]
)