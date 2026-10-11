import pandas as pd

# --------------------------------------------------
# 1. Load raw pollution data
# --------------------------------------------------

input_file = "data/raw/pollution/pollution_measurements.csv"
output_file = "data/processed/pollution_processed.csv"

df = pd.read_csv(input_file)

print("=" * 60)
print("POLLUTION DATA PROCESSING")
print("=" * 60)

print("\nOriginal shape:")
print(df.shape)


# --------------------------------------------------
# 2. Calculate IQR-based PM10 outlier threshold
# --------------------------------------------------

Q1 = df["pm10"].quantile(0.25)
Q3 = df["pm10"].quantile(0.75)

IQR = Q3 - Q1

upper_bound = Q3 + 1.5 * IQR

print("\nPM10 Outlier Analysis")
print("-" * 40)
print(f"Q1: {Q1:.2f}")
print(f"Q3: {Q3:.2f}")
print(f"IQR: {IQR:.2f}")
print(f"Upper bound: {upper_bound:.2f}")


# --------------------------------------------------
# 3. Count extreme PM10 observations
# --------------------------------------------------

outlier_count = (df["pm10"] > upper_bound).sum()

print(f"PM10 values above upper bound: {outlier_count}")


# --------------------------------------------------
# 4. Create capped PM10
# --------------------------------------------------
# Keep original PM10 untouched.
# Only the processed version is capped.

df["pm10_capped"] = df["pm10"].clip(upper=upper_bound)


# --------------------------------------------------
# 5. Normalize PM2.5
# --------------------------------------------------

pm25_min = df["pm25"].min()
pm25_max = df["pm25"].max()

df["pm25_normalized"] = (
    (df["pm25"] - pm25_min)
    / (pm25_max - pm25_min)
)


# --------------------------------------------------
# 6. Normalize capped PM10
# --------------------------------------------------

pm10_min = df["pm10_capped"].min()
pm10_max = df["pm10_capped"].max()

df["pm10_normalized"] = (
    (df["pm10_capped"] - pm10_min)
    / (pm10_max - pm10_min)
)


# --------------------------------------------------
# 7. Create combined pollution score
# --------------------------------------------------
# PM2.5 is given slightly higher importance.

df["pollution_score"] = (
    0.6 * df["pm25_normalized"]
    + 0.4 * df["pm10_normalized"]
)


# --------------------------------------------------
# 8. Save processed dataset
# --------------------------------------------------

df.to_csv(output_file, index=False)


# --------------------------------------------------
# 9. Display results
# --------------------------------------------------

print("\nProcessed dataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nPollution score statistics:")
print(df["pollution_score"].describe())

print("\nHighest pollution scores:")
print(
    df.nlargest(
        10,
        "pollution_score"
    )[[
        "date",
        "pm25",
        "pm10",
        "pm10_capped",
        "pollution_score"
    ]]
)

print("\nSaved to:")
print(output_file)

print("\nProcessing completed successfully!")