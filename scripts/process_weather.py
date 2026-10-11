import pandas as pd
import os

# --------------------------------------------------
# 1. Load raw weather data
# --------------------------------------------------

input_file = "data/raw/weather/weather_measurements.csv"
output_file = "data/processed/weather_processed.csv"

df = pd.read_csv(input_file)

print("=" * 60)
print("WEATHER DATA PROCESSING")
print("=" * 60)

print("\nOriginal shape:")
print(df.shape)


# --------------------------------------------------
# 2. Normalize temperature
# --------------------------------------------------

temp_min = df["temperature_mean"].min()
temp_max = df["temperature_mean"].max()

df["temperature_normalized"] = (
    (df["temperature_mean"] - temp_min)
    / (temp_max - temp_min)
)


# --------------------------------------------------
# 3. Normalize precipitation
# --------------------------------------------------
# Rainfall is naturally skewed, so first use log1p.
#
# log1p(x) = log(1 + x)
#
# This reduces the effect of very large rainfall
# values while retaining the information.

df["precipitation_log"] = (
    __import__("numpy").log1p(df["precipitation"])
)

rain_min = df["precipitation_log"].min()
rain_max = df["precipitation_log"].max()

df["precipitation_normalized"] = (
    (df["precipitation_log"] - rain_min)
    / (rain_max - rain_min)
)


# --------------------------------------------------
# 4. Normalize precipitation hours
# --------------------------------------------------

df["precipitation_hours_normalized"] = (
    df["precipitation_hours"] / 24
)


# --------------------------------------------------
# 5. Normalize wind speed
# --------------------------------------------------

wind_min = df["wind_speed_max"].min()
wind_max = df["wind_speed_max"].max()

df["wind_normalized"] = (
    (df["wind_speed_max"] - wind_min)
    / (wind_max - wind_min)
)


# --------------------------------------------------
# 6. Create rain condition feature
# --------------------------------------------------
# WMO codes used in our dataset:
#
# 1, 2, 3  -> mainly clear/cloudy conditions
# 51,53,55 -> drizzle
# 61,63,65 -> rain
#
# We convert them into a simple rain severity score.
#
# 0 = no rain
# 0.5 = drizzle
# 1 = rain

def rain_severity(code):

    if code in [1, 2, 3]:
        return 0.0

    elif code in [51, 53, 55]:
        return 0.5

    elif code in [61, 63, 65]:
        return 1.0

    else:
        return 0.0


df["rain_severity"] = df["weather_code"].apply(
    rain_severity
)


# --------------------------------------------------
# 7. Create weather discomfort score
# --------------------------------------------------
#
# Higher score = less suitable conditions
# for walking/running.
#
# We give rainfall the highest importance.

df["weather_discomfort_score"] = (
    0.30 * df["temperature_normalized"]
    + 0.45 * df["precipitation_normalized"]
    + 0.10 * df["precipitation_hours_normalized"]
    + 0.10 * df["wind_normalized"]
    + 0.05 * df["rain_severity"]
)


# --------------------------------------------------
# 8. Create output directory
# --------------------------------------------------

os.makedirs(
    os.path.dirname(output_file),
    exist_ok=True
)


# --------------------------------------------------
# 9. Save processed dataset
# --------------------------------------------------

df.to_csv(
    output_file,
    index=False
)


# --------------------------------------------------
# 10. Display results
# --------------------------------------------------

print("\nProcessed shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nNormalized feature statistics:")
print(
    df[
        [
            "temperature_normalized",
            "precipitation_normalized",
            "precipitation_hours_normalized",
            "wind_normalized",
            "rain_severity"
        ]
    ].describe()
)

print("\nWeather discomfort score statistics:")
print(
    df["weather_discomfort_score"].describe()
)

print("\nHighest weather discomfort days:")
print(
    df.nlargest(
        10,
        "weather_discomfort_score"
    )[
        [
            "date",
            "temperature_mean",
            "precipitation",
            "precipitation_hours",
            "wind_speed_max",
            "weather_code",
            "weather_discomfort_score"
        ]
    ]
)

print("\nSaved to:")
print(output_file)

print("\nWeather processing completed successfully!")