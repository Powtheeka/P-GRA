import pandas as pd

file_path = "data/raw/weather/weather_measurements.csv"

df = pd.read_csv(file_path)

print("=" * 60)
print("WEATHER DATASET INSPECTION")
print("=" * 60)

print("\nShape:")
print(df.shape)

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDate range:")
print(df["date"].min(), "to", df["date"].max())


# --------------------------------------------------
# Temperature statistics
# --------------------------------------------------

print("\nMean Temperature statistics:")
print(df["temperature_mean"].describe())

print("\nMaximum Temperature statistics:")
print(df["temperature_max"].describe())

print("\nMinimum Temperature statistics:")
print(df["temperature_min"].describe())


# --------------------------------------------------
# Precipitation statistics
# --------------------------------------------------

print("\nPrecipitation statistics:")
print(df["precipitation"].describe())

print("\nPrecipitation Hours statistics:")
print(df["precipitation_hours"].describe())


# --------------------------------------------------
# Wind statistics
# --------------------------------------------------

print("\nMaximum Wind Speed statistics:")
print(df["wind_speed_max"].describe())


# --------------------------------------------------
# Highest temperature days
# --------------------------------------------------

print("\nHighest temperature days:")
print(
    df.nlargest(
        10,
        "temperature_max"
    )[[
        "date",
        "temperature_mean",
        "temperature_max",
        "temperature_min",
        "precipitation",
        "wind_speed_max",
        "weather_code"
    ]]
)


# --------------------------------------------------
# Highest rainfall days
# --------------------------------------------------

print("\nHighest precipitation days:")
print(
    df.nlargest(
        10,
        "precipitation"
    )[[
        "date",
        "temperature_mean",
        "precipitation",
        "precipitation_hours",
        "wind_speed_max",
        "weather_code"
    ]]
)


# --------------------------------------------------
# Highest wind days
# --------------------------------------------------

print("\nHighest wind speed days:")
print(
    df.nlargest(
        10,
        "wind_speed_max"
    )[[
        "date",
        "temperature_mean",
        "precipitation",
        "wind_speed_max",
        "weather_code"
    ]]
)


# --------------------------------------------------
# Weather code distribution
# --------------------------------------------------

print("\nWeather code distribution:")
print(
    df["weather_code"]
    .value_counts()
    .sort_index()
)