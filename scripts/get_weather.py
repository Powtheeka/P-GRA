import requests
import pandas as pd
import os

# --------------------------------------------------
# 1. Study area representative location
# --------------------------------------------------

LATITUDE = 13.005
LONGITUDE = 80.260

START_DATE = "2025-03-01"
END_DATE = "2026-02-28"

OUTPUT_FILE = "data/raw/weather/weather_measurements.csv"


# --------------------------------------------------
# 2. Open-Meteo Historical Weather API
# --------------------------------------------------

url = "https://archive-api.open-meteo.com/v1/archive"

params = {
    "latitude": LATITUDE,
    "longitude": LONGITUDE,
    "start_date": START_DATE,
    "end_date": END_DATE,

    # Daily weather variables
    "daily": ",".join([
        "temperature_2m_mean",
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "precipitation_hours",
        "wind_speed_10m_max",
        "weather_code"
    ]),

    # Chennai timezone
    "timezone": "Asia/Kolkata",

    # Units
    "temperature_unit": "celsius",
    "wind_speed_unit": "kmh",
    "precipitation_unit": "mm"
}


# --------------------------------------------------
# 3. Request data
# --------------------------------------------------

print("=" * 60)
print("WEATHER DATA COLLECTION")
print("=" * 60)

print("\nRequesting historical weather data...")

response = requests.get(url, params=params, timeout=60)

print("HTTP status:", response.status_code)

response.raise_for_status()

data = response.json()


# --------------------------------------------------
# 4. Extract daily data
# --------------------------------------------------

daily = data["daily"]

df = pd.DataFrame({
    "date": daily["time"],
    "temperature_mean": daily["temperature_2m_mean"],
    "temperature_max": daily["temperature_2m_max"],
    "temperature_min": daily["temperature_2m_min"],
    "precipitation": daily["precipitation_sum"],
    "precipitation_hours": daily["precipitation_hours"],
    "wind_speed_max": daily["wind_speed_10m_max"],
    "weather_code": daily["weather_code"]
})


# --------------------------------------------------
# 5. Add location information
# --------------------------------------------------

df["latitude"] = LATITUDE
df["longitude"] = LONGITUDE


# --------------------------------------------------
# 6. Reorder columns
# --------------------------------------------------

df = df[
    [
        "date",
        "latitude",
        "longitude",
        "temperature_mean",
        "temperature_max",
        "temperature_min",
        "precipitation",
        "precipitation_hours",
        "wind_speed_max",
        "weather_code"
    ]
]


# --------------------------------------------------
# 7. Create output directory
# --------------------------------------------------

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)


# --------------------------------------------------
# 8. Save dataset
# --------------------------------------------------

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# 9. Display results
# --------------------------------------------------

print("\nDataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nLast 5 rows:")
print(df.tail())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDate range:")
print(df["date"].min(), "to", df["date"].max())

print("\nSaved to:")
print(OUTPUT_FILE)

print("\nWeather data collection completed successfully!")