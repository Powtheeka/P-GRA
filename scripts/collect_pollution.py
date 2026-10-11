import os
import requests
import pandas as pd


from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENAQ_API_KEY")

if not api_key:
    print("API key not found.")
    exit()

headers = {
    "X-API-Key": api_key
}

# Selected Velachery sensors
sensors = {
    12235531: "pm25",
    12235530: "pm10"
}

start_date = "2025-03-01"
end_date = "2026-02-28"

dataframes = []


for sensor_id, pollutant in sensors.items():

    print("\n" + "=" * 60)
    print(pollutant.upper(), "Sensor:", sensor_id)
    print("=" * 60)

    url = f"https://api.openaq.org/v3/sensors/{sensor_id}/days"

    all_records = []
    page = 1

    while True:

        params = {
            "date_from": start_date,
            "date_to": end_date,
            "limit": 100,
            "page": page
        }

        response = requests.get(
            url,
            headers=headers,
            params=params
        )

        print("Page:", page, "| Status:", response.status_code)

        if response.status_code != 200:
            print(response.text)
            break

        data = response.json()

        records = data.get("results", [])

        if not records:
            break

        all_records.extend(records)

        print("Records collected so far:", len(all_records))

        # If fewer than 100 were returned,
        # we've reached the final page.
        if len(records) < 100:
            break

        page += 1


    # Convert records into rows

    rows = []

    for record in all_records:

        date_value = record["period"]["datetimeFrom"]["local"][:10]

        rows.append({
            "date": date_value,
            pollutant: record["value"]
        })

    df = pd.DataFrame(rows)

    dataframes.append(df)

    print("\nTotal", pollutant, "records:", len(df))


# --------------------------------------------------
# Combine PM2.5 and PM10
# --------------------------------------------------

pollution_df = dataframes[0]

for df in dataframes[1:]:

    pollution_df = pollution_df.merge(
        df,
        on="date",
        how="inner"
    )


# Sort by date

pollution_df = pollution_df.sort_values("date")


# Add station information

pollution_df["station"] = "Velachery Res. Area, Chennai - CPCB"

pollution_df["latitude"] = 13.0052189

pollution_df["longitude"] = 80.2398125


# Reorder columns

pollution_df = pollution_df[
    [
        "date",
        "station",
        "latitude",
        "longitude",
        "pm25",
        "pm10"
    ]
]


# Create output folder

os.makedirs(
    "data/raw/pollution",
    exist_ok=True
)


# Save dataset

output_file = (
    "data/raw/pollution/"
    "pollution_measurements.csv"
)

pollution_df.to_csv(
    output_file,
    index=False
)


# --------------------------------------------------
# Final summary
# --------------------------------------------------

print("\n" + "=" * 60)
print("FINAL POLLUTION DATASET")
print("=" * 60)

print(
    "Number of records:",
    len(pollution_df)
)

print(
    "First date:",
    pollution_df["date"].min()
)

print(
    "Last date:",
    pollution_df["date"].max()
)

print("\nMissing values:")

print(
    pollution_df.isnull().sum()
)

print("\nFirst 5 records:")

print(
    pollution_df.head()
)

print("\nLast 5 records:")

print(
    pollution_df.tail()
)

print("\nSaved to:")

print(output_file)