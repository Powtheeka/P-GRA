import os
import requests
from datetime import date, timedelta

from dotenv import load_dotenv

load_dotenv()


api_key = os.getenv("OPENAQ_API_KEY")

if not api_key:
    print("API key not found.")
    exit()

headers = {
    "X-API-Key": api_key
}

sensors = {
    12235531: "PM2.5",
    12235530: "PM10"
}

start_date = "2025-03-01"
end_date = "2025-05-31"

all_dates = set()

for sensor_id, pollutant in sensors.items():

    print("\n" + "=" * 60)
    print(pollutant, "Sensor:", sensor_id)
    print("=" * 60)

    url = f"https://api.openaq.org/v3/sensors/{sensor_id}/days"

    params = {
        "date_from": start_date,
        "date_to": end_date,
        "limit": 100
    }

    response = requests.get(
        url,
        headers=headers,
        params=params
    )

    print("Status code:", response.status_code)

    if response.status_code != 200:
        print(response.text)
        continue

    data = response.json()
    records = data.get("results", [])

    print("Number of daily records:", len(records))

    dates = []

    for record in records:

        local_date = record["period"]["datetimeFrom"]["local"][:10]

        dates.append(local_date)
        all_dates.add(local_date)

    dates.sort()

    print("First date:", dates[0])
    print("Last date:", dates[-1])

    print("\nAvailable dates:")
    print(dates)

# Find missing dates
start = date.fromisoformat(start_date)
end = date.fromisoformat(end_date)

expected_dates = set()

current = start

while current <= end:
    expected_dates.add(current.isoformat())
    current += timedelta(days=1)

missing_dates = sorted(expected_dates - all_dates)

print("\n" + "=" * 60)
print("MISSING DATES")
print("=" * 60)

print("Number of missing dates:", len(missing_dates))

for d in missing_dates:
    print(d)