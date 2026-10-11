import os
import requests
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENAQ_API_KEY")

if not api_key:
    print("API key not found.")
    exit()

print("API key found.")

# PM sensors we identified
sensor_ids = [
    14320,       # IIT PM2.5
    12235531,    # Velachery PM2.5
    15136,       # Velachery PM2.5
    12235530,    # Velachery PM10
    1305376      # Velachery PM10
]

headers = {
    "X-API-Key": api_key
}

for sensor_id in sensor_ids:

    print("\n" + "=" * 60)
    print("Sensor ID:", sensor_id)
    print("=" * 60)

    # Correct OpenAQ v3 endpoint
    url = f"https://api.openaq.org/v3/sensors/{sensor_id}/measurements"

    params = {
        "limit": 5
    }

    response = requests.get(
        url,
        headers=headers,
        params=params
    )

    print("Status code:", response.status_code)

    if response.status_code != 200:
        print("Error:", response.text)
        continue

    data = response.json()

    measurements = data.get("results", [])

    print("Number of records:", len(measurements))

    for measurement in measurements:

        period = measurement.get("period", {})

        datetime_info = period.get("datetimeFrom", {})

        print(
            "Date:",
            datetime_info.get("local"),
            "| Value:",
            measurement.get("value"),
            "| Unit:",
            measurement.get("parameter", {}).get("units")
        )