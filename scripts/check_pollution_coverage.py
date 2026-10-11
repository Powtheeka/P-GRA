import os
import requests
from dotenv import load_dotenv

load_dotenv()


api_key = os.getenv("OPENAQ_API_KEY")

if not api_key:
    print("API key not found.")
    exit()

headers = {
    "X-API-Key": api_key
}

sensor_ids = {
    12235531: "Velachery PM2.5",
    12235530: "Velachery PM10"
}

for sensor_id, name in sensor_ids.items():

    print("\n" + "=" * 60)
    print(name)
    print("Sensor ID:", sensor_id)
    print("=" * 60)

    url = f"https://api.openaq.org/v3/sensors/{sensor_id}"

    response = requests.get(
        url,
        headers=headers
    )

    print("Status code:", response.status_code)

    if response.status_code != 200:
        print(response.text)
        continue

    data = response.json()

    sensor = data["results"][0]

    print("Parameter:", sensor["parameter"]["displayName"])
    print("Unit:", sensor["parameter"]["units"])

    print(
        "First measurement:",
        sensor["datetimeFirst"]["local"]
    )

    print(
        "Last measurement:",
        sensor["datetimeLast"]["local"]
    )

    print(
        "Coverage:",
        sensor["coverage"]["percentComplete"],
        "%"
    )