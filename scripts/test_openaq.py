import os
from openaq import OpenAQ

api_key = os.getenv("OPENAQ_API_KEY")

if not api_key:
    print("API key not found.")
    exit()

print("API key found.")

client = OpenAQ(api_key=api_key)

station_ids = [2549, 5655]

for station_id in station_ids:

    print("\n" + "=" * 60)
    print("Station ID:", station_id)
    print("=" * 60)

    result = client.locations.get(station_id)

    station = result.results[0]

    print("Name:", station.name)
    print("Latitude:", station.coordinates.latitude)
    print("Longitude:", station.coordinates.longitude)

    print("\nSensors:")

    for sensor in station.sensors:
        print(
            "Sensor ID:", sensor.id,
            "| Parameter:", sensor.parameter.name,
            "| Unit:", sensor.parameter.units
        )

client.close()