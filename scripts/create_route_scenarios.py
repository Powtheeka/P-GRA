import pandas as pd
import networkx as nx
import random
import os


# ============================================================
# Configuration
# ============================================================

GRAPH_PATH = "graphs/road_network.graphml"
USER_PATH = "data/processed/user_profiles.csv"
WEATHER_PATH = "data/processed/weather_processed.csv"
POLLUTION_PATH = "data/processed/pollution_processed.csv"

OUTPUT_PATH = "data/processed/route_scenarios.csv"

NUM_SCENARIOS_PER_USER = 25

# Minimum and maximum network distance between
# start and destination, in metres.
MIN_ROUTE_DISTANCE = 1500
MAX_ROUTE_DISTANCE = 12000

RANDOM_SEED = 42

random.seed(RANDOM_SEED)


# ============================================================
# Load data
# ============================================================

print("Loading road network...")

G = nx.read_graphml(GRAPH_PATH)

print(f"Graph loaded: {G.number_of_nodes()} nodes, "
      f"{G.number_of_edges()} edges")


# --------------------------------------------------
# Convert GraphML edge lengths to numeric values
# --------------------------------------------------

for u, v, data in G.edges(data=True):

    if "length" in data:
        data["length"] = float(data["length"])

print("Edge length attributes converted to float.")


users = pd.read_csv(USER_PATH)

weather = pd.read_csv(WEATHER_PATH)
pollution = pd.read_csv(POLLUTION_PATH)


# ============================================================
# Prepare dates
# ============================================================

weather_dates = set(weather["date"].astype(str))
pollution_dates = set(pollution["date"].astype(str))

# Only use dates where both datasets have data
valid_dates = sorted(weather_dates.intersection(pollution_dates))

if len(valid_dates) == 0:
    raise ValueError("No common dates found between weather and pollution data.")

print(f"Common environmental dates available: {len(valid_dates)}")


# ============================================================
# Prepare graph nodes
# ============================================================

graph_nodes = list(G.nodes())

print(f"Available graph nodes: {len(graph_nodes)}")


# ============================================================
# Helper function
# ============================================================

def get_shortest_distance(start, destination):
    """
    Calculate shortest network distance between two nodes.

    Edge lengths are expected to be stored in the 'length'
    attribute.
    """

    try:
        distance = nx.shortest_path_length(
            G,
            source=start,
            target=destination,
            weight="length"
        )

        return float(distance)

    except nx.NetworkXNoPath:
        return None


# ============================================================
# Generate scenarios
# ============================================================

scenarios = []

scenario_number = 1


for _, user in users.iterrows():

    user_id = user["user_id"]

    print(f"\nGenerating scenarios for {user_id}...")

    generated = 0
    attempts = 0

    while generated < NUM_SCENARIOS_PER_USER:

        attempts += 1

        # Safety limit to avoid infinite loops
        if attempts > 10000:
            raise RuntimeError(
                f"Could not generate enough scenarios for {user_id}."
            )

        # ----------------------------------------------------
        # Select random start and destination
        # ----------------------------------------------------

        start_node = random.choice(graph_nodes)
        destination_node = random.choice(graph_nodes)

        if start_node == destination_node:
            continue

        # ----------------------------------------------------
        # Check network distance
        # ----------------------------------------------------

        distance = get_shortest_distance(
            start_node,
            destination_node
        )

        if distance is None:
            continue

        # Require a meaningful route length
        if distance < MIN_ROUTE_DISTANCE:
            continue

        if distance > MAX_ROUTE_DISTANCE:
            continue

        # ----------------------------------------------------
        # Select environmental date
        # ----------------------------------------------------

        date = random.choice(valid_dates)

        # ----------------------------------------------------
        # Store scenario
        # ----------------------------------------------------

        scenarios.append({
            "scenario_id": f"S{scenario_number:04d}",
            "user_id": user_id,
            "start_node": start_node,
            "destination_node": destination_node,
            "date": date
        })

        scenario_number += 1
        generated += 1

    print(f"Generated {generated} scenarios for {user_id}")


# ============================================================
# Create DataFrame
# ============================================================

scenarios_df = pd.DataFrame(scenarios)


# ============================================================
# Validation
# ============================================================

print("\n==============================")
print("SCENARIO VALIDATION")
print("==============================")

print("Shape:", scenarios_df.shape)

print(
    "Unique scenarios:",
    scenarios_df["scenario_id"].nunique()
)

print(
    "Unique users:",
    scenarios_df["user_id"].nunique()
)

print(
    "Unique dates:",
    scenarios_df["date"].nunique()
)

print(
    "Missing values:",
    scenarios_df.isnull().sum().sum()
)

print(
    "Duplicate scenarios:",
    scenarios_df.duplicated().sum()
)


# ============================================================
# User distribution
# ============================================================

print("\nScenarios per user:")
print(
    scenarios_df["user_id"]
    .value_counts()
    .sort_index()
)


# ============================================================
# Save
# ============================================================

os.makedirs(
    os.path.dirname(OUTPUT_PATH),
    exist_ok=True
)

scenarios_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n==============================")
print("DONE")
print("==============================")

print(f"Saved to: {OUTPUT_PATH}")