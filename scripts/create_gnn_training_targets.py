import pandas as pd
import networkx as nx
import numpy as np
import random
import os


# ============================================================
# Configuration
# ============================================================

GRAPH_PATH = "graphs/road_network.graphml"

EDGE_PATH = "data/processed/final_edges.csv"
SCENARIO_PATH = "data/processed/route_scenarios.csv"
USER_PATH = "data/processed/user_profiles.csv"

WEATHER_PATH = "data/processed/weather_processed.csv"
POLLUTION_PATH = "data/processed/pollution_processed.csv"

OUTPUT_PATH = "data/processed/gnn_training_targets.csv"

# Number of additional random edges per scenario
RANDOM_EDGES_PER_SCENARIO = 400

RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ============================================================
# Load data
# ============================================================

print("Loading graph...")

G = nx.read_graphml(GRAPH_PATH)

print(
    f"Graph loaded: {G.number_of_nodes()} nodes, "
    f"{G.number_of_edges()} edges"
)


# ------------------------------------------------------------
# Convert graph edge lengths to float
# ------------------------------------------------------------

for u, v, data in G.edges(data=True):

    if "length" in data:
        data["length"] = float(data["length"])


print("Graph edge lengths converted to float.")


# ============================================================
# Load CSV datasets
# ============================================================

print("\nLoading datasets...")

edges = pd.read_csv(EDGE_PATH)
scenarios = pd.read_csv(SCENARIO_PATH)
users = pd.read_csv(USER_PATH)

weather = pd.read_csv(WEATHER_PATH)
pollution = pd.read_csv(POLLUTION_PATH)


print("Edges:", edges.shape)
print("Scenarios:", scenarios.shape)
print("Users:", users.shape)
print("Weather:", weather.shape)
print("Pollution:", pollution.shape)


# ============================================================
# Normalize node ID types
# ============================================================

edges["source"] = edges["source"].astype(str)
edges["target"] = edges["target"].astype(str)

scenarios["start_node"] = scenarios["start_node"].astype(str)
scenarios["destination_node"] = scenarios["destination_node"].astype(str)

# GraphML node IDs are normally strings
graph_nodes = set(str(node) for node in G.nodes())


# ============================================================
# Prepare environmental datasets
# ============================================================

weather["date"] = weather["date"].astype(str)
pollution["date"] = pollution["date"].astype(str)

# Only keep the columns required later
weather_lookup = weather[
    [
        "date",
        "weather_discomfort_score"
    ]
].drop_duplicates("date")

pollution_lookup = pollution[
    [
        "date",
        "pollution_score"
    ]
].drop_duplicates("date")


# ============================================================
# Merge environmental conditions into scenarios
# ============================================================

scenarios["date"] = scenarios["date"].astype(str)

scenarios = scenarios.merge(
    weather_lookup,
    on="date",
    how="left"
)

scenarios = scenarios.merge(
    pollution_lookup,
    on="date",
    how="left"
)


# Validate environmental data

if scenarios["weather_discomfort_score"].isna().any():
    raise ValueError(
        "Some scenarios do not have weather data."
    )

if scenarios["pollution_score"].isna().any():
    raise ValueError(
        "Some scenarios do not have pollution data."
    )


print("\nEnvironmental conditions successfully attached to scenarios.")


# ============================================================
# Prepare user preferences
# ============================================================

weight_columns = [
    "distance_weight",
    "terrain_weight",
    "traffic_weight",
    "safety_weight",
    "crowd_weight",
    "pollution_weight",
    "weather_weight"
]

user_columns = [
    "user_id"
] + weight_columns

scenarios = scenarios.merge(
    users[user_columns],
    on="user_id",
    how="left"
)


# Validate user information

if scenarios[weight_columns].isna().any().any():
    raise ValueError(
        "Some scenarios do not have user preference weights."
    )


# ============================================================
# Normalize edge length
# ============================================================

edges["length"] = pd.to_numeric(
    edges["length"],
    errors="coerce"
)

if edges["length"].isna().any():
    raise ValueError(
        "Some edge lengths are invalid."
    )


# Min-Max normalization of edge length

length_min = edges["length"].min()
length_max = edges["length"].max()

edges["distance_normalized"] = (
    (edges["length"] - length_min)
    / (length_max - length_min)
)


# ============================================================
# Create edge lookup
# ============================================================

# Map (source, target) -> edge IDs
#
# This is useful because the GraphML graph may contain
# multiple edges between the same pair of nodes.

edge_pair_lookup = {}

for _, row in edges.iterrows():

    pair = (
        str(row["source"]),
        str(row["target"])
    )

    if pair not in edge_pair_lookup:
        edge_pair_lookup[pair] = []

    edge_pair_lookup[pair].append(
        row["edge_id"]
    )


# ============================================================
# Find conventional shortest path for a scenario
# ============================================================

def get_shortest_path_edges(start, destination):

    start = str(start)
    destination = str(destination)

    try:

        path = nx.shortest_path(
            G,
            source=start,
            target=destination,
            weight="length"
        )

    except nx.NetworkXNoPath:
        return set()

    except nx.NodeNotFound:
        return set()

    path_edges = set()

    for i in range(len(path) - 1):

        source = str(path[i])
        target = str(path[i + 1])

        pair = (source, target)

        if pair in edge_pair_lookup:

            # If multiple OSM edges exist between the same
            # nodes, include all corresponding edge IDs.
            for edge_id in edge_pair_lookup[pair]:
                path_edges.add(edge_id)

    return path_edges


# ============================================================
# Prepare edge feature columns
# ============================================================

required_edge_columns = [
    "edge_id",
    "source",
    "target",
    "road_type",
    "length",
    "distance_normalized",
    "terrain_difficulty",
    "traffic_proxy",
    "safety_proxy",
    "crowd_density_proxy"
]

missing_columns = [
    col for col in required_edge_columns
    if col not in edges.columns
]

if missing_columns:

    raise ValueError(
        f"Missing edge columns: {missing_columns}"
    )


# ============================================================
# Generate training targets
# ============================================================

all_targets = []

all_edge_ids = edges["edge_id"].tolist()

print("\nGenerating training targets...")


for scenario_index, scenario in scenarios.iterrows():

    scenario_id = scenario["scenario_id"]
    user_id = scenario["user_id"]

    start_node = str(
        scenario["start_node"]
    )

    destination_node = str(
        scenario["destination_node"]
    )

    date = scenario["date"]

    print(
        f"\rProcessing scenario "
        f"{scenario_index + 1}/{len(scenarios)}",
        end=""
    )

    # --------------------------------------------------------
    # 1. Get shortest-path edges
    # --------------------------------------------------------

    shortest_path_edges = get_shortest_path_edges(
        start_node,
        destination_node
    )

    # --------------------------------------------------------
    # 2. Select additional random edges
    # --------------------------------------------------------

    remaining_edges = [
        edge_id
        for edge_id in all_edge_ids
        if edge_id not in shortest_path_edges
    ]

    sample_size = min(
        RANDOM_EDGES_PER_SCENARIO,
        len(remaining_edges)
    )

    random_edges = random.sample(
        remaining_edges,
        sample_size
    )

    selected_edge_ids = (
        list(shortest_path_edges)
        + random_edges
    )

    # --------------------------------------------------------
    # 3. Extract edge information
    # --------------------------------------------------------

    selected_edges = edges[
        edges["edge_id"].isin(selected_edge_ids)
    ].copy()

    # --------------------------------------------------------
    # 4. Add scenario information
    # --------------------------------------------------------

    selected_edges["scenario_id"] = scenario_id
    selected_edges["user_id"] = user_id
    selected_edges["date"] = date

    # --------------------------------------------------------
    # 5. Add environmental conditions
    # --------------------------------------------------------

    selected_edges["pollution_score"] = (
        scenario["pollution_score"]
    )

    selected_edges["weather_discomfort_score"] = (
        scenario["weather_discomfort_score"]
    )

    # --------------------------------------------------------
    # 6. Add user preference weights
    # --------------------------------------------------------

    for weight in weight_columns:

        selected_edges[weight] = scenario[weight]

    # --------------------------------------------------------
    # 7. Convert safety into a cost
    # --------------------------------------------------------

    selected_edges["safety_cost"] = (
        1.0 - selected_edges["safety_proxy"]
    )

    # --------------------------------------------------------
    # 8. Calculate personalized edge cost
    # --------------------------------------------------------

    selected_edges["personalized_edge_cost"] = (

        selected_edges["distance_normalized"]
        * selected_edges["distance_weight"]

        +

        selected_edges["terrain_difficulty"]
        * selected_edges["terrain_weight"]

        +

        selected_edges["traffic_proxy"]
        * selected_edges["traffic_weight"]

        +

        selected_edges["safety_cost"]
        * selected_edges["safety_weight"]

        +

        selected_edges["crowd_density_proxy"]
        * selected_edges["crowd_weight"]

        +

        selected_edges["pollution_score"]
        * selected_edges["pollution_weight"]

        +

        selected_edges["weather_discomfort_score"]
        * selected_edges["weather_weight"]
    )

    # --------------------------------------------------------
    # 9. Mark whether edge belongs to conventional
    #    shortest path
    # --------------------------------------------------------

    selected_edges["on_shortest_path"] = (
        selected_edges["edge_id"]
        .isin(shortest_path_edges)
        .astype(int)
    )

    # --------------------------------------------------------
    # Store
    # --------------------------------------------------------

    all_targets.append(selected_edges)


print("\n")


# ============================================================
# Combine all scenarios
# ============================================================

targets = pd.concat(
    all_targets,
    ignore_index=True
)


# ============================================================
# Select final columns
# ============================================================

final_columns = [

    # Scenario information
    "scenario_id",
    "user_id",
    "date",

    # Graph information
    "edge_id",
    "source",
    "target",
    "road_type",

    # Physical edge information
    "length",
    "distance_normalized",

    # Road characteristics
    "terrain_difficulty",
    "traffic_proxy",
    "safety_proxy",
    "safety_cost",
    "crowd_density_proxy",

    # Environment
    "pollution_score",
    "weather_discomfort_score",

    # User preferences
    "distance_weight",
    "terrain_weight",
    "traffic_weight",
    "safety_weight",
    "crowd_weight",
    "pollution_weight",
    "weather_weight",

    # Training target
    "personalized_edge_cost",

    # Useful information for analysis
    "on_shortest_path"
]


targets = targets[final_columns]


# ============================================================
# Validation
# ============================================================

print("==============================")
print("TRAINING TARGET VALIDATION")
print("==============================")

print("Shape:", targets.shape)

print(
    "Unique scenarios:",
    targets["scenario_id"].nunique()
)

print(
    "Unique users:",
    targets["user_id"].nunique()
)

print(
    "Missing values:",
    targets.isna().sum().sum()
)

print(
    "Duplicate rows:",
    targets.duplicated(
        subset=["scenario_id", "edge_id"]
    ).sum()
)


# ------------------------------------------------------------
# Weight validation
# ------------------------------------------------------------

targets["weight_sum"] = (
    targets[weight_columns].sum(axis=1)
)

print(
    "Maximum weight-sum error:",
    abs(targets["weight_sum"] - 1.0).max()
)

targets.drop(
    columns=["weight_sum"],
    inplace=True
)


# ------------------------------------------------------------
# Target statistics
# ------------------------------------------------------------

print("\nPersonalized edge cost statistics:")

print(
    targets["personalized_edge_cost"].describe()
)


# ------------------------------------------------------------
# Shortest path statistics
# ------------------------------------------------------------

shortest_path_count = (
    targets["on_shortest_path"].sum()
)

print(
    "\nEdges belonging to conventional shortest paths:",
    shortest_path_count
)


# ============================================================
# Save
# ============================================================

os.makedirs(
    os.path.dirname(OUTPUT_PATH),
    exist_ok=True
)

targets.to_csv(
    OUTPUT_PATH,
    index=False
)


print("\n==============================")
print("DONE")
print("==============================")

print(
    f"Saved to: {OUTPUT_PATH}"
)