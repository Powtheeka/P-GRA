import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv


# ============================================================
# 1. Paths
# ============================================================

GRAPH_FILE = "data/processed/gnn/graph_data.pt"
MODEL_FILE = "outputs/gnn_best_model.pt"

EDGE_FILE = "data/processed/gnn/edges_normalized.csv"
USER_FILE = "data/processed/user_profiles.csv"
SCENARIO_FILE = "data/processed/route_scenarios.csv"

WEATHER_FILE = "data/processed/weather_processed.csv"
POLLUTION_FILE = "data/processed/pollution_processed.csv"

OUTPUT_FILE = "outputs/gnn_inference_predictions.csv"


# ============================================================
# 2. Model definition
#    Same architecture used during training
# ============================================================

class RouteGNN(nn.Module):

    def __init__(
        self,
        node_features=4,
        edge_features=5,
        user_features=7,
        environment_features=2,
        hidden_dim=64
    ):
        super().__init__()

        self.conv1 = GCNConv(node_features, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        combined_features = (
            hidden_dim +       # source node embedding
            hidden_dim +       # target node embedding
            edge_features +    # edge features
            user_features +    # user weights
            environment_features
        )

        self.fc1 = nn.Linear(combined_features, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        x,
        edge_index,
        source_indices,
        target_indices,
        edge_features,
        user_features,
        environment_features
    ):

        # ----------------------------------------
        # GNN layers
        # ----------------------------------------

        x = self.conv1(x, edge_index)
        x = torch.relu(x)

        x = self.conv2(x, edge_index)
        x = torch.relu(x)

        # ----------------------------------------
        # Get embeddings for each edge
        # ----------------------------------------

        source_embedding = x[source_indices]
        target_embedding = x[target_indices]

        # ----------------------------------------
        # Combine everything
        # ----------------------------------------

        combined = torch.cat(
            [
                source_embedding,
                target_embedding,
                edge_features,
                user_features,
                environment_features
            ],
            dim=1
        )

        # ----------------------------------------
        # Prediction head
        # ----------------------------------------

        out = self.fc1(combined)
        out = torch.relu(out)

        out = self.fc2(out)

     

        return out.squeeze(1)


# ============================================================
# 3. Load graph
# ============================================================

print("Loading graph...")

graph = torch.load(
    GRAPH_FILE,
    map_location="cpu",
    weights_only=False
)

x = graph.x.float()
edge_index = graph.edge_index.long()

print(f"Graph nodes: {x.shape[0]}")
print(f"Graph edges: {edge_index.shape[1]}")


# ============================================================
# 4. Load edge features
# ============================================================

print("\nLoading edges...")

edges = pd.read_csv(EDGE_FILE)

print(f"Edges dataframe: {edges.shape}")


# ============================================================
# 5. Load user profiles
# ============================================================

users = pd.read_csv(USER_FILE)

print(f"Users: {users.shape}")


# ============================================================
# 6. Load route scenarios
# ============================================================

scenarios = pd.read_csv(SCENARIO_FILE)

print(f"Scenarios: {scenarios.shape}")


# ============================================================
# 7. Select scenario and user
# ============================================================


# Usage:
# python scripts/run_gnn_inference.py U01 S0001

if len(sys.argv) < 3:
    raise ValueError(
        "Usage: python scripts/run_gnn_inference.py <USER_ID> <SCENARIO_ID>"
    )

user_id = sys.argv[1]
scenario_id = sys.argv[2]

# Find requested scenario
scenario = scenarios[
    scenarios["scenario_id"] == scenario_id
]

if len(scenario) != 1:
    raise ValueError(
        f"Could not uniquely find scenario {scenario_id}"
    )

scenario = scenario.iloc[0]

date = scenario["date"]

print("\nSelected scenario:")
print(scenario)

print(f"\nInference user: {user_id}")
print(f"Scenario ID: {scenario_id}")

OUTPUT_FILE = (
    f"outputs/gnn_inference_predictions_{user_id}_{scenario_id}.csv"
)


'''
# ============================================================
# 7. Select ONE scenario
# ============================================================

scenario = scenarios.iloc[0]

print("\nSelected scenario:")
print(scenario)


user_id = scenario["user_id"]
date = scenario["date"]
'''

# ============================================================
# 8. Find user profile
# ============================================================

user = users[
    users["user_id"] == user_id
]

if len(user) != 1:
    raise ValueError(
        f"Could not uniquely find user {user_id}"
    )

user = user.iloc[0]


# Seven preference weights
user_feature_columns = [
    "distance_weight",
    "terrain_weight",
    "traffic_weight",
    "safety_weight",
    "crowd_weight",
    "pollution_weight",
    "weather_weight"
]

user_features_np = user[
    user_feature_columns
].astype(float).values

print("\nUser:", user_id)

print("User preference weights:")
for name, value in zip(
    user_feature_columns,
    user_features_np
):
    print(f"{name}: {value:.4f}")


# ============================================================
# 9. Load environmental conditions
# ============================================================

weather = pd.read_csv(WEATHER_FILE)
pollution = pd.read_csv(POLLUTION_FILE)

weather_row = weather[
    weather["date"] == date
]

pollution_row = pollution[
    pollution["date"] == date
]

if len(weather_row) == 0:
    raise ValueError(
        f"No weather data found for {date}"
    )

if len(pollution_row) == 0:
    raise ValueError(
        f"No pollution data found for {date}"
    )


weather_row = weather_row.iloc[0]
pollution_row = pollution_row.iloc[0]


weather_score = float(
    weather_row["weather_discomfort_score"]
)

pollution_score = float(
    pollution_row["pollution_score"]
)


environment_features_np = np.array(
    [
        pollution_score,
        weather_score
    ],
    dtype=np.float32
)


print("\nEnvironment:")
print(f"Pollution score: {pollution_score:.4f}")
print(f"Weather score:   {weather_score:.4f}")


# ============================================================
# 10. Prepare edge features
# ============================================================

edge_feature_columns = [
    "length",
    "terrain_difficulty",
    "traffic_proxy",
    "safety_proxy",
    "crowd_density_proxy"
]

edge_features_np = edges[
    edge_feature_columns
].astype(float).values


# ============================================================
# 11. Convert source/target nodes to indices
# ============================================================

# graph_data.pt uses contiguous node indices.
#
# The normalized edge dataframe uses the original node IDs.
# In our graph preparation, node IDs were converted to
# contiguous indices.
#
# Therefore we create the mapping here.

nodes = pd.read_csv(
    "data/processed/gnn/nodes_normalized.csv"
)

node_id_to_index = {
    int(node_id): idx
    for idx, node_id in enumerate(
        nodes["node_id"]
    )
}


source_indices = []

target_indices = []

for _, row in edges.iterrows():

    source = int(row["source"])
    target = int(row["target"])

    if source not in node_id_to_index:
        raise ValueError(
            f"Source node {source} not found"
        )

    if target not in node_id_to_index:
        raise ValueError(
            f"Target node {target} not found"
        )

    source_indices.append(
        node_id_to_index[source]
    )

    target_indices.append(
        node_id_to_index[target]
    )


source_indices = torch.tensor(
    source_indices,
    dtype=torch.long
)

target_indices = torch.tensor(
    target_indices,
    dtype=torch.long
)


# ============================================================
# 12. Convert everything to tensors
# ============================================================

edge_features = torch.tensor(
    edge_features_np,
    dtype=torch.float32
)

user_features = torch.tensor(
    np.tile(
        user_features_np,
        (len(edges), 1)
    ),
    dtype=torch.float32
)

environment_features = torch.tensor(
    np.tile(
        environment_features_np,
        (len(edges), 1)
    ),
    dtype=torch.float32
)


# ============================================================
# 13. Load trained GNN
# ============================================================

print("\nLoading trained model...")

model = RouteGNN()

checkpoint = torch.load(
    MODEL_FILE,
    map_location="cpu",
    weights_only=False
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

else:

    model.load_state_dict(checkpoint)


model.eval()

print("Model loaded successfully.")


# ============================================================
# 14. GNN inference
# ============================================================

print("\nRunning GNN inference...")

with torch.no_grad():

    predictions = model(
        x=x,
        edge_index=edge_index,
        source_indices=source_indices,
        target_indices=target_indices,
        edge_features=edge_features,
        user_features=user_features,
        environment_features=environment_features
    )


predictions = predictions.numpy()


# ============================================================
# 15. Save predictions
# ============================================================

result = pd.DataFrame({
    "edge_id": edges["edge_id"].astype(int),
    "predicted_cost": predictions
})


os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

result.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# 16. Display results
# ============================================================

print("\nPrediction statistics:")

print(
    result["predicted_cost"].describe()
)

print("\nFirst 10 predictions:")

print(
    result.head(10).to_string(index=False)
)

print("\nSaved:")
print(OUTPUT_FILE)

print("\nGNN inference completed successfully.")