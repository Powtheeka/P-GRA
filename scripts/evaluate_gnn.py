import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GCNConv


# ============================================================
# CONFIGURATION
# ============================================================

GRAPH_PATH = "data/processed/gnn/graph_data.pt"
TEST_PATH = "data/processed/gnn/test_targets.csv"
MODEL_PATH = "outputs/gnn_best_model.pt"

OUTPUT_PATH = "outputs/gnn_test_predictions.csv"

HIDDEN_DIM = 64


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("DEVICE")
print("=" * 60)

print(device)


# ============================================================
# LOAD GRAPH
# ============================================================

print("\n" + "=" * 60)
print("LOADING GRAPH")
print("=" * 60)

graph = torch.load(
    GRAPH_PATH,
    weights_only=False
)

x = graph.x.to(device)
edge_index = graph.edge_index.to(device)

print(graph)


# ============================================================
# LOAD TEST DATA
# ============================================================

print("\n" + "=" * 60)
print("LOADING TEST DATA")
print("=" * 60)

test_df = pd.read_csv(TEST_PATH)

print("Test rows:", len(test_df))
print(
    "Test scenarios:",
    test_df["scenario_id"].nunique()
)


# ============================================================
# NODE INDEX MAPPING
# ============================================================

nodes_df = pd.read_csv(
    "data/processed/gnn/nodes_normalized.csv"
)

node_ids = nodes_df["node_id"].tolist()

node_to_idx = {
    node_id: idx
    for idx, node_id in enumerate(node_ids)
}


# ============================================================
# MODEL
# ============================================================

class RouteGNN(nn.Module):

    def __init__(
        self,
        node_input_dim,
        edge_input_dim,
        hidden_dim
    ):

        super().__init__()

        self.conv1 = GCNConv(
            node_input_dim,
            hidden_dim
        )

        self.conv2 = GCNConv(
            hidden_dim,
            hidden_dim
        )

        prediction_input_dim = (
            hidden_dim
            + hidden_dim
            + edge_input_dim
            + 7
            + 2
        )

        self.fc1 = nn.Linear(
            prediction_input_dim,
            64
        )

        self.fc2 = nn.Linear(
            64,
            1
        )

    def get_node_embeddings(
        self,
        x,
        edge_index
    ):

        x = self.conv1(
            x,
            edge_index
        )

        x = F.relu(x)

        x = self.conv2(
            x,
            edge_index
        )

        x = F.relu(x)

        return x

    def predict_edge_cost(
        self,
        source_embeddings,
        target_embeddings,
        edge_features,
        user_features,
        environment_features
    ):

        combined = torch.cat(
            [
                source_embeddings,
                target_embeddings,
                edge_features,
                user_features,
                environment_features
            ],
            dim=1
        )

        x = self.fc1(combined)

        x = F.relu(x)

        x = self.fc2(x)

        

        return x.squeeze(1)


# ============================================================
# LOAD BEST MODEL
# ============================================================

print("\n" + "=" * 60)
print("LOADING BEST MODEL")
print("=" * 60)

model = RouteGNN(
    node_input_dim=4,
    edge_input_dim=5,
    hidden_dim=HIDDEN_DIM
).to(device)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print(
    "Best validation loss:",
    checkpoint["best_val_loss"]
)


# ============================================================
# PREPARE TEST DATA
# ============================================================

source_indices = []
target_indices = []

edge_features = []
user_features = []
environment_features = []

actual_values = []

valid_rows = []


for idx, row in test_df.iterrows():

    source_id = row["source"]
    target_id = row["target"]

    if source_id not in node_to_idx:
        continue

    if target_id not in node_to_idx:
        continue

    source_indices.append(
        node_to_idx[source_id]
    )

    target_indices.append(
        node_to_idx[target_id]
    )

    # --------------------------------------------------------
    # EDGE FEATURES
    # --------------------------------------------------------

    edge_features.append(
        [
            row["length"],
            row["terrain_difficulty"],
            row["traffic_proxy"],
            row["safety_proxy"],
            row["crowd_density_proxy"]
        ]
    )

    # --------------------------------------------------------
    # USER FEATURES
    # --------------------------------------------------------

    user_features.append(
        [
            row["distance_weight"],
            row["terrain_weight"],
            row["traffic_weight"],
            row["safety_weight"],
            row["crowd_weight"],
            row["pollution_weight"],
            row["weather_weight"]
        ]
    )

    # --------------------------------------------------------
    # ENVIRONMENT FEATURES
    # --------------------------------------------------------

    environment_features.append(
        [
            row["pollution_score"],
            row["weather_discomfort_score"]
        ]
    )

    # --------------------------------------------------------
    # ACTUAL TARGET
    # --------------------------------------------------------

    actual_values.append(
        row["personalized_edge_cost"]
    )

    valid_rows.append(idx)


# ============================================================
# CONVERT TO TENSORS
# ============================================================

source_indices = torch.tensor(
    source_indices,
    dtype=torch.long,
    device=device
)

target_indices = torch.tensor(
    target_indices,
    dtype=torch.long,
    device=device
)

edge_features = torch.tensor(
    np.array(edge_features),
    dtype=torch.float32,
    device=device
)

user_features = torch.tensor(
    np.array(user_features),
    dtype=torch.float32,
    device=device
)

environment_features = torch.tensor(
    np.array(environment_features),
    dtype=torch.float32,
    device=device
)

actual = torch.tensor(
    actual_values,
    dtype=torch.float32,
    device=device
)


# ============================================================
# PREDICTION
# ============================================================

print("\n" + "=" * 60)
print("GENERATING TEST PREDICTIONS")
print("=" * 60)

with torch.no_grad():

    embeddings = model.get_node_embeddings(
        x,
        edge_index
    )

    source_embeddings = embeddings[
        source_indices
    ]

    target_embeddings = embeddings[
        target_indices
    ]

    predictions = model.predict_edge_cost(
        source_embeddings,
        target_embeddings,
        edge_features,
        user_features,
        environment_features
    )


# ============================================================
# METRICS
# ============================================================

actual_np = actual.cpu().numpy()
pred_np = predictions.cpu().numpy()


# MAE
mae = np.mean(
    np.abs(actual_np - pred_np)
)


# RMSE
rmse = np.sqrt(
    np.mean(
        (actual_np - pred_np) ** 2
    )
)


# R²
ss_res = np.sum(
    (actual_np - pred_np) ** 2
)

ss_tot = np.sum(
    (actual_np - np.mean(actual_np)) ** 2
)

r2 = 1 - (
    ss_res / ss_tot
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 60)
print("TEST RESULTS")
print("=" * 60)

print(f"Test samples : {len(actual_np)}")
print(f"MAE          : {mae:.6f}")
print(f"RMSE         : {rmse:.6f}")
print(f"R²           : {r2:.6f}")


# ============================================================
# SAVE PREDICTIONS
# ============================================================

results_df = test_df.iloc[
    valid_rows
].copy()

results_df[
    "predicted_personalized_edge_cost"
] = pred_np

results_df[
    "prediction_error"
] = (
    pred_np - actual_np
)

results_df[
    "absolute_error"
] = np.abs(
    pred_np - actual_np
)


os.makedirs(
    "outputs",
    exist_ok=True
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# ERROR STATISTICS
# ============================================================

print("\n" + "=" * 60)
print("ERROR STATISTICS")
print("=" * 60)

print(
    f"Mean absolute error : "
    f"{results_df['absolute_error'].mean():.6f}"
)

print(
    f"Maximum absolute error : "
    f"{results_df['absolute_error'].max():.6f}"
)

print(
    f"Median absolute error : "
    f"{results_df['absolute_error'].median():.6f}"
)


# ============================================================
# SAMPLE PREDICTIONS
# ============================================================

print("\n" + "=" * 60)
print("SAMPLE PREDICTIONS")
print("=" * 60)

print(
    results_df[
        [
            "scenario_id",
            "source",
            "target",
            "personalized_edge_cost",
            "predicted_personalized_edge_cost",
            "absolute_error"
        ]
    ].head(10).to_string(index=False)
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 60)
print("EVALUATION COMPLETE")
print("=" * 60)

print(
    "Predictions saved to:"
)

print(OUTPUT_PATH)