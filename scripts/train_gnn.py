import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.nn import GCNConv


# ============================================================
# CONFIGURATION
# ============================================================

GRAPH_PATH = "data/processed/gnn/graph_data.pt"

TRAIN_PATH = "data/processed/gnn/train_targets.csv"
VAL_PATH = "data/processed/gnn/val_targets.csv"

MODEL_PATH = "outputs/gnn_best_model.pt"

HIDDEN_DIM = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5

MAX_EPOCHS = 200
PATIENCE = 20

SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

graph = torch.load(GRAPH_PATH, weights_only=False)

print(graph)

print("Node features :", graph.x.shape)
print("Edge index    :", graph.edge_index.shape)
print("Edge features :", graph.edge_attr.shape)


# ============================================================
# LOAD TARGET DATA
# ============================================================

print("\n" + "=" * 60)
print("LOADING TRAINING DATA")
print("=" * 60)

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)

print("Training rows   :", len(train_df))
print("Validation rows :", len(val_df))

print("Training scenarios   :", train_df["scenario_id"].nunique())
print("Validation scenarios :", val_df["scenario_id"].nunique())


# ============================================================
# REQUIRED COLUMNS
# ============================================================

required_columns = [
    "scenario_id",
    "user_id",
    "date",
    "source",
    "target",
    "personalized_edge_cost"
]

for column in required_columns:

    if column not in train_df.columns:
        raise ValueError(f"Missing column in training data: {column}")

    if column not in val_df.columns:
        raise ValueError(f"Missing column in validation data: {column}")


# ============================================================
# MAP OSM NODE IDs TO GRAPH INDICES
# ============================================================

print("\n" + "=" * 60)
print("CREATING NODE INDEX MAPPING")
print("=" * 60)

nodes_df = pd.read_csv(
    "data/processed/gnn/nodes_normalized.csv"
)

node_ids = nodes_df["node_id"].tolist()

node_to_idx = {
    node_id: idx
    for idx, node_id in enumerate(node_ids)
}

print("Number of nodes:", len(node_to_idx))


# ============================================================
# MAP EDGE INFORMATION
# ============================================================

print("\n" + "=" * 60)
print("CREATING EDGE LOOKUP")
print("=" * 60)

edges_df = pd.read_csv(
    "data/processed/gnn/edges_normalized.csv"
)

print("Number of edges:", len(edges_df))


# ============================================================
# GRAPH NODE FEATURES
# ============================================================

x = graph.x.to(device)

edge_index = graph.edge_index.to(device)

edge_attr = graph.edge_attr.to(device)


# ============================================================
# GNN MODEL
# ============================================================

class RouteGNN(nn.Module):

    def __init__(self, node_input_dim, edge_input_dim, hidden_dim):

        super().__init__()

        # Graph convolution layers
        self.conv1 = GCNConv(
            node_input_dim,
            hidden_dim
        )

        self.conv2 = GCNConv(
            hidden_dim,
            hidden_dim
        )

        # Prediction head
        #
        # source embedding = 64
        # target embedding = 64
        # edge features    = 5
        # user weights     = 7
        # environment      = 2
        #
        # total = 142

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

        embeddings = self.get_node_embeddings(
            x,
            edge_index
        )

        source_embeddings = embeddings[
            source_indices
        ]

        target_embeddings = embeddings[
            target_indices
        ]

        predictions = self.predict_edge_cost(
            source_embeddings,
            target_embeddings,
            edge_features,
            user_features,
            environment_features
        )

        return predictions


# ============================================================
# CREATE MODEL
# ============================================================

print("\n" + "=" * 60)
print("CREATING MODEL")
print("=" * 60)

model = RouteGNN(
    node_input_dim=4,
    edge_input_dim=5,
    hidden_dim=HIDDEN_DIM
).to(device)

print(model)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

criterion = nn.MSELoss()


# ============================================================
# HELPER FUNCTION
# ============================================================

def prepare_batch(df):

    source_indices = []
    target_indices = []

    edge_features = []

    user_features = []
    environment_features = []

    targets = []

    for _, row in df.iterrows():

        source_id = row["source"]
        target_id = row["target"]

        if source_id not in node_to_idx:
            continue

        if target_id not in node_to_idx:
            continue

        source_idx = node_to_idx[source_id]
        target_idx = node_to_idx[target_id]

        source_indices.append(source_idx)
        target_indices.append(target_idx)

        # ----------------------------------------------------
        # EDGE FEATURES
        # ----------------------------------------------------

        edge_features.append(
            [
                row["length"],
                row["terrain_difficulty"],
                row["traffic_proxy"],
                row["safety_proxy"],
                row["crowd_density_proxy"]
            ]
        )

        # ----------------------------------------------------
        # USER FEATURES
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # ENVIRONMENT FEATURES
        # ----------------------------------------------------

        environment_features.append(
            [
                row["pollution_score"],
                row["weather_discomfort_score"]
            ]
        )

        # ----------------------------------------------------
        # TARGET
        # ----------------------------------------------------

        targets.append(
            row["personalized_edge_cost"]
        )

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

    targets = torch.tensor(
        targets,
        dtype=torch.float32,
        device=device
    )

    return (
        source_indices,
        target_indices,
        edge_features,
        user_features,
        environment_features,
        targets
    )


# ============================================================
# PREPARE DATA
# ============================================================

print("\n" + "=" * 60)
print("PREPARING TRAINING DATA")
print("=" * 60)

train_batch = prepare_batch(train_df)
val_batch = prepare_batch(val_df)

print("Training samples :", len(train_batch[-1]))
print("Validation samples :", len(val_batch[-1]))


# ============================================================
# TRAINING LOOP
# ============================================================

print("\n" + "=" * 60)
print("STARTING TRAINING")
print("=" * 60)

best_val_loss = float("inf")

patience_counter = 0

os.makedirs(
    "outputs",
    exist_ok=True
)


for epoch in range(1, MAX_EPOCHS + 1):

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()

    optimizer.zero_grad()

    predictions = model(
        x,
        edge_index,
        train_batch[0],
        train_batch[1],
        train_batch[2],
        train_batch[3],
        train_batch[4]
    )

    train_loss = criterion(
        predictions,
        train_batch[5]
    )

    train_loss.backward()

    optimizer.step()


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()

    with torch.no_grad():

        val_predictions = model(
            x,
            edge_index,
            val_batch[0],
            val_batch[1],
            val_batch[2],
            val_batch[3],
            val_batch[4]
        )

        val_loss = criterion(
            val_predictions,
            val_batch[5]
        )


    train_loss_value = train_loss.item()
    val_loss_value = val_loss.item()


    # --------------------------------------------------------
    # PRINT
    # --------------------------------------------------------

    if epoch == 1 or epoch % 10 == 0:

        print(
            f"Epoch {epoch:03d} | "
            f"Train Loss: {train_loss_value:.6f} | "
            f"Val Loss: {val_loss_value:.6f}"
        )


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if val_loss_value < best_val_loss:

        best_val_loss = val_loss_value

        patience_counter = 0

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "hidden_dim": HIDDEN_DIM,
                "best_val_loss": best_val_loss
            },
            MODEL_PATH
        )

    else:

        patience_counter += 1


    # --------------------------------------------------------
    # EARLY STOPPING
    # --------------------------------------------------------

    if patience_counter >= PATIENCE:

        print("\nEarly stopping triggered.")

        print(
            "Best validation loss:",
            best_val_loss
        )

        break


# ============================================================
# TRAINING COMPLETE
# ============================================================

print("\n" + "=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)

print(
    "Best validation loss:",
    best_val_loss
)

print(
    "Model saved to:",
    MODEL_PATH
)