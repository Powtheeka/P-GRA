import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GCNConv
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# CONFIGURATION
# ============================================================

GRAPH_PATH = "data/processed/gnn/graph_data.pt"

TRAIN_PATH = "data/processed/gnn/train_targets.csv"
VAL_PATH = "data/processed/gnn/val_targets.csv"

OUTPUT_DIR = "outputs/cv"

HIDDEN_DIM = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5

MAX_EPOCHS = 200
PATIENCE = 20

N_SPLITS = 5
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
# LOAD THE 540 NON-TEST SCENARIOS
# ============================================================
# train_targets.csv + val_targets.csv together represent the
# original 480 training + 60 validation scenarios.
#
# The existing 60 test scenarios are NOT loaded here.

print("\n" + "=" * 60)
print("LOADING CV DATA")
print("=" * 60)

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)

cv_df = pd.concat([train_df, val_df], ignore_index=True)

print("CV rows:", len(cv_df))
print("CV scenarios:", cv_df["scenario_id"].nunique())

expected_scenarios = 540

if cv_df["scenario_id"].nunique() != expected_scenarios:
    raise ValueError(
        f"Expected {expected_scenarios} non-test scenarios, "
        f"but found {cv_df['scenario_id'].nunique()}."
    )


# ============================================================
# REQUIRED COLUMNS
# ============================================================

required_columns = [
    "scenario_id",
    "user_id",
    "date",
    "source",
    "target",
    "length",
    "terrain_difficulty",
    "traffic_proxy",
    "safety_proxy",
    "crowd_density_proxy",
    "distance_weight",
    "terrain_weight",
    "traffic_weight",
    "safety_weight",
    "crowd_weight",
    "pollution_weight",
    "weather_weight",
    "pollution_score",
    "weather_discomfort_score",
    "personalized_edge_cost",
]

for column in required_columns:
    if column not in cv_df.columns:
        raise ValueError(f"Missing column in CV data: {column}")


# ============================================================
# NODE INDEX MAPPING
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
# GRAPH TENSORS
# ============================================================

x = graph.x.to(device)
edge_index = graph.edge_index.to(device)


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

    def get_node_embeddings(self, x, edge_index):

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
# PREPARE BATCH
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

        # Edge features
        edge_features.append(
            [
                row["length"],
                row["terrain_difficulty"],
                row["traffic_proxy"],
                row["safety_proxy"],
                row["crowd_density_proxy"]
            ]
        )

        # User preference weights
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

        # Environmental conditions
        environment_features.append(
            [
                row["pollution_score"],
                row["weather_discomfort_score"]
            ]
        )

        # Target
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
        np.asarray(edge_features),
        dtype=torch.float32,
        device=device
    )

    user_features = torch.tensor(
        np.asarray(user_features),
        dtype=torch.float32,
        device=device
    )

    environment_features = torch.tensor(
        np.asarray(environment_features),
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
# GET SCENARIO IDs
# ============================================================

scenario_ids = np.array(
    sorted(cv_df["scenario_id"].unique())
)

print("\nNumber of scenarios for 5-fold CV:", len(scenario_ids))


# ============================================================
# 5-FOLD CROSS-VALIDATION
# ============================================================

kf = KFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=SEED
)

fold_results = []

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


for fold, (train_idx, val_idx) in enumerate(
    kf.split(scenario_ids),
    start=1
):

    print("\n" + "=" * 60)
    print(f"FOLD {fold}/{N_SPLITS}")
    print("=" * 60)

    train_scenarios = set(
        scenario_ids[train_idx]
    )

    val_scenarios = set(
        scenario_ids[val_idx]
    )

    fold_train_df = cv_df[
        cv_df["scenario_id"].isin(train_scenarios)
    ].copy()

    fold_val_df = cv_df[
        cv_df["scenario_id"].isin(val_scenarios)
    ].copy()

    print("Training scenarios   :", len(train_scenarios))
    print("Validation scenarios :", len(val_scenarios))

    print("Training rows        :", len(fold_train_df))
    print("Validation rows      :", len(fold_val_df))

    # --------------------------------------------------------
    # Prepare batches
    # --------------------------------------------------------

    train_batch = prepare_batch(fold_train_df)
    val_batch = prepare_batch(fold_val_df)

    print("Prepared training samples   :", len(train_batch[-1]))
    print("Prepared validation samples :", len(val_batch[-1]))

    # --------------------------------------------------------
    # Fresh model for this fold
    # --------------------------------------------------------

    torch.manual_seed(SEED + fold)

    model = RouteGNN(
        node_input_dim=4,
        edge_input_dim=5,
        hidden_dim=HIDDEN_DIM
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    patience_counter = 0

    best_state = None
    best_epoch = 0

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    for epoch in range(1, MAX_EPOCHS + 1):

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

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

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

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d} | "
                f"Train Loss: {train_loss_value:.6f} | "
                f"Val Loss: {val_loss_value:.6f}"
            )

        # ----------------------------------------------------
        # Save best state in memory
        # ----------------------------------------------------

        if val_loss_value < best_val_loss:

            best_val_loss = val_loss_value
            best_epoch = epoch
            patience_counter = 0

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        else:

            patience_counter += 1

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if patience_counter >= PATIENCE:

            print("Early stopping triggered.")
            break

    # --------------------------------------------------------
    # Restore best model
    # --------------------------------------------------------

    model.load_state_dict(best_state)
    model.eval()

    # --------------------------------------------------------
    # Final fold validation predictions
    # --------------------------------------------------------

    with torch.no_grad():

        fold_predictions = model(
            x,
            edge_index,
            val_batch[0],
            val_batch[1],
            val_batch[2],
            val_batch[3],
            val_batch[4]
        )

    y_true = val_batch[5].detach().cpu().numpy()
    y_pred = fold_predictions.detach().cpu().numpy()

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )

    r2 = r2_score(
        y_true,
        y_pred
    )

    fold_results.append(
        {
            "fold": fold,
            "train_scenarios": len(train_scenarios),
            "validation_scenarios": len(val_scenarios),
            "train_samples": len(train_batch[-1]),
            "validation_samples": len(val_batch[-1]),
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        }
    )

    print("\nFold result:")
    print(f"Best epoch : {best_epoch}")
    print(f"Best val loss : {best_val_loss:.6f}")
    print(f"MAE  : {mae:.6f}")
    print(f"RMSE : {rmse:.6f}")
    print(f"R²   : {r2:.6f}")


# ============================================================
# CV SUMMARY
# ============================================================

results_df = pd.DataFrame(fold_results)

results_path = os.path.join(
    OUTPUT_DIR,
    "gnn_5fold_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

print("\n" + "=" * 60)
print("5-FOLD CROSS-VALIDATION RESULTS")
print("=" * 60)

print(results_df.to_string(index=False))


# ============================================================
# MEAN ± STANDARD DEVIATION
# ============================================================

metric_summary = pd.DataFrame(
    {
        "metric": [
            "MAE",
            "RMSE",
            "R2"
        ],
        "mean": [
            results_df["MAE"].mean(),
            results_df["RMSE"].mean(),
            results_df["R2"].mean()
        ],
        "std": [
            results_df["MAE"].std(ddof=1),
            results_df["RMSE"].std(ddof=1),
            results_df["R2"].std(ddof=1)
        ]
    }
)

summary_path = os.path.join(
    OUTPUT_DIR,
    "gnn_5fold_summary.csv"
)

metric_summary.to_csv(
    summary_path,
    index=False
)

print("\n" + "=" * 60)
print("MEAN ± STANDARD DEVIATION")
print("=" * 60)

for _, row in metric_summary.iterrows():

    print(
        f"{row['metric']:>5}: "
        f"{row['mean']:.6f} ± {row['std']:.6f}"
    )

print("\nResults saved to:")
print(results_path)

print("\nSummary saved to:")
print(summary_path)
