import pandas as pd


# ============================================================
# PATHS
# ============================================================

PERSONALIZED_PATH = (
    "outputs/personalized_route.csv"
)

BASELINE_PATH = (
    "outputs/distance_baseline_route.csv"
)

PREDICTIONS_PATH = (
    "outputs/gnn_inference_predictions.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("LOADING ROUTE DATA")
print("=" * 60)

personalized = pd.read_csv(
    PERSONALIZED_PATH
)

baseline = pd.read_csv(
    BASELINE_PATH
)

predictions = pd.read_csv(
    PREDICTIONS_PATH
)


# ============================================================
# CREATE GNN COST LOOKUP
# ============================================================

cost_lookup = dict(
    zip(
        predictions["edge_id"].astype(str),
        predictions["predicted_cost"]
    )
)


# ============================================================
# CALCULATE BASELINE GNN COST
# ============================================================

baseline_gnn_cost = 0.0

missing_edges = []

for edge_id in baseline["edge_id"].astype(str):

    if edge_id not in cost_lookup:

        missing_edges.append(edge_id)

    else:

        baseline_gnn_cost += (
            cost_lookup[edge_id]
        )


if missing_edges:

    raise ValueError(
        f"Missing GNN predictions for "
        f"{len(missing_edges)} baseline edges."
    )


# ============================================================
# PERSONALIZED ROUTE COST
# ============================================================

personalized_gnn_cost = (
    personalized["gnn_cost"].sum()
)


# ============================================================
# DISTANCES
# ============================================================

baseline_distance = (
    baseline["length_m"].sum()
)

personalized_distance = (
    personalized["length_m"].sum()
)


# ============================================================
# DIFFERENCES
# ============================================================

distance_difference = (
    personalized_distance -
    baseline_distance
)

distance_percentage = (
    distance_difference /
    baseline_distance
) * 100


cost_difference = (
    baseline_gnn_cost -
    personalized_gnn_cost
)

cost_percentage = (
    cost_difference /
    baseline_gnn_cost
) * 100


# ============================================================
# DISPLAY
# ============================================================

print("\n" + "=" * 60)
print("ROUTE COMPARISON")
print("=" * 60)

print("\nDISTANCE")

print(
    f"Shortest route      : "
    f"{baseline_distance:.2f} m "
    f"({baseline_distance / 1000:.3f} km)"
)

print(
    f"Personalized route  : "
    f"{personalized_distance:.2f} m "
    f"({personalized_distance / 1000:.3f} km)"
)

print(
    f"Difference          : "
    f"{distance_difference:.2f} m"
)

print(
    f"Percentage increase : "
    f"{distance_percentage:.2f}%"
)


print("\nGNN PERSONALIZED COST")

print(
    f"Shortest route      : "
    f"{baseline_gnn_cost:.6f}"
)

print(
    f"Personalized route  : "
    f"{personalized_gnn_cost:.6f}"
)

print(
    f"Cost reduction      : "
    f"{cost_difference:.6f}"
)

print(
    f"Cost reduction (%)  : "
    f"{cost_percentage:.2f}%"
)


print("\nROUTE SIZE")

print(
    f"Shortest route edges     : "
    f"{len(baseline)}"
)

print(
    f"Personalized route edges : "
    f"{len(personalized)}"
)


print("\n" + "=" * 60)
print("COMPARISON COMPLETE")
print("=" * 60)