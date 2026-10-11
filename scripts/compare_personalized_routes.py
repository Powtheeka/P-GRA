import pandas as pd
import networkx as nx


GRAPH_PATH = "graphs/routing_graph.graphml"

ROUTE_FILES = {
    "U01": "outputs/personalized_route_U01.csv",
    "U09": "outputs/personalized_route_U09.csv",
    "U17": "outputs/personalized_route_U17.csv",
}


def main():

    print("Loading routing graph...")

    G = nx.read_graphml(GRAPH_PATH)

    G = nx.relabel_nodes(
        G,
        lambda x: int(x)
    )

    print(
        f"Graph loaded: "
        f"{G.number_of_nodes()} nodes, "
        f"{G.number_of_edges()} edges"
    )

    routes = {}

    # --------------------------------------------------
    # Load routes
    # --------------------------------------------------

    for user, path in ROUTE_FILES.items():

        df = pd.read_csv(path)

        routes[user] = df

        print(
            f"{user}: "
            f"{len(df)} edges, "
            f"{df['length'].sum() / 1000:.3f} km, "
            f"cost = {df['gnn_cost'].sum():.6f}"
        )

    # --------------------------------------------------
    # Compare edge IDs
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("ROUTE OVERLAP")
    print("=" * 60)

    edge_sets = {
        user: set(df["edge_id"].astype(str))
        for user, df in routes.items()
    }

    users = list(edge_sets.keys())

    for i in range(len(users)):

        for j in range(i + 1, len(users)):

            u1 = users[i]
            u2 = users[j]

            common = (
                edge_sets[u1]
                & edge_sets[u2]
            )

            union = (
                edge_sets[u1]
                | edge_sets[u2]
            )

            overlap = (
                len(common) / len(union) * 100
                if union
                else 0
            )

            print(
                f"{u1} vs {u2}: "
                f"{len(common)} common edges, "
                f"{overlap:.2f}% Jaccard overlap"
            )

    # --------------------------------------------------
    # Zero-cost edges
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("ZERO-COST EDGES")
    print("=" * 60)

    for user, df in routes.items():

        zero_edges = (
            df["gnn_cost"] == 0
        ).sum()

        percentage = (
            zero_edges / len(df) * 100
        )

        print(
            f"{user}: "
            f"{zero_edges}/{len(df)} "
            f"({percentage:.2f}%)"
        )

    # --------------------------------------------------
    # Route-level statistics
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("ROUTE-LEVEL FEATURES")
    print("=" * 60)

    # Load final edge feature dataset
    features = pd.read_csv(
    "data/processed/final_edges.csv"
)

    features["edge_id"] = (
    features["edge_id"].astype(str)
)

    for user, df in routes.items():

        df["edge_id"] = df["edge_id"].astype(str)

        merged = df.merge(
    features,
    on="edge_id",
    how="left",
    suffixes=("", "_feature")
)

        print(f"\n{user}")

        print(
            f"Distance: "
            f"{merged['length'].sum() / 1000:.3f} km"
        )

        print(
            f"Terrain difficulty: "
            f"{merged['terrain_difficulty'].mean():.4f}"
        )

        print(
            f"Traffic proxy: "
            f"{merged['traffic_proxy'].mean():.4f}"
        )

        print(
            f"Safety proxy: "
            f"{merged['safety_proxy'].mean():.4f}"
        )

        print(
            f"Crowd density proxy: "
            f"{merged['crowd_density_proxy'].mean():.4f}"
        )

        print(
            f"GNN cost: "
            f"{merged['gnn_cost'].sum():.6f}"
        )

    # --------------------------------------------------
    # Detailed comparison table
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    summary = []

    for user, df in routes.items():

        features_for_route = features[
            features["edge_id"].isin(
                df["edge_id"].astype(str)
            )
        ]

        summary.append({
            "user": user,
            "edges": len(df),
            "distance_km": df["length"].sum() / 1000,
            "gnn_cost": df["gnn_cost"].sum(),
            "zero_cost_edges": (
                df["gnn_cost"] == 0
            ).sum(),
            "terrain": (
                features_for_route["terrain_difficulty"].mean()
            ),
            "traffic": (
                features_for_route["traffic_proxy"].mean()
            ),
            "safety": (
                features_for_route["safety_proxy"].mean()
            ),
            "crowd": (
                features_for_route["crowd_density_proxy"].mean()
            )
        })

    summary_df = pd.DataFrame(summary)

    print(
        summary_df.to_string(
            index=False
        )
    )

    summary_df.to_csv(
        "outputs/personalized_route_comparison.csv",
        index=False
    )

    print(
        "\nComparison saved to: "
        "outputs/personalized_route_comparison.csv"
    )


if __name__ == "__main__":
    main()