import heapq
import pandas as pd
import networkx as nx


GRAPH_PATH = "graphs/routing_graph.graphml"

SCENARIO_PATH = "data/processed/route_scenarios.csv"

PREDICTION_TEMPLATE = (
    "outputs/gnn_inference_predictions_{user_id}.csv"
)

OUTPUT_PATH = (
    "outputs/multi_scenario_route_evaluation.csv"
)

USERS = ["U01", "U09", "U17"]

# Number of scenarios to evaluate
N_SCENARIOS = 20


def heuristic(node, destination):
    # Safe heuristic because we do not have
    # a proven lower bound for GNN cost.
    return 0.0


def astar_multidigraph(G, start, goal):

    queue = []

    heapq.heappush(
        queue,
        (0.0, 0.0, start)
    )

    g_score = {
        start: 0.0
    }

    came_from = {}

    visited = set()

    while queue:

        f_current, current_g, current = (
            heapq.heappop(queue)
        )

        if current in visited:
            continue

        visited.add(current)

        if current == goal:
            break

        for neighbor in G.successors(current):

            edge_dict = G[current][neighbor]

            for key, data in edge_dict.items():

                edge_cost = float(
                    data["routing_cost"]
                )

                if edge_cost < 0:
                    raise ValueError(
                        "Negative routing cost detected."
                    )

                tentative_g = (
                    current_g + edge_cost
                )

                if (
                    neighbor not in g_score
                    or tentative_g < g_score[neighbor]
                ):

                    g_score[neighbor] = tentative_g

                    came_from[neighbor] = (
                        current,
                        key
                    )

                    h = heuristic(
                        neighbor,
                        goal
                    )

                    f = tentative_g + h

                    heapq.heappush(
                        queue,
                        (
                            f,
                            tentative_g,
                            neighbor
                        )
                    )

    if goal not in came_from and start != goal:
        raise nx.NetworkXNoPath(
            f"No path from {start} to {goal}"
        )

    # Reconstruct route
    route_edges = []

    current = goal

    while current != start:

        previous, key = came_from[current]

        route_edges.append(
            (
                previous,
                current,
                key
            )
        )

        current = previous

    route_edges.reverse()

    return route_edges, g_score[goal]


def attach_predictions(G, prediction_path):

    predictions = pd.read_csv(
        prediction_path
    )

    prediction_lookup = dict(
        zip(
            predictions["edge_id"].astype(str),
            predictions["predicted_cost"]
        )
    )

    matched = 0

    for u, v, key, data in G.edges(
        keys=True,
        data=True
    ):

        edge_id = str(
            data["edge_id"]
        )

        if edge_id in prediction_lookup:

            raw_cost = float(
                prediction_lookup[edge_id]
            )

            # Clip negative predictions
            # before using them as routing costs.
            data["gnn_cost"] = max(
                raw_cost,
                0.0
            )

            data["routing_cost"] = (
                data["gnn_cost"]
            )

            matched += 1

    if matched != G.number_of_edges():

        raise ValueError(
            f"Only {matched}/"
            f"{G.number_of_edges()} "
            f"edges received predictions."
        )

    return G


def main():

    print("Loading routing graph...")

    base_graph = nx.read_graphml(
        GRAPH_PATH
    )

    base_graph = nx.relabel_nodes(
        base_graph,
        lambda x: int(x)
    )

    print(
        f"Graph loaded: "
        f"{base_graph.number_of_nodes()} nodes, "
        f"{base_graph.number_of_edges()} edges"
    )

    print("\nLoading scenarios...")

    scenarios = pd.read_csv(
        SCENARIO_PATH
    )

    scenarios["scenario_id"] = (
        scenarios["scenario_id"].astype(str)
    )

    # Take first N scenarios
    scenarios = scenarios.head(
        N_SCENARIOS
    )

    print(
        f"Scenarios selected: "
        f"{len(scenarios)}"
    )

    results = []

    # --------------------------------------------------
    # Run every scenario for every user
    # --------------------------------------------------

    for _, scenario in scenarios.iterrows():

        scenario_id = scenario[
            "scenario_id"
        ]

        start = int(
            scenario["start_node"]
        )

        destination = int(
            scenario["destination_node"]
        )

        print(
            f"\nScenario {scenario_id}"
        )

        for user_id in USERS:

            print(
                f"  Running {user_id}..."
            )

            # Create independent graph
            G = base_graph.copy()

            prediction_path = (
                PREDICTION_TEMPLATE.format(
                    user_id=user_id
                )
            )

            G = attach_predictions(
                G,
                prediction_path
            )

            route_edges, total_cost = (
                astar_multidigraph(
                    G,
                    start,
                    destination
                )
            )

            edge_ids = []

            total_distance = 0.0

            for u, v, key in route_edges:

                data = G[u][v][key]

                edge_ids.append(
                    str(data["edge_id"])
                )

                total_distance += float(
                    data["length"]
                )

            results.append({

                "scenario_id":
                    scenario_id,

                "user_id":
                    user_id,

                "start_node":
                    start,

                "destination_node":
                    destination,

                "num_edges":
                    len(route_edges),

                "distance_km":
                    total_distance / 1000,

                "personalized_cost":
                    total_cost,

                "route_signature":
                    "|".join(edge_ids)
            })

            print(
                f"    Distance: "
                f"{total_distance / 1000:.3f} km"
            )

            print(
                f"    Cost: "
                f"{total_cost:.6f}"
            )

    results_df = pd.DataFrame(
        results
    )

    # --------------------------------------------------
    # Route diversity analysis
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("ROUTE DIVERSITY")
    print("=" * 60)

    diversity_rows = []

    for scenario_id, group in (
        results_df.groupby("scenario_id")
    ):

        unique_routes = (
            group["route_signature"]
            .nunique()
        )

        diversity_rows.append({

            "scenario_id":
                scenario_id,

            "unique_routes":
                unique_routes,

            "users":
                len(group),

            "personalization_changed_route":
                unique_routes > 1
        })

    diversity_df = pd.DataFrame(
        diversity_rows
    )

    print(
        diversity_df.to_string(
            index=False
        )
    )

    changed_count = (
        diversity_df[
            "personalization_changed_route"
        ].sum()
    )

    total_scenarios = len(
        diversity_df
    )

    print(
        f"\nScenarios with different "
        f"user routes: "
        f"{changed_count}/{total_scenarios}"
    )

    print(
        f"Route diversity rate: "
        f"{changed_count / total_scenarios * 100:.2f}%"
    )

    # --------------------------------------------------
    # Save results
    # --------------------------------------------------

    results_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    diversity_df.to_csv(
        "outputs/route_diversity_summary.csv",
        index=False
    )

    print(
        f"\nDetailed results saved to: "
        f"{OUTPUT_PATH}"
    )

    print(
        "Route diversity summary saved to: "
        "outputs/route_diversity_summary.csv"
    )


if __name__ == "__main__":
    main()