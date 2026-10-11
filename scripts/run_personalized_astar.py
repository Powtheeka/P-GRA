import heapq
import math
import pandas as pd
import networkx as nx
import sys



GRAPH_PATH = "graphs/routing_graph.graphml"

USER_ID = sys.argv[1] if len(sys.argv) > 1 else "U01"
SCENARIO_ID = sys.argv[2] if len(sys.argv) > 2 else "S0001"

PREDICTION_PATH = (
    f"outputs/gnn_inference_predictions_{USER_ID}_{SCENARIO_ID}.csv"
)

OUTPUT_PATH = (
    f"outputs/personalized_route_{USER_ID}_{SCENARIO_ID}.csv"
)

SCENARIO_FILE = "data/processed/route_scenarios.csv"






def heuristic(node, destination):
    """
    Admissible heuristic for the current implementation.

    h(n) = 0

    This makes A* equivalent to Dijkstra, because we do not
    yet have a proven lower bound for the learned personalized cost.
    """
    return 0.0


def astar_multidigraph(G, start, goal, weight="routing_cost"):

    # Priority queue:
    # (f_score, g_score, node)
    queue = []

    heapq.heappush(queue, (0.0, 0.0, start))

    g_score = {
        start: 0.0
    }

    came_from = {}

    visited = set()

    while queue:

        f_current, current_g, current = heapq.heappop(queue)

        if current in visited:
            continue

        visited.add(current)

        # Destination reached
        if current == goal:
            break

        # Explore all outgoing edges
        for neighbor in G.successors(current):

            # MultiDiGraph can have multiple edges between
            # the same pair of nodes.
            edge_dict = G[current][neighbor]

            for key, data in edge_dict.items():

                edge_cost = float(data[weight])

                # A* with negative edge costs is not valid.
                if edge_cost < 0:
                    raise ValueError(
                        f"Negative edge cost detected: "
                        f"{current} -> {neighbor}, "
                        f"cost={edge_cost}"
                    )

                tentative_g = current_g + edge_cost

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
                        (f, tentative_g, neighbor)
                    )

    if goal not in came_from and start != goal:
        raise nx.NetworkXNoPath(
            f"No path found from {start} to {goal}"
        )

    # Reconstruct route
    nodes = []
    edges = []

    current = goal

    while current != start:

        nodes.append(current)

        previous, key = came_from[current]

        edges.append(
            (
                previous,
                current,
                key
            )
        )

        current = previous

    nodes.append(start)

    nodes.reverse()
    edges.reverse()

    return nodes, edges, g_score[goal]


def main():
    print(f"User: {USER_ID}")
    print(f"Scenario: {SCENARIO_ID}")

    scenarios = pd.read_csv(SCENARIO_FILE)

    scenario = scenarios[
    scenarios["scenario_id"] == SCENARIO_ID
]

    if len(scenario) != 1:
        raise ValueError(
        f"Could not uniquely find scenario {SCENARIO_ID}"
    )

    scenario = scenario.iloc[0]

    START_NODE = int(scenario["start_node"])
    DEST_NODE = int(scenario["destination_node"])

    print("\nSelected scenario:")
    print(scenario)

    print(f"\nStart node: {START_NODE}")
    print(f"Destination node: {DEST_NODE}")

    print("Loading routing graph...")

    G = nx.read_graphml(GRAPH_PATH)

    # GraphML loads node IDs as strings.
    G = nx.relabel_nodes(
        G,
        lambda x: int(x)
    )

    print(
        f"Graph loaded: "
        f"{G.number_of_nodes()} nodes, "
        f"{G.number_of_edges()} edges"
    )

    print("Loading GNN predictions...")

    predictions = pd.read_csv(
        PREDICTION_PATH
    )

    print(
        f"Predictions loaded: "
        f"{len(predictions)} edges"
    )

    # Create lookup:
    # edge_id -> predicted personalized cost
    prediction_lookup = dict(
    zip(
        predictions["edge_id"].astype(str),
        predictions["predicted_cost"]
    )
)

    matched = 0
    negative_count = 0

    # Attach GNN cost to routing graph
    for u, v, key, data in G.edges(
        keys=True,
        data=True
    ):

        edge_id = str(data["edge_id"])

        if edge_id in prediction_lookup:

            raw_cost = float(
                prediction_lookup[edge_id]
            )

            # Prevent negative GNN predictions
            # from being used as routing costs
            data["gnn_cost"] = max(
                raw_cost,
                0.0
            )

            data["routing_cost"] = data["gnn_cost"]

            if raw_cost < 0:
                negative_count += 1

            matched += 1

    print(
        f"Matched predictions: "
        f"{matched}/{G.number_of_edges()}"
    )

    print(
        f"Negative predictions clipped to zero: "
        f"{negative_count}"
    )

    if matched != G.number_of_edges():
        raise ValueError(
            "Not all graph edges received "
            "a GNN prediction."
        )

    # Check costs
    costs = [
        float(data["routing_cost"])
        for _, _, _, data in G.edges(
            keys=True,
            data=True
        )
    ]

    print("\nRouting cost statistics:")
    print(f"Minimum: {min(costs):.6f}")
    print(f"Maximum: {max(costs):.6f}")
    print(f"Mean:    {sum(costs) / len(costs):.6f}")

    if min(costs) < 0:
        raise ValueError(
            "Negative routing costs detected."
        )

    print("\nRunning A* search...")
    print(f"Start: {START_NODE}")
    print(f"Destination: {DEST_NODE}")
    print("Heuristic: h(n) = 0")

    route_nodes, route_edges, total_cost = (
        astar_multidigraph(
            G,
            START_NODE,
            DEST_NODE,
            weight="routing_cost"
        )
    )

    print("\nA* completed.")

    print(
        f"Number of nodes: "
        f"{len(route_nodes)}"
    )

    print(
        f"Number of edges: "
        f"{len(route_edges)}"
    )

    print(
        f"Total personalized cost: "
        f"{total_cost:.6f}"
    )
    # Build route dataframe
    rows = []

    total_distance = 0.0

    for u, v, key in route_edges:

        data = G[u][v][key]

        length = float(
            data["length"]
        )

        total_distance += length

        rows.append({
            "edge_id": data["edge_id"],
            "source": u,
            "target": v,
            "key": key,
            "length": length,
            "gnn_cost": float(
                data["gnn_cost"]
            )
        })

    route_df = pd.DataFrame(rows)

    route_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        f"\nRoute saved to: "
        f"{OUTPUT_PATH}"
    )

    print(
        f"Total distance: "
        f"{total_distance:.2f} m "
        f"({total_distance / 1000:.3f} km)"
    )


if __name__ == "__main__":
    main()