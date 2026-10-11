import heapq
import pandas as pd
import networkx as nx


GRAPH_PATH = "graphs/routing_graph.graphml"
MODEL_PREDICTIONS = "outputs/gnn_inference_predictions.csv"

USERS_PATH = "data/processed/user_profiles.csv"

OUTPUT_PATH = "outputs/user_personalization_comparison.csv"


START_NODE = 6595530675
DEST_NODE = 291294776


# ---------------------------------------------------------
# A* with h(n) = 0
# ---------------------------------------------------------

def astar(G, start, goal):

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

        f, current_g, current = heapq.heappop(queue)

        if current in visited:
            continue

        visited.add(current)

        if current == goal:
            break

        for neighbor in G.successors(current):

            for key, data in G[current][neighbor].items():

                cost = float(
                    data["routing_cost"]
                )

                if cost < 0:
                    raise ValueError(
                        "Negative routing cost detected."
                    )

                new_g = current_g + cost

                if (
                    neighbor not in g_score
                    or new_g < g_score[neighbor]
                ):

                    g_score[neighbor] = new_g

                    came_from[neighbor] = (
                        current,
                        key
                    )

                    # h(n) = 0
                    heapq.heappush(
                        queue,
                        (
                            new_g,
                            new_g,
                            neighbor
                        )
                    )

    if goal not in g_score:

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


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    print("Loading routing graph...")

    G = nx.read_graphml(
        GRAPH_PATH
    )

    G = nx.relabel_nodes(
        G,
        lambda x: int(x)
    )

    print(
        f"Graph: {G.number_of_nodes()} nodes, "
        f"{G.number_of_edges()} edges"
    )

    print("\nLoading user profiles...")

    users = pd.read_csv(
        USERS_PATH
    )

    print(
        f"Users loaded: {len(users)}"
    )

    print("\nLoading base GNN predictions...")

    predictions = pd.read_csv(
        MODEL_PREDICTIONS
    )

    print(
        f"Predictions loaded: "
        f"{len(predictions)} edges"
    )

    # -----------------------------------------------------
    # IMPORTANT
    # -----------------------------------------------------
    #
    # The current gnn_inference_predictions.csv contains
    # predictions for U01.
    #
    # Therefore we CANNOT simply reuse those predictions
    # for every user.
    #
    # We will first verify the prediction structure.
    # -----------------------------------------------------

    print(
        "\nPrediction columns:"
    )

    print(
        predictions.columns.tolist()
    )

    print("\n")
    print(
        "This experiment requires generating GNN predictions "
        "for each user profile."
    )

    print(
        "The current prediction file represents one user."
    )

    print(
        "Next step: run inference separately for each "
        "selected user using the same start, destination "
        "and date."
    )


if __name__ == "__main__":
    main()