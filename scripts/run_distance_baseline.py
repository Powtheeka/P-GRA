import os
import pandas as pd
import networkx as nx


# ============================================================
# CONFIGURATION
# ============================================================

GRAPH_PATH = "graphs/routing_graph.graphml"

OUTPUT_DIR = "outputs"
OUTPUT_PATH = os.path.join(
    OUTPUT_DIR,
    "distance_baseline_route.csv"
)

START_NODE = 6595530675
DESTINATION_NODE = 291294776


# ============================================================
# LOAD GRAPH
# ============================================================

print("=" * 60)
print("LOADING ROUTING GRAPH")
print("=" * 60)

G = nx.read_graphml(GRAPH_PATH)

print("Graph type :", type(G).__name__)
print("Nodes      :", G.number_of_nodes())
print("Edges      :", G.number_of_edges())


# GraphML node IDs are strings
start_node = str(START_NODE)
destination_node = str(DESTINATION_NODE)

if start_node not in G:
    raise ValueError(f"Start node {START_NODE} not found.")

if destination_node not in G:
    raise ValueError(
        f"Destination node {DESTINATION_NODE} not found."
    )


# ============================================================
# RUN SHORTEST-DISTANCE ROUTING
# ============================================================

print("\n" + "=" * 60)
print("RUNNING DISTANCE-BASED ROUTING")
print("=" * 60)

route = nx.shortest_path(
    G,
    source=start_node,
    target=destination_node,
    weight="length",
    method="dijkstra"
)


# ============================================================
# EXTRACT ROUTE
# ============================================================

route_rows = []

total_distance = 0.0


for i in range(len(route) - 1):

    u = route[i]
    v = route[i + 1]

    edge_data = G.get_edge_data(u, v)

    if edge_data is None:
        raise ValueError(
            f"No edge found between {u} and {v}"
        )

    # For parallel edges, choose the shortest one.
    best_key = min(
        edge_data,
        key=lambda k: float(
            edge_data[k]["length"]
        )
    )

    data = edge_data[best_key]

    edge_id = data["edge_id"]
    length = float(data["length"])

    total_distance += length

    route_rows.append({
        "sequence": i + 1,
        "source": u,
        "target": v,
        "edge_id": edge_id,
        "length_m": length
    })


route_df = pd.DataFrame(route_rows)


# ============================================================
# SAVE
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

route_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 60)
print("DISTANCE BASELINE RESULTS")
print("=" * 60)

print("Route nodes    :", len(route))
print("Route edges    :", len(route_df))
print(f"Total distance : {total_distance:.2f} m")
print(f"Total distance : {total_distance / 1000:.3f} km")

print("\nSaved:")
print(OUTPUT_PATH)

print("\nDistance baseline completed successfully.")