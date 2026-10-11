import networkx as nx

GRAPH_PATH = "graphs/routing_graph.graphml"

G = nx.read_graphml(GRAPH_PATH)

print("=" * 60)
print("ROUTING GRAPH CHECK")
print("=" * 60)

print("Graph type :", type(G).__name__)
print("Nodes      :", G.number_of_nodes())
print("Edges      :", G.number_of_edges())

lengths = []

for u, v, key, data in G.edges(keys=True, data=True):

    length = data.get("length")

    try:
        length = float(length)
        lengths.append(length)
    except (TypeError, ValueError):
        print("Invalid length:", u, v, key, length)

print("\nLength statistics")

print("Count :", len(lengths))
print("Min   :", min(lengths))
print("Max   :", max(lengths))
print("Mean  :", sum(lengths) / len(lengths))

print("\nFirst 10 edges:")

for i, (u, v, key, data) in enumerate(
    G.edges(keys=True, data=True)
):

    if i >= 10:
        break

    print(
        "edge_id =", data.get("edge_id"),
        "| length =", data.get("length"),
        "| source =", u,
        "| target =", v
    )