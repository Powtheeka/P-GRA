import os
import osmnx as ox
import matplotlib.pyplot as plt


# -----------------------------------
# STEP 1: Find project folders
# -----------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

GRAPH_DIR = os.path.join(BASE_DIR, "graphs")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

graph_path = os.path.join(
    GRAPH_DIR,
    "road_network.graphml"
)


# -----------------------------------
# STEP 2: Load saved graph
# -----------------------------------

print("Loading road network...")

G = ox.load_graphml(graph_path)

print("Graph loaded successfully!")
print("Number of nodes:", len(G.nodes))
print("Number of edges:", len(G.edges))


# -----------------------------------
# STEP 3: Assign colors based on road type
# -----------------------------------

road_colors = []

for u, v, key, data in G.edges(keys=True, data=True):

    road_type = data.get("highway", "other")

    # Handle multiple road types
    if isinstance(road_type, list):
        road_type = road_type[0]

    if road_type == "primary":
        color = "red"

    elif road_type == "secondary":
        color = "orange"

    elif road_type == "tertiary":
        color = "yellow"

    elif road_type == "residential":
        color = "blue"

    elif road_type in ["footway", "path", "pedestrian"]:
        color = "green"

    else:
        color = "gray"

    road_colors.append(color)


# -----------------------------------
# STEP 4: Plot graph
# -----------------------------------

fig, ax = ox.plot_graph(
    G,
    node_size=0,
    edge_color=road_colors,
    edge_linewidth=0.7,
    bgcolor="white",
    show=False,
    close=False
)


# -----------------------------------
# STEP 5: Save graph visualization
# -----------------------------------

output_path = os.path.join(
    OUTPUT_DIR,
    "road_network_by_type.png"
)

fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print("\nVisualization saved successfully!")
print(output_path)


# -----------------------------------
# STEP 6: Display graph
# -----------------------------------

plt.show()