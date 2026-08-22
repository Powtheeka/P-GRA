import os
import pandas as pd


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(BASE_DIR, "data")

SLOPE_PATH = os.path.join(
    DATA_DIR,
    "processed",
    "edges_with_slope.csv"
)


edges = pd.read_csv(SLOPE_PATH)


print("========== SLOPE PERCENTILES ==========")

print(
    edges["absolute_slope_percent"].quantile(
        [0, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.995, 1]
    )
)


print("\n========== EDGES ABOVE THRESHOLDS ==========")

thresholds = [5, 10, 15, 20, 30, 50]

for threshold in thresholds:

    count = (
        edges["absolute_slope_percent"] > threshold
    ).sum()

    percentage = round(
        count / len(edges) * 100,
        2
    )

    print(
        f"Above {threshold}%: "
        f"{count} edges ({percentage}%)"
    )