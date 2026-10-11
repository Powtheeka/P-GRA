import pandas as pd
import os

# --------------------------------------------------
# Synthetic user profiles for P-GRA
# --------------------------------------------------

profiles = [

    # =========================
    # BEGINNER USERS
    # =========================

    {
        "user_id": "U01",
        "fitness_level": "beginner",
        "preferred_distance_km": 2.0,
        "distance_weight": 0.20,
        "terrain_weight": 0.15,
        "traffic_weight": 0.15,
        "safety_weight": 0.25,
        "crowd_weight": 0.10,
        "pollution_weight": 0.10,
        "weather_weight": 0.05
    },

    {
        "user_id": "U02",
        "fitness_level": "beginner",
        "preferred_distance_km": 2.5,
        "distance_weight": 0.20,
        "terrain_weight": 0.20,
        "traffic_weight": 0.15,
        "safety_weight": 0.20,
        "crowd_weight": 0.10,
        "pollution_weight": 0.10,
        "weather_weight": 0.05
    },

    {
        "user_id": "U03",
        "fitness_level": "beginner",
        "preferred_distance_km": 3.0,
        "distance_weight": 0.20,
        "terrain_weight": 0.10,
        "traffic_weight": 0.20,
        "safety_weight": 0.25,
        "crowd_weight": 0.10,
        "pollution_weight": 0.10,
        "weather_weight": 0.05
    },

    {
        "user_id": "U04",
        "fitness_level": "beginner",
        "preferred_distance_km": 2.5,
        "distance_weight": 0.15,
        "terrain_weight": 0.10,
        "traffic_weight": 0.15,
        "safety_weight": 0.30,
        "crowd_weight": 0.10,
        "pollution_weight": 0.10,
        "weather_weight": 0.10
    },

    {
        "user_id": "U05",
        "fitness_level": "beginner",
        "preferred_distance_km": 3.0,
        "distance_weight": 0.15,
        "terrain_weight": 0.15,
        "traffic_weight": 0.10,
        "safety_weight": 0.25,
        "crowd_weight": 0.15,
        "pollution_weight": 0.10,
        "weather_weight": 0.10
    },

    {
        "user_id": "U06",
        "fitness_level": "beginner",
        "preferred_distance_km": 2.0,
        "distance_weight": 0.25,
        "terrain_weight": 0.10,
        "traffic_weight": 0.15,
        "safety_weight": 0.20,
        "crowd_weight": 0.10,
        "pollution_weight": 0.10,
        "weather_weight": 0.10
    },

    {
        "user_id": "U07",
        "fitness_level": "beginner",
        "preferred_distance_km": 3.0,
        "distance_weight": 0.15,
        "terrain_weight": 0.15,
        "traffic_weight": 0.15,
        "safety_weight": 0.20,
        "crowd_weight": 0.10,
        "pollution_weight": 0.15,
        "weather_weight": 0.10
    },

    {
        "user_id": "U08",
        "fitness_level": "beginner",
        "preferred_distance_km": 2.5,
        "distance_weight": 0.15,
        "terrain_weight": 0.15,
        "traffic_weight": 0.10,
        "safety_weight": 0.20,
        "crowd_weight": 0.10,
        "pollution_weight": 0.15,
        "weather_weight": 0.15
    },


    # =========================
    # INTERMEDIATE USERS
    # =========================

    {
        "user_id": "U09",
        "fitness_level": "intermediate",
        "preferred_distance_km": 4.0,
        "distance_weight": 0.20,
        "terrain_weight": 0.10,
        "traffic_weight": 0.15,
        "safety_weight": 0.20,
        "crowd_weight": 0.10,
        "pollution_weight": 0.15,
        "weather_weight": 0.10
    },

    {
        "user_id": "U10",
        "fitness_level": "intermediate",
        "preferred_distance_km": 5.0,
        "distance_weight": 0.25,
        "terrain_weight": 0.10,
        "traffic_weight": 0.10,
        "safety_weight": 0.15,
        "crowd_weight": 0.10,
        "pollution_weight": 0.15,
        "weather_weight": 0.15
    },

    {
        "user_id": "U11",
        "fitness_level": "intermediate",
        "preferred_distance_km": 4.0,
        "distance_weight": 0.15,
        "terrain_weight": 0.15,
        "traffic_weight": 0.15,
        "safety_weight": 0.20,
        "crowd_weight": 0.10,
        "pollution_weight": 0.15,
        "weather_weight": 0.10
    },

    {
        "user_id": "U12",
        "fitness_level": "intermediate",
        "preferred_distance_km": 5.0,
        "distance_weight": 0.20,
        "terrain_weight": 0.15,
        "traffic_weight": 0.15,
        "safety_weight": 0.15,
        "crowd_weight": 0.10,
        "pollution_weight": 0.10,
        "weather_weight": 0.15
    },

    {
        "user_id": "U13",
        "fitness_level": "intermediate",
        "preferred_distance_km": 6.0,
        "distance_weight": 0.25,
        "terrain_weight": 0.15,
        "traffic_weight": 0.10,
        "safety_weight": 0.15,
        "crowd_weight": 0.10,
        "pollution_weight": 0.15,
        "weather_weight": 0.10
    },

    {
        "user_id": "U14",
        "fitness_level": "intermediate",
        "preferred_distance_km": 4.5,
        "distance_weight": 0.15,
        "terrain_weight": 0.10,
        "traffic_weight": 0.20,
        "safety_weight": 0.20,
        "crowd_weight": 0.10,
        "pollution_weight": 0.15,
        "weather_weight": 0.10
    },

    {
        "user_id": "U15",
        "fitness_level": "intermediate",
        "preferred_distance_km": 5.0,
        "distance_weight": 0.15,
        "terrain_weight": 0.20,
        "traffic_weight": 0.10,
        "safety_weight": 0.15,
        "crowd_weight": 0.10,
        "pollution_weight": 0.15,
        "weather_weight": 0.15
    },

    {
        "user_id": "U16",
        "fitness_level": "intermediate",
        "preferred_distance_km": 6.0,
        "distance_weight": 0.20,
        "terrain_weight": 0.20,
        "traffic_weight": 0.10,
        "safety_weight": 0.15,
        "crowd_weight": 0.10,
        "pollution_weight": 0.10,
        "weather_weight": 0.15
    },


    # =========================
    # ADVANCED USERS
    # =========================

    {
        "user_id": "U17",
        "fitness_level": "advanced",
        "preferred_distance_km": 7.0,
        "distance_weight": 0.25,
        "terrain_weight": 0.15,
        "traffic_weight": 0.10,
        "safety_weight": 0.15,
        "crowd_weight": 0.10,
        "pollution_weight": 0.15,
        "weather_weight": 0.10
    },

    {
        "user_id": "U18",
        "fitness_level": "advanced",
        "preferred_distance_km": 8.0,
        "distance_weight": 0.30,
        "terrain_weight": 0.15,
        "traffic_weight": 0.10,
        "safety_weight": 0.10,
        "crowd_weight": 0.10,
        "pollution_weight": 0.15,
        "weather_weight": 0.10
    },

    {
        "user_id": "U19",
        "fitness_level": "advanced",
        "preferred_distance_km": 10.0,
        "distance_weight": 0.30,
        "terrain_weight": 0.15,
        "traffic_weight": 0.10,
        "safety_weight": 0.10,
        "crowd_weight": 0.10,
        "pollution_weight": 0.10,
        "weather_weight": 0.15
    },

    {
        "user_id": "U20",
        "fitness_level": "advanced",
        "preferred_distance_km": 8.0,
        "distance_weight": 0.20,
        "terrain_weight": 0.20,
        "traffic_weight": 0.10,
        "safety_weight": 0.15,
        "crowd_weight": 0.10,
        "pollution_weight": 0.10,
        "weather_weight": 0.15
    },

    {
        "user_id": "U21",
        "fitness_level": "advanced",
        "preferred_distance_km": 9.0,
        "distance_weight": 0.25,
        "terrain_weight": 0.20,
        "traffic_weight": 0.10,
        "safety_weight": 0.10,
        "crowd_weight": 0.10,
        "pollution_weight": 0.10,
        "weather_weight": 0.15
    },

    {
        "user_id": "U22",
        "fitness_level": "advanced",
        "preferred_distance_km": 7.0,
        "distance_weight": 0.20,
        "terrain_weight": 0.10,
        "traffic_weight": 0.15,
        "safety_weight": 0.15,
        "crowd_weight": 0.15,
        "pollution_weight": 0.10,
        "weather_weight": 0.15
    },

    {
        "user_id": "U23",
        "fitness_level": "advanced",
        "preferred_distance_km": 10.0,
        "distance_weight": 0.30,
        "terrain_weight": 0.20,
        "traffic_weight": 0.10,
        "safety_weight": 0.10,
        "crowd_weight": 0.10,
        "pollution_weight": 0.10,
        "weather_weight": 0.10
    },

    {
        "user_id": "U24",
        "fitness_level": "advanced",
        "preferred_distance_km": 8.0,
        "distance_weight": 0.20,
        "terrain_weight": 0.15,
        "traffic_weight": 0.15,
        "safety_weight": 0.15,
        "crowd_weight": 0.10,
        "pollution_weight": 0.15,
        "weather_weight": 0.10
    }
]


# --------------------------------------------------
# Create DataFrame
# --------------------------------------------------

df = pd.DataFrame(profiles)

weight_columns = [
    "distance_weight",
    "terrain_weight",
    "traffic_weight",
    "safety_weight",
    "crowd_weight",
    "pollution_weight",
    "weather_weight"
]

# --------------------------------------------------
# Validation
# --------------------------------------------------

df["weight_sum"] = df[weight_columns].sum(axis=1)

if not all(abs(df["weight_sum"] - 1.0) < 1e-6):
    raise ValueError("Some user weights do not sum to 1.")

df.drop(columns=["weight_sum"], inplace=True)

# --------------------------------------------------
# Save
# --------------------------------------------------

output_path = "data/processed/user_profiles.csv"

os.makedirs(os.path.dirname(output_path), exist_ok=True)

df.to_csv(output_path, index=False)

print("User profiles created successfully.")
print(f"Shape: {df.shape}")
print(f"Saved to: {output_path}")

print("\nFitness level distribution:")
print(df["fitness_level"].value_counts())

print("\nWeight sums:")
print(df[weight_columns].sum(axis=1))