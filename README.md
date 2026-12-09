# P-GRA – Personalized Graph Route Advisor

### A GNN-Based Personalized Multi-Criteria Walking Route Recommendation System

## Overview

P-GRA (Personalized Graph Route Advisor) is a graph-based route recommendation system that combines Graph Neural Networks (GNNs) with A* search to generate personalized walking routes.

Unlike conventional shortest-distance routing systems, P-GRA considers multiple factors such as distance, terrain difficulty, estimated traffic, pedestrian safety, crowd density, air pollution, and weather conditions.

The system learns graph-aware road representations and predicts personalized edge costs based on user preferences and environmental conditions to recommend suitable routes across the Chennai road network.

## Key Features

- **Graph-Based Road Network:** Models Chennai's pedestrian road network using OpenStreetMap.
- **Graph Representation Learning:** Uses Graph Convolutional Networks (GCN) to learn 64-dimensional node representations.
- **Personalized Route Recommendation:** Adapts route costs according to individual user preferences.
- **Multi-Criteria Cost Modeling:** Considers distance, terrain, traffic, safety, crowd density, pollution, and weather.
- **GNN-Based Edge Cost Prediction:** Predicts personalized edge costs using graph embeddings, edge features, user preferences, and environmental features.
- **A* Route Optimization:** Uses predicted edge costs with A* search to identify routes with the lowest accumulated personalized cost.

## Technology Stack


- **Programming Language:** Python
- **Graph Learning:** PyTorch Geometric
- **Road Network:** OpenStreetMap, OSMnx
- **Elevation Data:** OpenTopography (SRTM GL1)
- **Pollution Data:** OpenAQ
- **Weather Data:** Open-Meteo
- **Route Optimization:** A* Search

## System Architecture

The proposed framework consists of six major stages:

1. **Road Graph Construction:** Constructs a graph representing Chennai's road network, with intersections as nodes and road segments as edges.
2. **Graph Representation Learning:** Applies GNN message passing to generate 64-dimensional node embeddings.
3. **Personalized Edge Cost Modeling:** Combines user preference weights with geographical, safety, and environmental factors.
4. **GNN-Based Cost Prediction:** Uses source and destination node embeddings, edge features, user preferences, and environmental features to predict personalized edge costs.
5. **A* Search:** Uses the predicted personalized edge costs to find an optimal route.
6. **Route Recommendation:** Produces a recommended route along with distance, personalized cost, and relevant route attributes.

## Dataset Details

The system uses multiple data sources to construct a multi-criteria pedestrian road network.

- **Road Network:** OpenStreetMap – 3,953 nodes and 10,490 edges.
- **Elevation:** OpenTopography (SRTM GL1) – 3,953 node elevation values.
- **Pollution:** OpenAQ (Velachery CPCB station) – 326 daily records.
- **Weather:** Open-Meteo Historical API – 365 daily records.
- **Points of Interest:** OpenStreetMap – 654 POIs.
- **User Profiles:** Synthetic dataset – 24 users.
- **Route Scenarios:** 600 scenarios generated using the graph, user profiles and environmental conditions.

### Graph Features

**Node Features:**
- Latitude and longitude
- Street count
- Elevation

**Edge Features:**
- Length
- Terrain difficulty
- Traffic proxy
- Safety proxy
- Crowd-density proxy

Pollution and weather conditions are also incorporated into personalized edge-cost estimation.

## Model Architecture

The proposed GNN-based model learns graph representations and performs regression to estimate personalized edge costs.

- Generates 64-dimensional node embeddings through graph message passing.
- Combines source and destination node embeddings with edge, user preference, and environmental features.
- Processes 142 input features through fully connected layers.
- Predicts a single personalized edge-cost value.

The predicted edge costs are subsequently used by the A* search algorithm for route optimization.

## Model Evaluation

The GNN model was evaluated using regression metrics.

### Five-Fold Cross-Validation Results

- **R² Score:** 0.91079 ± 0.02172
- **MAE:** 0.01533 ± 0.00216
- **RMSE:** 0.02133 ± 0.00249

### Held-Out Evaluation

- **R² Score:** 0.8838
- **MAE:** 0.01894
- **RMSE:** 0.02568

The five-fold validation results demonstrate the model's performance in predicting personalized edge costs across different scenario-level data splits.

**Note: **The evaluation metrics measure edge-cost prediction performance, not route-level accuracy.

 Project Structure

- **data/** – Contains datasets and processed features.
- **graphs/** – Stores constructed road network graphs.
- **outputs/** – Contains model outputs and generated results.
- **scripts/** – Contains Python scripts for data processing and model implementation.
- **.gitignore** – Specifies files and folders excluded from Git tracking.
- **README.md** – Project documentation.
- **OSMnx.docx** – OSMnx-related documentation.


## Future Enhancements

- Integrate real-time traffic and environmental information.
- Improve personalization using user feedback.
- Develop an interactive route visualization interface.
- Extend the system to support additional cities and road networks.

