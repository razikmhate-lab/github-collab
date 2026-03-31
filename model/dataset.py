"""
dataset.py - Load the MUSAE GitHub dataset and convert it to PyG format.

Dataset: MUSAE GitHub Social Network (Stanford SNAP)
- musae_git_edges.csv    -> edge list (who follows whom)
- musae_git_target.csv   -> node labels (web dev or ML dev)
- musae_git_features.json -> node features (binary feature indices)
"""

import os
import json
import pandas as pd
import torch
from torch_geometric.data import Data

# paths to dataset files
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
EDGES_FILE = os.path.join(DATA_DIR, 'musae_git_edges.csv')
TARGETS_FILE = os.path.join(DATA_DIR, 'musae_git_target.csv')
FEATURES_FILE = os.path.join(DATA_DIR, 'musae_git_features.json')


def load_graph():
    """Load the full graph and return a PyG Data object."""

    # --- Load edges ---
    edges_df = pd.read_csv(EDGES_FILE)
    source = torch.tensor(edges_df['id_1'].values, dtype=torch.long)
    target = torch.tensor(edges_df['id_2'].values, dtype=torch.long)

    # make it undirected (add both directions)
    edge_index = torch.stack([
        torch.cat([source, target]),
        torch.cat([target, source]),
    ], dim=0)

    # --- Load node features ---
    # features.json maps each node to a list of "active" feature indices
    # we convert this to a binary matrix (1 if feature is active, 0 otherwise)
    with open(FEATURES_FILE, 'r') as f:
        features_dict = json.load(f)

    num_nodes = max(int(k) for k in features_dict.keys()) + 1
    max_feature = max(idx for indices in features_dict.values() for idx in indices)
    num_features = max_feature + 1

    x = torch.zeros(num_nodes, num_features)
    for node_id, feature_indices in features_dict.items():
        x[int(node_id), feature_indices] = 1.0

    # --- Load labels ---
    # ml_target: 0 = web developer, 1 = ML developer
    target_df = pd.read_csv(TARGETS_FILE).sort_values('id')
    y = torch.tensor(target_df['ml_target'].values, dtype=torch.long)

    # build the PyG data object
    data = Data(x=x, edge_index=edge_index, y=y, num_nodes=num_nodes)

    print(f"Graph loaded: {num_nodes} nodes, {edge_index.size(1)} edges, {num_features} features")
    print(f"  Web devs: {(y == 0).sum().item()}, ML devs: {(y == 1).sum().item()}")

    return data


if __name__ == '__main__':
    data = load_graph()
    print(data)
