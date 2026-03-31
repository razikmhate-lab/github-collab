"""
model.py - GraphSAGE model for link prediction.

Architecture:
  - GraphSAGE encoder: 2 layers that learn node embeddings from the graph
  - Link predictor: MLP that takes two node embeddings and predicts if they're connected
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class GraphSAGEEncoder(nn.Module):
    """Two-layer GraphSAGE that produces node embeddings."""

    def __init__(self, in_channels, hidden_channels=128, out_channels=64, dropout=0.3):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, x, edge_index):
        # layer 1
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        # layer 2
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        return x


class LinkPredictor(nn.Module):
    """MLP that predicts whether two nodes should be connected."""

    def __init__(self, embed_dim=64, hidden=64):
        super().__init__()
        # takes concat of two embeddings -> single score
        self.layers = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, 1),
        )

    def forward(self, z_u, z_v):
        combined = torch.cat([z_u, z_v], dim=-1)
        return self.layers(combined).squeeze(-1)


class DevMatchGNN(nn.Module):
    """
    Full model: GraphSAGE encoder + link predictor.
    
    Used for training (link prediction) and inference (find collaborators).
    """

    def __init__(self, in_channels, hidden_channels=128, out_channels=64, dropout=0.3):
        super().__init__()
        self.encoder = GraphSAGEEncoder(in_channels, hidden_channels, out_channels, dropout)
        self.predictor = LinkPredictor(out_channels)

    def encode(self, x, edge_index):
        """Get embeddings for all nodes."""
        return self.encoder(x, edge_index)

    def predict_links(self, z, edge_label_index):
        """Predict link scores for given node pairs."""
        src, dst = edge_label_index[0], edge_label_index[1]
        return self.predictor(z[src], z[dst])

    def forward(self, x, edge_index, edge_label_index):
        z = self.encode(x, edge_index)
        return self.predict_links(z, edge_label_index)
