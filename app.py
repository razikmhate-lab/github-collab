"""
app.py - Flask web server for the DevMatch demo.

Loads the trained GNN model and serves a simple web interface
where you can enter a user ID and get collaborator recommendations.
"""

import os
import json
import random
import torch
import numpy as np
from flask import Flask, render_template, jsonify, request

from model.dataset import load_graph
from model.model import DevMatchGNN
from torch_geometric.transforms import RandomLinkSplit

app = Flask(__name__)

# --- Load model and data at startup ---
print("Loading graph data...")
data = load_graph()

# split edges (same seed as training so we get the same split)
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

splitter = RandomLinkSplit(
    num_val=0.05, num_test=0.10,
    is_undirected=True,
    add_negative_train_samples=True,
    neg_sampling_ratio=1.0,
)
train_data, _, _ = splitter(data)

# load trained model
MODEL_PATH = os.path.join('saved_models', 'best_model.pth')
model = DevMatchGNN(in_channels=data.x.size(1))

if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    print("Model loaded successfully!")
else:
    print(f"WARNING: No trained model found at {MODEL_PATH}")
    print("Run 'python -m model.train' first for real predictions.")

model.eval()

# precompute all node embeddings once
with torch.no_grad():
    all_embeddings = model.encode(train_data.x, train_data.edge_index)


# --- Routes ---

@app.route('/')
def home():
    return render_template('index.html', num_nodes=data.num_nodes)


@app.route('/api/recommend', methods=['POST'])
def recommend():
    """Given a user_id, return top-K recommended collaborators."""
    body = request.get_json()
    user_id = int(body.get('user_id', 0))
    top_k = int(body.get('top_k', 5))

    if user_id < 0 or user_id >= data.num_nodes:
        return jsonify({'error': f'User ID must be between 0 and {data.num_nodes - 1}'}), 400

    with torch.no_grad():
        user_emb = all_embeddings[user_id].unsqueeze(0)  # (1, D)

        # compute similarity with all other nodes
        scores = model.predictor(
            user_emb.expand(data.num_nodes, -1),
            all_embeddings
        )
        probs = torch.sigmoid(scores)

        # exclude self
        probs[user_id] = -1

        # get top-K
        top_scores, top_ids = torch.topk(probs, top_k)

    # build response
    dev_type = {0: 'Web Developer', 1: 'ML Developer'}
    recommendations = []
    for i in range(top_k):
        node_id = top_ids[i].item()
        recommendations.append({
            'user_id': node_id,
            'score': round(top_scores[i].item(), 4),
            'type': dev_type.get(data.y[node_id].item(), 'Unknown'),
        })

    user_info = {
        'user_id': user_id,
        'type': dev_type.get(data.y[user_id].item(), 'Unknown'),
    }

    return jsonify({'user': user_info, 'recommendations': recommendations})


@app.route('/api/stats')
def stats():
    """Return basic graph statistics."""
    return jsonify({
        'total_nodes': data.num_nodes,
        'total_edges': data.edge_index.size(1) // 2,
        'web_devs': int((data.y == 0).sum().item()),
        'ml_devs': int((data.y == 1).sum().item()),
        'num_features': data.x.size(1),
    })


if __name__ == '__main__':
    app.run(debug=True, port=5000)
