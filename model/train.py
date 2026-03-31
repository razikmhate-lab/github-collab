"""
train.py - Train the GNN model for link prediction.

Usage:
    python -m model.train                  # full training (200 epochs)
    python -m model.train --epochs 10      # quick test
"""

import os
import argparse
import json
import time
import random
import numpy as np

import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score
from torch_geometric.transforms import RandomLinkSplit

from model.dataset import load_graph
from model.model import DevMatchGNN


# ---- Helper functions ----

def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    """Use GPU if available, otherwise CPU."""
    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        return torch.device('cuda')
    print("Using CPU")
    return torch.device('cpu')


def split_edges(data, val_ratio=0.05, test_ratio=0.10):
    """
    Split edges into train/val/test for link prediction.
    Hides some edges and creates negative samples.
    """
    splitter = RandomLinkSplit(
        num_val=val_ratio,
        num_test=test_ratio,
        is_undirected=True,
        add_negative_train_samples=True,
        neg_sampling_ratio=1.0,
    )
    train_data, val_data, test_data = splitter(data)

    print(f"  Train edges: {train_data.edge_label.size(0)}")
    print(f"  Val edges:   {val_data.edge_label.size(0)}")
    print(f"  Test edges:  {test_data.edge_label.size(0)}")

    return train_data, val_data, test_data


# ---- Training & evaluation ----

def train_one_epoch(model, optimizer, data, device):
    """Run one training step."""
    model.train()
    optimizer.zero_grad()

    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    edge_label_index = data.edge_label_index.to(device)
    edge_label = data.edge_label.to(device)

    logits = model(x, edge_index, edge_label_index)
    loss = F.binary_cross_entropy_with_logits(logits, edge_label)

    loss.backward()
    optimizer.step()

    return loss.item()


@torch.no_grad()
def evaluate(model, data, device):
    """Compute AUC and AP on a given split."""
    model.eval()

    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    edge_label_index = data.edge_label_index.to(device)
    labels = data.edge_label.cpu().numpy()

    logits = model(x, edge_index, edge_label_index)
    probs = torch.sigmoid(logits).cpu().numpy()

    auc = roc_auc_score(labels, probs)
    ap = average_precision_score(labels, probs)
    return auc, ap


def save_training_plot(history, save_path):
    """Save loss and AUC curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history['loss'], 'b-')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.grid(True, alpha=0.3)

    ax2.plot(history['val_auc'], 'g-', label='AUC')
    ax2.plot(history['val_ap'], 'r-', label='AP')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Score')
    ax2.set_title('Validation Metrics')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ---- Main training loop ----

def main(args):
    set_seed(args.seed)
    device = get_device()

    # load data
    print("\n--- Loading data ---")
    data = load_graph()
    print("Splitting edges...")
    train_data, val_data, test_data = split_edges(data)

    # create model
    print(f"\n--- Model ---")
    model = DevMatchGNN(
        in_channels=data.x.size(1),
        hidden_channels=args.hidden,
        out_channels=args.embed_dim,
        dropout=args.dropout,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {num_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    # training loop
    print(f"\n--- Training ({args.epochs} epochs) ---")
    history = {'loss': [], 'val_auc': [], 'val_ap': []}
    best_auc = 0.0
    patience_left = args.patience

    ROOT = os.path.join(os.path.dirname(__file__), '..')
    os.makedirs(os.path.join(ROOT, 'saved_models'), exist_ok=True)
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)

    start = time.time()

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, optimizer, train_data, device)
        auc, ap = evaluate(model, val_data, device)

        history['loss'].append(loss)
        history['val_auc'].append(auc)
        history['val_ap'].append(ap)

        # print every 10 epochs
        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:>3d} | Loss: {loss:.4f} | Val AUC: {auc:.4f} | Val AP: {ap:.4f}")

        # save best model
        if auc > best_auc:
            best_auc = auc
            patience_left = args.patience
            torch.save(model.state_dict(), os.path.join(ROOT, 'saved_models', 'best_model.pth'))
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"  Early stopping at epoch {epoch}")
                break

    elapsed = time.time() - start

    # final test evaluation
    model.load_state_dict(torch.load(os.path.join(ROOT, 'saved_models', 'best_model.pth'), weights_only=True))
    test_auc, test_ap = evaluate(model, test_data, device)

    print(f"\n--- Results ---")
    print(f"  Best val AUC: {best_auc:.4f}")
    print(f"  Test AUC:     {test_auc:.4f}")
    print(f"  Test AP:      {test_ap:.4f}")
    print(f"  Time:         {elapsed:.1f}s")

    # save plots and history
    save_training_plot(history, os.path.join(ROOT, 'results', 'training_curves.png'))
    with open(os.path.join(ROOT, 'results', 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print(f"  Saved: saved_models/best_model.pth, results/training_curves.png")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train DevMatch GNN')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--embed-dim', type=int, default=64)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    main(parser.parse_args())
