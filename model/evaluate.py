"""
evaluate.py - Evaluate the trained model and generate plots.

Usage:
    python -m model.evaluate

Generates: results/roc_curve.png, results/precision_recall.png, results/confusion_matrix.png
"""

import os
import sys
import json
import random
import numpy as np

import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve,
    accuracy_score, f1_score, confusion_matrix,
    classification_report,
)
from torch_geometric.transforms import RandomLinkSplit

from model.dataset import load_graph
from model.model import DevMatchGNN


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def get_predictions(model, data, device):
    """Run model and return ground truth labels + predicted probabilities."""
    model.eval()
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    edge_label_index = data.edge_label_index.to(device)

    logits = model(x, edge_index, edge_label_index)
    probs = torch.sigmoid(logits).cpu().numpy()
    labels = data.edge_label.cpu().numpy()
    return labels, probs


def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ROOT = os.path.join(os.path.dirname(__file__), '..')
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)

    # check if model exists
    model_path = os.path.join(ROOT, 'saved_models', 'best_model.pth')
    if not os.path.exists(model_path):
        print("Error: No trained model found. Run train.py first!")
        sys.exit(1)

    # load data and split (same seed = same split as training)
    print("Loading data...")
    data = load_graph()

    splitter = RandomLinkSplit(
        num_val=0.05, num_test=0.10,
        is_undirected=True,
        add_negative_train_samples=True,
        neg_sampling_ratio=1.0,
    )
    _, _, test_data = splitter(data)

    # load model
    print("Loading model...")
    model = DevMatchGNN(in_channels=data.x.size(1))
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model = model.to(device)

    # get predictions
    labels, probs = get_predictions(model, test_data, device)
    preds = (probs >= 0.5).astype(int)

    # ---- Print metrics ----
    auc = roc_auc_score(labels, probs)
    ap = average_precision_score(labels, probs)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds)

    print(f"\n--- Test Results ---")
    print(f"  AUC-ROC:  {auc:.4f}")
    print(f"  Avg Prec: {ap:.4f}")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  F1 Score: {f1:.4f}")
    print(f"\n{classification_report(labels, preds, target_names=['No Link', 'Link'])}")

    # save metrics to json
    metrics = {'auc': auc, 'ap': ap, 'accuracy': acc, 'f1': f1}
    with open(os.path.join(ROOT, 'results', 'evaluation_report.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    # ---- Plot ROC curve ----
    fpr, tpr, _ = roc_curve(labels, probs)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'GNN (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT, 'results', 'roc_curve.png'), dpi=150)
    plt.close()

    # ---- Plot Precision-Recall curve ----
    prec, rec, _ = precision_recall_curve(labels, probs)
    plt.figure(figsize=(7, 5))
    plt.plot(rec, prec, 'r-', linewidth=2, label=f'GNN (AP = {ap:.4f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT, 'results', 'precision_recall.png'), dpi=150)
    plt.close()

    # ---- Plot confusion matrix ----
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Link', 'Link'],
                yticklabels=['No Link', 'Link'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT, 'results', 'confusion_matrix.png'), dpi=150)
    plt.close()

    print("Plots saved to results/")


if __name__ == '__main__':
    main()
