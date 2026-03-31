# DevMatch - GNN Based Developer Recommendation System

Uses Graph Neural Networks to predict developer collaborations on GitHub.

## What it does

Takes the GitHub social network (who follows whom) and uses a **GraphSAGE** model to predict which developers would make good collaborators — this is a **link prediction** task.

Includes a Flask web app where you can enter a user ID and get real-time recommendations from the trained model.

## Dataset

**MUSAE GitHub Social Network** (Stanford SNAP)
- 37,700 developer nodes
- 289,003 mutual follower edges  
- Binary features based on location, repos, employer
- Labels: web developer (0) or ML developer (1)

## Project Structure

```
github-collab/
├── data/                      # MUSAE dataset files
├── model/                     # GNN model code
│   ├── dataset.py             # Load data into PyG format
│   ├── model.py               # GraphSAGE + link predictor
│   ├── train.py               # Training loop
│   └── evaluate.py            # Metrics and plots
├── templates/
│   └── index.html             # Web UI
├── static/
│   ├── style.css
│   └── script.js
├── app.py                     # Flask web server
├── requirements.txt
└── README.md
```

## How to run

```bash
# install dependencies
pip install -r requirements.txt

# train the model
python -m model.train

# evaluate and generate plots
python -m model.evaluate

# start the web app
python app.py
# then open http://localhost:5000
```

## Model

- **GraphSAGE** encoder (2 layers: input → 128 → 64)
- **MLP link predictor** (concatenates two node embeddings → predicts link)
- Loss: Binary Cross-Entropy
- Optimizer: Adam (lr=0.01)
- Early stopping on validation AUC (patience=20)

## Results

Smoke test (5 epochs): **0.88 AUC** on test set.
