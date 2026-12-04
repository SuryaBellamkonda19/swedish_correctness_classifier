import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

# Make the project root importable
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from predict import load_encoder, embed

SEED = 42
np.random.seed(SEED)

DATA_PATH = ROOT / "data" / "train.jsonl"
CACHE_PATH = ROOT / "data" / "train_embeddings.npz"

# --------------------------------------------------
# 1. Load training data
# --------------------------------------------------

with open(DATA_PATH, encoding="utf-8") as file:
    rows = [json.loads(line) for line in file]

texts = [row["text"] for row in rows]
scores = np.array([row["score"] for row in rows])
labels = np.array([row["label"] for row in rows])
groups = np.array([row["group"] for row in rows])

print("Training examples:", len(rows))
print("Unique groups:", len(np.unique(groups)))

# --------------------------------------------------
# 2. Generate or load embeddings
# --------------------------------------------------

if CACHE_PATH.exists():
    print("\nLoading cached embeddings...")
    X = np.load(CACHE_PATH)["embeddings"]
else:
    print("\nExtracting ModernBERT embeddings...")

    tokenizer, encoder = load_encoder()
    X = embed(texts, tokenizer, encoder)

    np.savez_compressed(CACHE_PATH, embeddings=X)

print("Embedding shape:", X.shape)

# --------------------------------------------------
# 3. Define regression models
# --------------------------------------------------

models = {
    "SVR_RBF_C1": make_pipeline(
        StandardScaler(),
        SVR(kernel="rbf", C=1.0)
    ),

    "SVR_RBF_C10": make_pipeline(
        StandardScaler(),
        SVR(kernel="rbf", C=10.0)
    ),

    "SVR_RBF_C0.1": make_pipeline(
        StandardScaler(),
        SVR(kernel="rbf", C=0.1)
    ),

    "SVR_LINEAR": make_pipeline(
        StandardScaler(),
        SVR(kernel="linear", C=1.0)
    ),

    "RIDGE": make_pipeline(
        StandardScaler(),
        Ridge(alpha=1.0)
    )
}

# --------------------------------------------------
# 4. Group-aware cross-validation
# --------------------------------------------------

cv = GroupKFold(n_splits=5)

results = []

for name, model in models.items():

    print(f"\nEvaluating: {name}")

    predictions = cross_val_predict(
        model,
        X,
        scores,
        cv=cv,
        groups=groups,
        method="predict",
        n_jobs=1
    )

    predictions = np.clip(predictions, 0, 1)

    spearman = spearmanr(scores, predictions).statistic

    roc_auc = roc_auc_score(
        labels == "good",
        predictions
    )

    results.append({
        "Model": name,
        "Spearman": spearman,
        "ROC-AUC": roc_auc
    })

    print(f"Spearman: {spearman:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")

# --------------------------------------------------
# 5. Display results
# --------------------------------------------------

print("\n========== MODEL COMPARISON ==========")

results.sort(
    key=lambda item: item["Spearman"],
    reverse=True
)

for result in results:
    print(
        f"{result['Model']:15} "
        f"Spearman: {result['Spearman']:.4f} "
        f"ROC-AUC: {result['ROC-AUC']:.4f}"
    )

# Save results
import pandas as pd

pd.DataFrame(results).to_csv(
    ROOT / "model_comparison.csv",
    index=False
)

print("\nResults saved to model_comparison.csv")