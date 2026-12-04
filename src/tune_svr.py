import json
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]

# Load dataset
with open(ROOT / "data" / "train.jsonl", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

scores = np.array([r["score"] for r in rows])
labels = np.array([r["label"] for r in rows])
groups = np.array([r["group"] for r in rows])

# Reuse embeddings from previous experiment
embedding_file = ROOT / "data" / "train_embeddings.npz"

X = np.load(embedding_file)["embeddings"]

cv = GroupKFold(n_splits=5)

results = []

# Hyperparameter combinations
for C in [0.5, 1, 2, 5, 10]:
    for gamma in ["scale", "auto"]:

        model = make_pipeline(
            StandardScaler(),
            SVR(
                kernel="rbf",
                C=C,
                gamma=gamma
            )
        )

        predictions = cross_val_predict(
            model,
            X,
            scores,
            cv=cv,
            groups=groups,
            n_jobs=1
        )

        predictions = np.clip(predictions, 0, 1)

        spearman = spearmanr(
            scores,
            predictions
        ).statistic

        auc = roc_auc_score(
            labels == "good",
            predictions
        )

        results.append({
            "C": C,
            "gamma": gamma,
            "Spearman": spearman,
            "ROC-AUC": auc
        })

        print(
            f"C={C}, gamma={gamma}, "
            f"Spearman={spearman:.4f}, "
            f"ROC-AUC={auc:.4f}"
        )

# Sort by Spearman
results.sort(
    key=lambda x: x["Spearman"],
    reverse=True
)

output = pd.DataFrame(results)

output.to_csv(
    ROOT / "svr_tuning_results.csv",
    index=False
)

print("\nBEST CONFIGURATION")
print(output.head(5).to_string(index=False))