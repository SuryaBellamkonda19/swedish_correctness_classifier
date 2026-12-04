import json
import joblib
import numpy as np

from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parents[1]

SEED = 42
np.random.seed(SEED)

# Load training data
with open(ROOT / "data" / "train.jsonl", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

scores = np.array([row["score"] for row in rows])

# Load previously generated embeddings
X = np.load(
    ROOT / "data" / "train_embeddings.npz"
)["embeddings"]

# Final model configuration
final_model = make_pipeline(
    StandardScaler(),
    SVR(
        kernel="rbf",
        C=1.0,
        gamma="scale"
    )
)

# Train on all available training examples
final_model.fit(X, scores)

# Save final model
output_path = ROOT / "models" / "svr_final.joblib"

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(final_model, output_path)

print("Final model trained successfully!")
print("Training examples:", len(scores))
print("Embedding dimensions:", X.shape[1])
print("Saved model:", output_path)