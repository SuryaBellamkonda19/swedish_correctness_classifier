
import argparse
import json
import numpy as np
import torch
import joblib

from pathlib import Path
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel
from huggingface_hub import hf_hub_download

# Pretrained encoder
MODEL = "AI-Sweden-Models/ModernBERT-large"

# Published regression model
MODEL_REPO = "SuryaBellamkonda/swedish-correctness-classifier"
MODEL_FILENAME = "svr_final.joblib"

device = "cuda" if torch.cuda.is_available() else "cpu"


def load_encoder():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    return tok, model


def load_regressor():
    """Download and load the trained SVR model from Hugging Face."""
    model_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILENAME,
        repo_type="model"
    )
    return joblib.load(model_path)


@torch.no_grad()
def embed(texts, tok, model, batch_size=16):
    collate = lambda b: tok(
        b,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    out = []

    for enc in DataLoader(texts, batch_size=batch_size, collate_fn=collate):
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)

        h = model(
            input_ids=ids,
            attention_mask=mask
        ).last_hidden_state.float()

        m = mask.unsqueeze(-1).float()

        # Mean pooling over real tokens only
        out.append(((h * m).sum(1) / m.sum(1)).cpu())

    return torch.cat(out).numpy()


def main():
    parser = argparse.ArgumentParser(
        description="Score Swedish texts for grammatical correctness (0 = poor, 1 = good)."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="JSONL with one {'id', 'text'} per line"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="JSONL to write one {'id', 'score'} per line"
    )

    args = parser.parse_args()

    # Load input JSONL
    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    if not rows:
        raise ValueError("Input file contains no examples.")

    # Load pretrained encoder and published SVR model
    print("Loading ModernBERT encoder...")
    tok, encoder = load_encoder()

    print("Downloading/loading SVR model from Hugging Face...")
    regressor = load_regressor()

    # Generate embeddings and predict scores
    texts = [r["text"] for r in rows]

    embeddings = embed(texts, tok, encoder)

    scores = np.clip(
        regressor.predict(embeddings),
        0,
        1
    )

    # Write JSONL predictions
    with open(args.output, "w", encoding="utf-8") as f:
        for row, score in zip(rows, scores):
            f.write(
                json.dumps({
                    "id": row["id"],
                    "score": float(score)
                }) + "\n"
            )

    print(f"Successfully generated {len(scores)} predictions.")
    print(f"Output saved to: {args.output}")


if __name__ == "__main__":
    main()
