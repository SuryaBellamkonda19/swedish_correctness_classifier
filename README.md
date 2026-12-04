---
language:
  - sv
tags:
  - Swedish
  - NLP
  - grammatical-correctness
  - ModernBERT
  - SVR
  - text-scoring
pipeline_tag: text-classification
---

# Swedish Grammatical Correctness Classifier

## Overview

This project implements a machine learning model that estimates the grammatical correctness of Swedish sentences.

The model produces a continuous score between 0 and 1, where higher values indicate greater estimated grammatical correctness.

## Model Architecture

The model uses a two-stage architecture:

1. **Text Encoder:** AI Sweden's ModernBERT-large generates contextual sentence embeddings.
2. **Regression Model:** StandardScaler followed by Support Vector Regression (SVR) with an RBF kernel predicts the correctness score.

The final SVR model was trained using 478 training examples and 1024-dimensional sentence embeddings.

Base encoder: [AI-Sweden-Models/ModernBERT-large](https://huggingface.co/AI-Sweden-Models/ModernBERT-large)

## Training and Experiments

- Training examples: 478
- Validation strategy: 5-fold GroupKFold
- Embedding dimension: 1024
- Regressor: SVR with RBF kernel
- SVR C: 1.0
- SVR gamma: scale
- Feature scaling: StandardScaler

## Evaluation Results

Evaluation was performed on 120 test examples.

| Metric | Result |
|---|---:|
| Spearman correlation | 0.528 |
| ROC-AUC | 0.783 |
| Execution time | 38.8 seconds |
| Throughput | 186 samples/minute |

Execution time includes model loading and prediction on the evaluation machine. Throughput is hardware-dependent.

## Files

- `svr_final.joblib`: Trained scikit-learn regression pipeline.
- `predict.py`: JSONL inference script.
- `requirements.txt`: Python dependencies.

## Inference

The model requires the ModernBERT-large encoder to generate embeddings before applying the trained SVR pipeline.

Example input:

```json
{"id": 1, "text": "Jag tycker om att läsa böcker."}
```

Expected output:

```json
{"id": 1, "score": 0.92}
```

Run:

```bash
python predict.py --input data/test.jsonl --output scores.jsonl
```

Scores are clipped to the range [0, 1].

## Limitations

- The training dataset is relatively small.
- Performance may vary across sentence types, writing styles, and domains.
- The model estimates grammatical correctness and should not be treated as a complete linguistic analysis system.
- Evaluation results depend on the evaluation hardware.

## Intended Use

This model is intended for research and experimentation involving Swedish grammatical correctness assessment and NLP.

## License

No license has been declared yet. Please check the licensing and redistribution permissions of the underlying encoder and training data before assigning one.