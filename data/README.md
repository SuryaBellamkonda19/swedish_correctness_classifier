---
language:
  - sv
pretty_name: Swedish Grammatical Correctness Dataset
tags:
  - Swedish
  - NLP
  - grammatical-correctness
  - text-scoring
size_categories:
  - n<1K
---

# Swedish Grammatical Correctness Dataset

## Overview

This dataset contains Swedish sentences annotated with grammatical correctness scores. It is designed to support the development and evaluation of machine learning models for sentence-level grammatical quality assessment.

## Dataset Information

- Language: Swedish
- Number of training examples: 478
- Format: JSONL
- Task: Grammatical correctness scoring

## Data Fields

| Field | Description |
|---|---|
| `id` | Unique example identifier |
| `text` | Swedish sentence |
| `score` | Numerical grammatical correctness score |
| `label` | Correctness category |
| `error` | Error description, when available |
| `group` | Group identifier used for grouped validation |

## Dataset Structure

Each line represents one training example.

Example:

```json
{
  "id": 1,
  "text": "Jag tycker om att läsa böcker.",
  "score": 1.0,
  "label": 1,
  "error": null,
  "group": "example_group"
}
```

The example illustrates the expected structure; it is not necessarily an exact record from the dataset.

## Intended Use

This dataset is intended for research and experimentation involving Swedish natural language processing, grammatical correctness assessment and regression-based text scoring.

## Limitations

- The dataset contains a relatively small number of examples.
- It may not represent all Swedish dialects, writing styles or linguistic contexts.
- Model performance may vary on sentences outside the dataset's distribution.

## Related Model

[Swedish Grammatical Correctness Classifier](https://huggingface.co/SuryaBellamkonda/swedish-correctness-classifier)

## Data Provenance and License

This dataset is part of the Swedish grammatical correctness classifier project. The original data provenance and redistribution permissions should be verified before assigning a license or making claims about unrestricted reuse.