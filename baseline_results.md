# Baseline Experiment Results

## Model
AI-Sweden-Models/ModernBERT-large

## Regression Algorithm
Support Vector Regression (SVR)

## Training Dataset
478 examples

## Evaluation Dataset
120 examples

## Evaluation Results

| Metric | Result |
|---|---:|
| Spearman Correlation | 0.528 |
| ROC-AUC | 0.783 |
| Execution Time | 76.8 seconds |
| Samples per Minute | 94 |

## Observations

The baseline implementation successfully trained
on all 478 training examples.

The evaluation results reproduced the official
reference Spearman and ROC-AUC scores.

Inference speed was lower than the reference,
possibly due to hardware differences.