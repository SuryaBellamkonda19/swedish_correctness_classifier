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

# Model Evaluation Results

## Final Model
- Encoder: AI-Sweden-Models/ModernBERT-large
- Regressor: StandardScaler + SVR (RBF kernel)
- SVR C: 1.0
- SVR gamma: scale
- Training examples: 478
- Embedding dimensions: 1024

## Official Test Evaluation
- Test examples: 120
- Spearman correlation: 0.528
- ROC-AUC: 0.783
- Execution time: 38.8 seconds
- Throughput: 186 samples/minute

## Cross-validation
- Strategy: 5-fold GroupKFold
- Best configuration: SVR RBF, C=1.0
- Mean Spearman: 0.5791
- Mean ROC-AUC: 0.8376

## Notes
The final model matches the baseline predictive metrics
and achieves higher throughput on the local evaluation machine.