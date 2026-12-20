# Scoutium Talent Prediction

## Project Overview

An end-to-end machine learning project designed to predict football player potential based on scout evaluations and player attribute scores.

The model classifies players into two categories:

- **Average:** Players with average potential.
- **Highlighted:** Players identified as promising talents by scouts.

## Dataset

- Player attribute records: 10,730
- Potential label records: 322
- Unique players after preprocessing: 248
- Final observations: 271
- Model input features: 43

## Machine Learning Workflow

- Data integration and cleaning
- Data transformation using pivot tables
- Label encoding and one-hot encoding
- Group-based train-test splitting
- Data leakage prevention
- Feature standardization
- Class imbalance handling
- Random Forest classification
- Model evaluation and feature importance
- Model persistence using Joblib
- Inference on new player data

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 83.93% |
| Precision | 63.64% |
| Recall | 58.33% |
| F1 Score | 60.87% |
| ROC-AUC | 88.26% |

## Feature Importance

![Feature Importance](feature_importance.png)

## New Player Prediction

The trained model and preprocessing objects are saved and reused to generate predictions without retraining.

A hypothetical forward with attribute scores of 78 produced the following result:

- Predicted potential: Highlighted
- Highlighted probability: 94.00%

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

## Limitations

The dataset is relatively small and imbalanced. Attribute descriptions are unavailable, limiting domain-specific interpretation. Model performance was evaluated using a single group-based train-test split. Further validation and model comparison are required before real-world deployment.

The model predicts scout-assigned potential labels rather than verified future player success.

