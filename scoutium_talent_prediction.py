# =====================================================
# SCOUTIUM - FOOTBALL TALENT PREDICTION
# Machine Learning Classification Project
# =====================================================

# Step 1: Load and Inspect Datasets

import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 500)

# Load datasets
df_attributes = pd.read_csv(
    "data/scoutium_attributes.csv", sep=";"
)

df_labels = pd.read_csv(
    "data/scoutium_potential_labels.csv", sep=";"
)

# Check dataset dimensions
print("Attributes Dataset:", df_attributes.shape)
print("Labels Dataset:", df_labels.shape)

# Preview datasets
print(df_attributes.head())
print(df_labels.head())

# Step 2: Merge Datasets

df = pd.merge(
    df_attributes,
    df_labels,
    on=[
        "task_response_id",
        "match_id",
        "evaluator_id",
        "player_id"
    ],
    how="inner"
)

# Examine the merged dataset
print("Merged Dataset:", df.shape)
print(df.head())

# Step 3: Remove Goalkeepers

df = df[df["position_id"] != 1]

# Check dataset dimensions after filtering
print("After Removing Goalkeepers:", df.shape)

# Step 4: Remove Below-Average Players

# Examine target class distribution
print(df["potential_label"].value_counts())

# Remove the minority class as required by the case
df = df[df["potential_label"] != "below_average"]

# Verify the remaining classes
print(df["potential_label"].value_counts())
print("After Filtering:", df.shape)

# Step 5: Create a Player-Level Pivot Table

df_pivot = df.pivot_table(
    index=["player_id", "position_id", "potential_label"],
    columns="attribute_id",
    values="attribute_value",
    aggfunc="mean"
)

print(df_pivot.head())
print("Pivot Table Shape:", df_pivot.shape)

# Reset the index to restore columns
df_pivot = df_pivot.reset_index()

# Convert column names to strings
df_pivot.columns = df_pivot.columns.astype(str)

# Inspect the transformed dataset
print(df_pivot.head())
print("Final Pivot Shape:", df_pivot.shape)

# Step 6: Encode the Target Variable

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

df_pivot["potential_label"] = le.fit_transform(
    df_pivot["potential_label"]
)

# Check encoded class distribution
print(df_pivot["potential_label"].value_counts())

# Step 7: Identify Numerical Features

num_cols = [
    col for col in df_pivot.select_dtypes(include="number").columns
    if col not in ["player_id", "position_id", "potential_label"]
]

print("Numerical Features:", num_cols)
print("Number of Numerical Features:", len(num_cols))

# Step 8.1: Prepare Features and Target

X = df_pivot[num_cols + ["position_id"]]
y = df_pivot["potential_label"]
groups = df_pivot["player_id"]

print("Features:", X.shape)
print("Target:", y.shape)
print("Unique Players:", groups.nunique())

# Step 8.2: Split Data by Player ID

from sklearn.model_selection import GroupShuffleSplit

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

# Check for player overlap
overlap = set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
print("Player Overlap:", len(overlap))

# Step 8.3: Standardize Numerical Features

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = X_train.copy()
X_test = X_test.copy()

# Fit the scaler only on training data
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])

# Transform test data using training statistics
X_test[num_cols] = scaler.transform(X_test[num_cols])

print(X_train.head())

# Step 8.4: Encode Player Positions

from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

# Learn categories from training data
encoder.fit(X_train[["position_id"]])

# Transform training and test data
for dataset in [X_train, X_test]:
    encoded = encoder.transform(dataset[["position_id"]])

    for i, col in enumerate(
        encoder.get_feature_names_out(["position_id"])
    ):
        dataset[col] = encoded[:, i]

    dataset.drop(columns="position_id", inplace=True)

print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

# Check for missing values
print("Missing Training Values:", X_train.isnull().sum().sum())
print("Missing Testing Values:", X_test.isnull().sum().sum())

# Step 9.1: Train a Random Forest Classifier

from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

# Train the model
model.fit(X_train, y_train)

# Generate predictions
y_pred = model.predict(X_test)

# Generate prediction probabilities
y_prob = model.predict_proba(X_test)[:, 1]

print("Model training completed successfully.")

# Step 9.2: Evaluate Model Performance

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

print("\nModel Performance")
print("-------------------------")

print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall:", round(recall_score(y_test, y_pred), 4))
print("F1 Score:", round(f1_score(y_test, y_pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, y_prob), 4))
# Step 10: Visualize Feature Importance

import matplotlib.pyplot as plt
import seaborn as sns

def plot_feature_importance(model, features, top_n=15):

    importance = pd.DataFrame({
        "Feature": features.columns,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance", ascending=False
    ).head(top_n)

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature",
        color="steelblue"
    )

    plt.title("Top 15 Features - Scoutium Talent Prediction")
    plt.xlabel("Feature Importance")
    plt.ylabel("Player Attributes")
    plt.tight_layout()

    plt.savefig("feature_importance.png", dpi=300)
    plt.show()


plot_feature_importance(model, X_train)

# Step 11: Save the Trained Model and Preprocessing Objects

import joblib

model_bundle = {
    "model": model,
    "scaler": scaler,
    "encoder": encoder,
    "num_cols": num_cols,
    "feature_names": X_train.columns.tolist(),
    "label_encoder": le
}

joblib.dump(model_bundle, "scoutium_model.joblib")

print("Model saved successfully.")