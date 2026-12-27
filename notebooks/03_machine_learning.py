
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. LOAD DATA
# ==========================================

os.makedirs("results", exist_ok=True)

df = pd.read_csv("results/stock_returns.csv")

df.columns = df.columns.str.strip()
df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date").reset_index(drop=True)

print("DATASET LOADED")
print("Dataset shape:", df.shape)


# ==========================================
# 2. CREATE FUTURE VOLATILITY
# ==========================================

return_col = "NIFTY_Return"

# Calculate volatility over the next three months
df["Future_Volatility"] = (
    df[return_col].rolling(3).std().shift(-3)
)


# ==========================================
# 3. PREPARE INPUT FEATURES
# ==========================================

feature_columns = [
    "CPU Index",
    "MCCC Index",
    "GPR Index",
    "Oil Price",
    "Gold Price",
    "India VIX",
    "NIFTY_Return"
]

# Use previous month's information
for col in feature_columns:
    df[col] = df[col].shift(1)

# Remove missing values
df = df.dropna().reset_index(drop=True)

X = df[feature_columns]
future_volatility = df["Future_Volatility"]


# ==========================================
# 4. CHRONOLOGICAL TRAIN-TEST SPLIT
# ==========================================

split = int(len(df) * 0.8)

# Remove the last three training samples.
# Their future volatility windows could overlap
# with the testing period.

purge_gap = 3

train_end = split - purge_gap

X_train = X.iloc[:train_end]
X_test = X.iloc[split:]

vol_train = future_volatility.iloc[:train_end]
vol_test = future_volatility.iloc[split:]

# Calculate threshold using training data only
threshold = vol_train.median()

# Convert into high and low volatility classes
y_train = (vol_train > threshold).astype(int)
y_test = (vol_test > threshold).astype(int)

print("\nDATA SPLIT")
print("Training samples:", len(X_train))
print("Purged samples:", purge_gap)
print("Testing samples:", len(X_test))
print("Volatility threshold:", threshold)

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())


# ==========================================
# 5. DEFINE MACHINE LEARNING MODELS
# ==========================================

models = {

    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=3,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=4,
        class_weight="balanced",
        random_state=42
    )
}


# ==========================================
# 6. TRAIN AND EVALUATE MODELS
# ==========================================

results = []
trained_models = {}

for name, model in models.items():

    print("\n" + "=" * 50)
    print("MODEL:", name)
    print("=" * 50)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    trained_models[name] = model

    accuracy = accuracy_score(y_test, predictions)

    balanced_accuracy = balanced_accuracy_score(
        y_test, predictions
    )

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Balanced Accuracy": balanced_accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Low Volatility", "High Volatility"],
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Low", "High"],
        yticklabels=["Low", "High"]
    )

    plt.title("Confusion Matrix - " + name)
    plt.xlabel("Predicted Volatility")
    plt.ylabel("Actual Volatility")
    plt.tight_layout()

    filename = name.replace(" ", "_")

    plt.savefig(
        f"results/confusion_matrix_{filename}.png"
    )

    plt.close()


# ==========================================
# 7. COMPARE MODEL PERFORMANCE
# ==========================================

comparison = pd.DataFrame(results)

print("\n" + "=" * 50)
print("FINAL MODEL COMPARISON")
print("=" * 50)

print(comparison.to_string(index=False))

comparison.to_csv(
    "results/model_comparison.csv",
    index=False
)


# ==========================================
# 8. VISUALIZE MODEL COMPARISON
# ==========================================

comparison.set_index("Model")[
    [
        "Accuracy",
        "Balanced Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]
].plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title("Comparison of Machine Learning Models")
plt.ylabel("Evaluation Score")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig("results/model_comparison.png")
plt.close()


# ==========================================
# 9. RANDOM FOREST FEATURE IMPORTANCE
# ==========================================

rf_model = trained_models["Random Forest"]

importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": rf_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print(importance.to_string(index=False))

importance.to_csv(
    "results/feature_importance.csv",
    index=False
)

plt.figure(figsize=(9, 5))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance - Random Forest")
plt.tight_layout()

plt.savefig("results/feature_importance.png")
plt.close()


# ==========================================
# 10. SAVE TEST PREDICTIONS
# ==========================================

predictions_df = pd.DataFrame({
    "Date": df["Date"].iloc[split:].values,
    "Actual_Volatility": y_test.values
})

for name, model in trained_models.items():

    predictions_df[name] = model.predict(X_test)

predictions_df.to_csv(
    "results/test_predictions.csv",
    index=False
)


# ==========================================
# 11. FINAL MESSAGE
# ==========================================

print("\n" + "=" * 50)
print("MACHINE LEARNING ANALYSIS COMPLETED!")
print("All results saved in the results folder.")
print("=" * 50)
