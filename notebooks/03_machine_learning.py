
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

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


# Create a folder for saving the output files.
os.makedirs("results", exist_ok=True)

# Load the prepared monthly data.
df = pd.read_csv("results/stock_returns.csv")

df.columns = df.columns.str.strip()
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

print("Dataset loaded successfully")
print("Dataset shape:", df.shape)


# Calculate volatility over the next three months,
# starting from the current month.
return_col = "NIFTY_Return"

df["Future_Volatility"] = (
    df[return_col].rolling(window=3).std().shift(-2)
)


# Use the previous month's values as input features.
feature_columns = [
    "CPU Index",
    "MCCC Index",
    "GPR Index",
    "Oil Price",
    "Gold Price",
    "India VIX",
    "NIFTY_Return"
]

for col in feature_columns:
    df[col] = df[col].shift(1)

# Remove rows containing missing values after shifting.
df = df.dropna().reset_index(drop=True)

X = df[feature_columns]
future_volatility = df["Future_Volatility"]


# Split the data while maintaining chronological order.
split = int(len(df) * 0.8)

# Leave three observations between training and testing.
purge_gap = 3
train_end = split - purge_gap

X_train = X.iloc[:train_end]
X_test = X.iloc[split:]

vol_train = future_volatility.iloc[:train_end]
vol_test = future_volatility.iloc[split:]


# Use the training median to define high and low volatility.
threshold = vol_train.median()

y_train = (vol_train > threshold).astype(int)
y_test = (vol_test > threshold).astype(int)

print("\nData split")
print("Training samples:", len(X_train))
print("Purged samples:", purge_gap)
print("Testing samples:", len(X_test))
print("Volatility threshold:", threshold)

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())


# Define the classification models.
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


# Train and evaluate each model.
model_results = []
trained_models = {}

for name, model in models.items():

    print("\n" + "=" * 45)
    print("Model:", name)
    print("=" * 45)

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

    model_results.append({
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

    # Plot the confusion matrix.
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


# Compare the performance of all three models.
comparison = pd.DataFrame(model_results)

print("\nFinal Model Comparison")
print(comparison.to_string(index=False))

comparison.to_csv(
    "results/model_comparison.csv",
    index=False
)


# Plot the model comparison.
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


# Check which features were important to the Random Forest.
rf_model = trained_models["Random Forest"]

importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": rf_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nRandom Forest Feature Importance")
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


# Save the actual and predicted volatility classes.
# The date represents the forecast month.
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


print("\nMachine Learning Analysis Completed")
print("All plots and result files have been saved.")
