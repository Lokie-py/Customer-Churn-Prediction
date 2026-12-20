import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_customer_churn.csv"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})

if y.isna().any():
    raise ValueError("Unexpected values found in Churn column.")

print("Dataset loaded successfully.")
print("Dataset shape:", df.shape)


# --------------------------------------------------
# 3. RECREATE TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("\nTest dataset size:", len(X_test))


# --------------------------------------------------
# 4. LOAD TRAINED MODELS
# --------------------------------------------------

model_files = {
    "Logistic Regression": "logistic_regression.joblib",
    "Random Forest": "random_forest.joblib",
}

models = {}

for model_name, filename in model_files.items():

    model_path = MODEL_DIR / filename

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    models[model_name] = joblib.load(model_path)
    print("Loaded:", model_name)


# --------------------------------------------------
# 5. EVALUATE MODELS
# --------------------------------------------------

evaluation_results = {}
roc_data = {}

for model_name, model in models.items():

    print("\n" + "=" * 50)
    print(model_name)
    print("=" * 50)

    y_pred = model.predict(X_test)
    y_probability = model.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc_score = roc_auc_score(y_test, y_probability)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nAccuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("ROC-AUC:", round(auc_score, 4))

    print("\nTrue Negative:", tn)
    print("False Positive:", fp)
    print("False Negative:", fn)
    print("True Positive:", tp)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test, y_pred, target_names=["No Churn", "Churn"], zero_division=0
        )
    )

    # Save all evaluation metrics.
    evaluation_results[model_name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "ROC-AUC": auc_score,
        "True Negative": tn,
        "False Positive": fp,
        "False Negative": fn,
        "True Positive": tp,
    }

    # Confusion matrix visualization.
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["No Churn", "Churn"]
    )

    display.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()

    safe_name = model_name.lower().replace(" ", "_")

    plt.savefig(
        OUTPUT_DIR / f"{safe_name}_confusion_matrix.png", dpi=300, bbox_inches="tight"
    )

    plt.show()
    plt.close()

    # Store ROC data for combined graph.
    fpr, tpr, thresholds = roc_curve(y_test, y_probability)

    roc_data[model_name] = {"fpr": fpr, "tpr": tpr, "auc": auc_score}


# --------------------------------------------------
# 6. ROC CURVE COMPARISON
# --------------------------------------------------

plt.figure(figsize=(8, 6))

for model_name, values in roc_data.items():

    plt.plot(
        values["fpr"], values["tpr"], label=f"{model_name} (AUC = {values['auc']:.3f})"
    )

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "roc_curve_comparison.png", dpi=300, bbox_inches="tight")

plt.show()
plt.close()


# --------------------------------------------------
# 7. SAVE FINAL EVALUATION RESULTS
# --------------------------------------------------

evaluation_df = pd.DataFrame(evaluation_results).T

print("\n" + "=" * 60)
print("FINAL MODEL EVALUATION COMPARISON")
print("=" * 60)

print(evaluation_df.round(4))

evaluation_df.to_csv(OUTPUT_DIR / "evaluation_results.csv")

print("\nEvaluation results saved successfully.")
print("Output folder:", OUTPUT_DIR)
print("Model evaluation completed.")
