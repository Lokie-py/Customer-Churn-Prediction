import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_customer_churn.csv"

MODEL_DIR = PROJECT_ROOT / "models"

OUTPUT_DIR = PROJECT_ROOT / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATASET AND MODELS
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["customerID", "Churn"])

rf_model = joblib.load(MODEL_DIR / "random_forest.joblib")

lr_model = joblib.load(MODEL_DIR / "logistic_regression.joblib")

print("Dataset and models loaded successfully.")


# --------------------------------------------------
# 3. EXTRACT FEATURE NAMES
# --------------------------------------------------

preprocessor = rf_model.named_steps["preprocessor"]

feature_names = preprocessor.get_feature_names_out()

print("\nTotal processed features:", len(feature_names))


# --------------------------------------------------
# 4. RANDOM FOREST FEATURE IMPORTANCE
# --------------------------------------------------

rf_classifier = rf_model.named_steps["classifier"]

rf_importance = rf_classifier.feature_importances_

rf_importance_df = pd.DataFrame({"Feature": feature_names, "Importance": rf_importance})

rf_importance_df = rf_importance_df.sort_values(by="Importance", ascending=False)

print("\nTOP 15 RANDOM FOREST FEATURES")
print(rf_importance_df.head(15).to_string(index=False))


# --------------------------------------------------
# 5. PLOT RANDOM FOREST FEATURE IMPORTANCE
# --------------------------------------------------

top_rf = rf_importance_df.head(15).sort_values(by="Importance", ascending=True)

plt.figure(figsize=(10, 7))

plt.barh(top_rf["Feature"], top_rf["Importance"])

plt.xlabel("Feature Importance")
plt.ylabel("Features")

plt.title("Top 15 Random Forest Features")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "random_forest_feature_importance.png", dpi=300, bbox_inches="tight"
)

plt.show()
plt.close()


# --------------------------------------------------
# 6. LOGISTIC REGRESSION COEFFICIENTS
# --------------------------------------------------

lr_classifier = lr_model.named_steps["classifier"]

lr_coefficients = lr_classifier.coef_[0]

lr_coefficients_df = pd.DataFrame(
    {"Feature": feature_names, "Coefficient": lr_coefficients}
)

lr_coefficients_df["Absolute_Coefficient"] = lr_coefficients_df["Coefficient"].abs()

lr_coefficients_df = lr_coefficients_df.sort_values(
    by="Absolute_Coefficient", ascending=False
)

print("\nTOP 15 LOGISTIC REGRESSION FEATURES")
print(lr_coefficients_df.head(15)[["Feature", "Coefficient"]].to_string(index=False))


# --------------------------------------------------
# 7. PLOT LOGISTIC REGRESSION COEFFICIENTS
# --------------------------------------------------

top_lr = lr_coefficients_df.head(15).sort_values(by="Coefficient", ascending=True)

plt.figure(figsize=(10, 7))

plt.barh(top_lr["Feature"], top_lr["Coefficient"])

plt.axvline(x=0, linestyle="--")

plt.xlabel("Coefficient Value")
plt.ylabel("Features")

plt.title("Top 15 Logistic Regression Coefficients")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "logistic_regression_coefficients.png", dpi=300, bbox_inches="tight"
)

plt.show()
plt.close()


# --------------------------------------------------
# 8. SAVE FEATURE IMPORTANCE RESULTS
# --------------------------------------------------

rf_importance_df.to_csv(
    OUTPUT_DIR / "random_forest_feature_importance.csv", index=False
)

lr_coefficients_df.to_csv(
    OUTPUT_DIR / "logistic_regression_coefficients.csv", index=False
)

print("\nFeature interpretation completed successfully.")

print("Results saved in:", OUTPUT_DIR)
