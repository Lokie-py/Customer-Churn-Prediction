import pandas as pd
from pathlib import Path

# Locate the project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset location
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def inspect_dataset():

    print("=" * 60)
    print("CUSTOMER CHURN DATASET INSPECTION")
    print("=" * 60)

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    # 1. Dataset dimensions
    print("\n1. DATASET SHAPE")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    # 2. First five records
    print("\n2. FIRST FIVE RECORDS")
    print(df.head())

    # 3. Column information
    print("\n3. COLUMN INFORMATION")
    df.info()

    # 4. Missing values
    print("\n4. MISSING VALUES")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.any() else "No missing values found.")

    # 5. Duplicate records
    print("\n5. DUPLICATE RECORDS")
    print(f"Duplicate rows: {df.duplicated().sum()}")

    # 6. Target distribution
    print("\n6. CHURN DISTRIBUTION")
    print(df["Churn"].value_counts())

    print("\nChurn percentage:")
    print(df["Churn"].value_counts(normalize=True) * 100)

    # 7. Statistical summary
    print("\n7. NUMERICAL SUMMARY")
    print(df.describe())

    # 8. Categorical summary
    print("\n8. CATEGORICAL SUMMARY")
    print(df.describe(include="object"))

    print("\n" + "=" * 60)
    print("DATASET INSPECTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    inspect_dataset()
