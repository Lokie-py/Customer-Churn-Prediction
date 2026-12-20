
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_PATH = (
    PROJECT_ROOT / "data" / "raw" /
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" /
    "cleaned_customer_churn.csv"
)


def clean_dataset():

    print("=" * 55)
    print("CUSTOMER CHURN - DATA PREPROCESSING")
    print("=" * 55)

    # Load original dataset
    df = pd.read_csv(RAW_PATH)

    original_rows = len(df)

    print(f"\nOriginal records: {original_rows}")

    # 1. Convert TotalCharges to numeric
    blank_mask = df["TotalCharges"].astype(str).str.strip().eq("")

    # Ensure blank charges only occur for zero-tenure customers
    if (blank_mask & (df["tenure"] != 0)).any():
        raise ValueError(
            "Blank TotalCharges found for customers with non-zero tenure."
        )

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].str.strip(),
        errors="coerce"
    )

    # 2. Handle blank TotalCharges
    df.loc[blank_mask, "TotalCharges"] = 0

    print(f"TotalCharges blanks handled: {blank_mask.sum()}")

    # 3. Check remaining missing values
    missing_values = df.isnull().sum().sum()

    print(f"Remaining missing values: {missing_values}")

    if missing_values > 0:
        raise ValueError(
            "Unexpected missing values remain. "
            "Investigate before proceeding."
        )

    # 4. Check duplicate records
    duplicates = df.duplicated().sum()

    print(f"Duplicate records: {duplicates}")

    if duplicates > 0:
        raise ValueError(
            "Duplicate records detected. Review before removing."
        )

    # 5. Verify data types
    print("\nUpdated data types:")
    print(df.dtypes)

    # 6. Save cleaned dataset
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nCleaning summary")
    print(f"Original rows: {original_rows}")
    print(f"Final rows: {len(df)}")
    print(f"Final columns: {len(df.columns)}")

    print(f"\nCleaned dataset saved at:\n{OUTPUT_PATH}")

    print("\nDATA PREPROCESSING COMPLETED")


if __name__ == "__main__":
    clean_dataset()
