import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(DATA_PATH)

print("\n1. TOTAL CHARGES INSPECTION")

print("Original data type:", df["TotalCharges"].dtype)

# Find empty or whitespace-only values
blank_values = df["TotalCharges"].astype(str).str.strip().eq("")

print("Blank TotalCharges:", blank_values.sum())

print("\nAffected records:")
print(df.loc[blank_values, ["customerID", "tenure", "TotalCharges"]])

# Test numeric conversion without modifying original data
converted = pd.to_numeric(df["TotalCharges"], errors="coerce")

print("\n2. NUMERIC CONVERSION CHECK")
print("Conversion failures:", converted.isna().sum())

# Check customer ID uniqueness
print("\n3. CUSTOMER ID CHECK")
print("Unique IDs:", df["customerID"].nunique())
print("Total records:", len(df))

# Check numerical ranges
print("\n4. NUMERICAL RANGE CHECK")
print(df[["tenure", "MonthlyCharges"]].agg(["min", "max"]))

# Check categorical values
print("\n5. CATEGORICAL VALUE CHECK")
for column in ["gender", "Contract", "PaymentMethod", "Churn"]:
    print(f"\n{column}:")
    print(df[column].value_counts(dropna=False))

print("\nDATA QUALITY CHECK COMPLETED")
