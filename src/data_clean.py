
import pandas as pd
from pathlib import Path
import re

# ---------------------------------------------------------------------
# 🔹 Define input & output paths
# ---------------------------------------------------------------------
RAW_FILE = Path("D:/DeepCSAT/data/raw/eCommerce_Customer_support_data.csv")
CLEAN_FILE = Path("D:/DeepCSAT/data/processed/cleaned_data.csv")

# ---------------------------------------------------------------------
# 🔹 Helper functions
# ---------------------------------------------------------------------
def clean_text(text):
    """Basic text cleaning for Customer Remarks."""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)   # remove links
    text = re.sub(r"[^a-z0-9\s]", " ", text)              # remove special chars
    text = re.sub(r"\s+", " ", text).strip()              # normalize spaces
    return text

# ---------------------------------------------------------------------
# 🔹 Cleaning pipeline
# ---------------------------------------------------------------------
def clean_data():
    print("🔹 Loading dataset...")
    df = pd.read_csv(RAW_FILE)
    print(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns.")

    # ---------------------------------------------------------------
    # 1️⃣ Standardize column names
    # ---------------------------------------------------------------
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace("-", "_")
    )

    # ---------------------------------------------------------------
    # 2️⃣ Drop irrelevant / unique ID columns (non-informative)
    # ---------------------------------------------------------------
    drop_cols = ["unique_id", "order_id"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    # ---------------------------------------------------------------
    # 3️⃣ Handle missing values
    # ---------------------------------------------------------------
    # Fill missing text columns with "unknown" except Customer Remarks
    text_cols = ["customer_remarks", "customer_city", "product_category"]
    for col in df.columns:
        if df[col].dtype == "object" and col not in text_cols:
            df[col] = df[col].fillna("unknown")

    # For numeric columns: fill with median
    num_cols = df.select_dtypes(include=["float64", "int64"]).columns
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    # For date columns: parse to datetime and fill invalids with NaT
    date_cols = ["order_date_time", "issue_reported_at", "issue_responded", "survey_response_date"]
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # ---------------------------------------------------------------
    # 4️⃣ Clean text in "Customer Remarks"
    # ---------------------------------------------------------------
    if "customer_remarks" in df.columns:
        df["customer_remarks"] = df["customer_remarks"].apply(clean_text)
        # Remove rows with empty remarks (optional — only if many are blank)
        # df = df[df["customer_remarks"].str.strip() != ""]

    # ---------------------------------------------------------------
    # 5️⃣ Feature engineering: extract temporal components
    # ---------------------------------------------------------------
    if "order_date_time" in df.columns:
        df["order_day"] = df["order_date_time"].dt.day_name()
        df["order_month"] = df["order_date_time"].dt.month
        df["order_hour"] = df["order_date_time"].dt.hour

    # ---------------------------------------------------------------
    # 6️⃣ Drop columns that are mostly missing or constant
    # ---------------------------------------------------------------
    missing_ratio = df.isna().mean()
    to_drop = missing_ratio[missing_ratio > 0.9].index.tolist()  # >90% missing
    if to_drop:
        print(f"Dropping high-missing columns: {to_drop}")
        df.drop(columns=to_drop, inplace=True)

    # ---------------------------------------------------------------
    # 7️⃣ Remove duplicates
    # ---------------------------------------------------------------
    before = df.shape[0]
    df = df.drop_duplicates()
    print(f"Removed {before - df.shape[0]} duplicate rows.")

    # ---------------------------------------------------------------
    # 8️⃣ Final cleanup
    # ---------------------------------------------------------------
    df.reset_index(drop=True, inplace=True)
    print("\n✅ Cleaning complete.")
    print(f"Final shape: {df.shape}")

    # ---------------------------------------------------------------
    # 9️⃣ Save cleaned dataset
    # ---------------------------------------------------------------
    CLEAN_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_FILE, index=False)
    print(f"📁 Cleaned data saved to: {CLEAN_FILE}")

    # Return cleaned DataFrame
    return df

# ---------------------------------------------------------------------
if __name__ == "__main__":
    clean_data()
