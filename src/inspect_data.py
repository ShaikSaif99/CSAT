import pandas as pd

# Load dataset
df = pd.read_csv("D:/DeepCSAT/data/raw/eCommerce_Customer_support_data.csv")


# Show structure
print("\n🔹 Shape of dataset:", df.shape)
print("\n🔹 Column names:\n", df.columns.tolist())
print("\n🔹 First 5 rows:\n", df.head())

# Check missing values
print("\n🔹 Missing values:\n", df.isnull().sum())

# Check data types
print("\n🔹 Data types:\n", df.dtypes)

# Basic summary for numeric columns
print("\n🔹 Summary statistics:\n", df.describe())

# Check unique values in categorical columns
for col in df.select_dtypes(include='object').columns:
    print(f"\n🔹 Unique values in {col}: {df[col].nunique()}")
