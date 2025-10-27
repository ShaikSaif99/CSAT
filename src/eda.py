
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from wordcloud import WordCloud

# ---------------------------------------------------------------------
# 🔹 Paths
# ---------------------------------------------------------------------
CLEAN_FILE = Path("D:\DeepCSAT\data\processed\cleaned_data.csv")
EDA_DIR = Path("D:/DeepCSAT/data/eda/eda_outputs")
EDA_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------
# 🔹 Load dataset
# ---------------------------------------------------------------------
print("🔹 Loading cleaned dataset...")
df = pd.read_csv(CLEAN_FILE)
print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns.")

# ---------------------------------------------------------------------
# 🔹 Overview
# ---------------------------------------------------------------------
print("\n🔹 Basic Info:")
print(df.info())

print("\n🔹 Summary statistics:")
print(df.describe(include="all").T)

# ---------------------------------------------------------------------
# 🔹 Distribution of CSAT Score
# ---------------------------------------------------------------------
plt.figure(figsize=(6,4))
sns.countplot(x="csat_score", data=df, palette="viridis")
plt.title("Distribution of CSAT Scores")
plt.xlabel("CSAT Score")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(EDA_DIR / "csat_distribution.png")
plt.close()

# ---------------------------------------------------------------------
# 🔹 CSAT by channel, category, and shift
# ---------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16,5))

sns.barplot(x="channel_name", y="csat_score", data=df, ax=axes[0], ci=None, palette="plasma")
axes[0].set_title("Average CSAT by Channel")

sns.barplot(x="category", y="csat_score", data=df, ax=axes[1], ci=None, palette="viridis")
axes[1].set_title("Average CSAT by Category")
axes[1].tick_params(axis='x', rotation=90)

sns.barplot(x="agent_shift", y="csat_score", data=df, ax=axes[2], ci=None, palette="magma")
axes[2].set_title("Average CSAT by Agent Shift")

plt.tight_layout()
plt.savefig(EDA_DIR / "csat_by_factors.png")
plt.close()

# ---------------------------------------------------------------------
# 🔹 Correlation heatmap for numeric features
# ---------------------------------------------------------------------
num_cols = df.select_dtypes(include=["int64", "float64"]).columns
plt.figure(figsize=(8,6))
sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap (Numeric Features)")
plt.tight_layout()
plt.savefig(EDA_DIR / "correlation_heatmap.png")
plt.close()

# ---------------------------------------------------------------------
# 🔹 Text analysis on Customer Remarks (optional)
# ---------------------------------------------------------------------
if "customer_remarks" in df.columns:
    print("\n🔹 Generating WordCloud for Customer Remarks...")
    text = " ".join(df["customer_remarks"].astype(str).tolist())
    wc = WordCloud(width=1200, height=600, background_color="white", max_words=200).generate(text)
    plt.figure(figsize=(12,6))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title("Common Words in Customer Remarks")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "customer_remarks_wordcloud.png")
    plt.close()

print("\n✅ EDA complete! All plots saved in:", EDA_DIR)
