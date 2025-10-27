# src/models/train_baseline_fixed.py
"""
Training script that uses named functions from src.utils.preprocessing so the
pipeline is pickle-safe (no lambdas or local functions).
"""

import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import warnings

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------
# Make project root importable so `src.utils` resolves
# ---------------------------------------------------------------------
HERE = Path(__file__).resolve()
# climb to project root (directory containing 'src')
project_root_candidate = HERE
for _ in range(5):
    if (project_root_candidate.parent / "src").exists():
        PROJECT_ROOT = project_root_candidate.parent
        break
    project_root_candidate = project_root_candidate.parent
else:
    PROJECT_ROOT = HERE.parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import named helpers (must exist in src/utils/preprocessing.py)
try:
    from src.utils.preprocessing import force_text_array, as_str_frame
except Exception as e:
    raise ImportError(
        "Could not import helpers from src.utils.preprocessing. Ensure file exists "
        "and contains force_text_array and as_str_frame. Original error:\n" + str(e)
    ) from e

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv"
MODEL_DIR = PROJECT_ROOT / "models"
EDA_DIR = PROJECT_ROOT / "data" / "eda" / "eda_outputs"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
EDA_DIR.mkdir(parents=True, exist_ok=True)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------
# Load dataset
# ---------------------------------------------------------------------
print("🔹 Loading cleaned dataset...")
df = pd.read_csv(DATA_FILE, low_memory=False)
print(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns.")

# ---------------------------------------------------------------------
# Feature selection
# ---------------------------------------------------------------------
target_col = "csat_score"
text_col = "customer_remarks"
categorical_cols = ["channel_name", "category", "sub_category", "agent_shift", "tenure_bucket"]
numeric_cols = ["item_price", "connected_handling_time"]

categorical_cols = [c for c in categorical_cols if c in df.columns]
numeric_cols = [c for c in numeric_cols if c in df.columns]
if text_col not in df.columns:
    raise ValueError(f"Text column '{text_col}' not found.")
print(f"Using features:\nCategorical: {categorical_cols}\nNumeric: {numeric_cols}\nText: {text_col}")

# ---------------------------------------------------------------------
# Basic column cleaning to avoid pipeline issues
# ---------------------------------------------------------------------
df = df.dropna(subset=[target_col])

for c in categorical_cols:
    df[c] = df[c].astype(str).fillna("unknown")
    df[c] = df[c].replace({"nan": "unknown", "None": "unknown"})

for c in numeric_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")
    df[c] = df[c].fillna(df[c].median())

df[text_col] = df[text_col].astype(str).replace({"nan": "", "None": ""})
empty_text_count = (df[text_col].str.strip() == "").sum()
print(f"Rows with empty text after normalization: {empty_text_count} / {len(df)}")

# ---------------------------------------------------------------------
# Train/test split
# ---------------------------------------------------------------------
X = df[categorical_cols + numeric_cols + [text_col]]
y = df[target_col].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------------------------------------------------
# Preprocessors using named functions from src.utils.preprocessing
# ---------------------------------------------------------------------
text_transformer = Pipeline([
    ("force_text", FunctionTransformer(force_text_array, validate=False)),
    ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1,2)))
])

# Use as_str_frame so OneHotEncoder sees stable strings (no lambdas)
onehot_kwargs = {"handle_unknown": "ignore"}
try:
    OneHotEncoder(sparse_output=False)
    onehot_kwargs["sparse_output"] = False
except TypeError:
    onehot_kwargs["sparse"] = False

cat_transformer = Pipeline([
    ("force_str_cat", FunctionTransformer(as_str_frame, validate=False)),
    ("onehot", OneHotEncoder(**onehot_kwargs))
])

num_transformer = Pipeline([
    ("scaler", StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ("text", text_transformer, text_col),
        ("cat", cat_transformer, categorical_cols),
        ("num", num_transformer, numeric_cols)
    ],
    remainder="drop",
    n_jobs=1
)

# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------
model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1, class_weight="balanced")

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

# ---------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------
print("\n🔹 Training baseline RandomForest model...")
pipeline.fit(X_train, y_train)

# ---------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------
print("\n🔹 Evaluating model...")
y_pred = pipeline.predict(X_test)
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average="macro")
print("\n✅ Model Evaluation:")
print(f"Accuracy: {acc:.4f}")
print(f"Macro F1-score: {f1:.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - CSAT Score Prediction")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(EDA_DIR / "confusion_matrix.png")
plt.close()

# ---------------------------------------------------------------------
# Save pipeline
# ---------------------------------------------------------------------
model_path = MODEL_DIR / "baseline_csat_model_stable.joblib"
joblib.dump(pipeline, model_path)
print(f"\n📦 Model saved to: {model_path}")
