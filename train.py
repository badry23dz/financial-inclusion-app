import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.linear_model import LogisticRegression

DATA_PATH = "financial_inclusion_dataset.csv"
TARGET = "bank_account"

# Load data
df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
print(df.head())

# Remove duplicates
df = df.drop_duplicates().reset_index(drop=True)

# Check target
if TARGET not in df.columns:
    raise ValueError(f"Target '{TARGET}' not found. Columns: {list(df.columns)}")

X = df.drop(columns=[TARGET])
y = df[TARGET].astype(str).str.lower().map({"no": 0, "yes": 1})

# Drop ID-like columns (optional)
id_cols = [c for c in X.columns if "id" in c.lower()]
if id_cols:
    X = X.drop(columns=id_cols)

# Separate feature types
num_cols = X.select_dtypes(include=["number"]).columns.tolist()
cat_cols = [c for c in X.columns if c not in num_cols]

# Preprocessing
preprocess = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_cols),
    ]
)

# Model
model = LogisticRegression(max_iter=2000, class_weight="balanced")

clf = Pipeline(steps=[
    ("preprocess", preprocess),
    ("model", model)
])

# Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train
clf.fit(X_train, y_train)

# Evaluate
pred = clf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print("F1:", f1_score(y_test, pred))
print(classification_report(y_test, pred))

# Save artifacts
os.makedirs("artifacts", exist_ok=True)
joblib.dump(clf, "artifacts/model.joblib")
joblib.dump(list(X.columns), "artifacts/features.joblib")
print("Saved artifacts/model.joblib and artifacts/features.joblib")
