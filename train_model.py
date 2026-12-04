"""
Loan Approval Classifier
Trains a complete preprocessing + Random Forest pipeline and saves it.
Run: python train_model.py
"""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "loan_data.csv"
MODEL_PATH = BASE_DIR / "loan_approval_pipeline.pkl"

TEXT_COL = "Text"
NUMERIC_COLS = ["Income", "Credit_Score", "Loan_Amount", "DTI_Ratio"]
CATEGORICAL_COLS = ["Employment_Status"]
TARGET = "Approval"

def build_pipeline():
    preprocessing = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(
                max_features=5000, ngram_range=(1, 2),
                min_df=2, stop_words="english"
            ), TEXT_COL),
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median"))
            ]), NUMERIC_COLS),
            ("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]), CATEGORICAL_COLS),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("preprocess", preprocessing),
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
            n_jobs=-1,
        )),
    ])

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    required = [TEXT_COL, *NUMERIC_COLS, *CATEGORICAL_COLS, TARGET]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    data = data[required].copy()
    data[TARGET] = data[TARGET].astype(str).str.strip()
    data = data.dropna(subset=[TARGET])
    X = data.drop(columns=[TARGET])
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = build_pipeline()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"Accuracy:          {accuracy_score(y_test, predictions):.4f}")
    print(f"Balanced accuracy: {balanced_accuracy_score(y_test, predictions):.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions, labels=sorted(y.unique())))

    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved complete pipeline to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
