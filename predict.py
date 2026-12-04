"""
Load the saved end-to-end pipeline and predict one application.
Run: python predict.py
"""
from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "loan_approval_pipeline.pkl"

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model file not found. Run python train_model.py first.")

    model = joblib.load(MODEL_PATH)
    application = pd.DataFrame([{
        "Text": input("Loan purpose: ").strip(),
        "Income": float(input("Annual income: ")),
        "Credit_Score": int(input("Credit score: ")),
        "Loan_Amount": float(input("Loan amount: ")),
        "DTI_Ratio": float(input("Debt-to-income ratio: ")),
        "Employment_Status": input("Employment status: ").strip().lower(),
    }])

    prediction = model.predict(application)[0]
    print(f"\nPredicted loan status: {prediction}")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(application)[0]
        for label, probability in zip(model.classes_, probabilities):
            print(f"{label}: {probability:.2%}")

    print("\nNote: This is an educational model prediction, not a real lending decision.")

if __name__ == "__main__":
    main()
