"""
Predict one loan application using the saved end-to-end ML pipeline.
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

    probabilities = {}
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(application)[0]
        probabilities = dict(zip(model.classes_, scores))
        print("\nModel probability scores:")
        for label, probability in probabilities.items():
            print(f"{label}: {probability:.2%}")

    from explain import explain as explain_prediction
    summary, reasons, suggestions = explain_prediction(model, application.to_dict(orient="records")[0], prediction)
    print("\nWhy this result?")
    print(summary)
    for line in reasons + suggestions:
        print(" -", line.replace("**", ""))

    explain = input("\nWould you like an AI explanation and follow-up chat? (y/n): ").strip().lower()
    if explain in {"y", "yes"}:
        from ai_assistant import chat_about_prediction
        chat_about_prediction(application, prediction, probabilities)

if __name__ == "__main__":
    main()
