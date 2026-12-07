"""Plain-language explanation of a single prediction (no API key needed).

Each factor is tested by swapping the applicant's value for a typical value
from the training data and measuring how the model's approval probability
changes. That change is turned into a short, readable sentence.
"""
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
NUMERIC = ["Credit_Score", "Employment_Status", "DTI_Ratio", "Income", "Loan_Amount"]
LABELS = {
    "Credit_Score": "Credit score",
    "Employment_Status": "Employment status",
    "DTI_Ratio": "Debt-to-income ratio",
    "Income": "Annual income",
    "Loan_Amount": "Loan amount",
}


def load_reference():
    data = pd.read_csv(BASE_DIR / "loan_data.csv")
    approved = data[data["Approval"] == "Approved"]
    typical_approved = {
        "Credit_Score": float(approved["Credit_Score"].median()),
        "DTI_Ratio": float(approved["DTI_Ratio"].median()),
        "Income": float(approved["Income"].median()),
        "Loan_Amount": float(approved["Loan_Amount"].median()),
        "Employment_Status": "employed",
    }
    typical_all = {
        "Credit_Score": float(data["Credit_Score"].median()),
        "DTI_Ratio": float(data["DTI_Ratio"].median()),
        "Income": float(data["Income"].median()),
        "Loan_Amount": float(data["Loan_Amount"].median()),
        "Employment_Status": "employed",
    }
    return typical_all, typical_approved


def _p_approved(model, row):
    probs = model.predict_proba(pd.DataFrame([row]))[0]
    return float(dict(zip(model.classes_, probs))["Approved"])


def _impact(delta):
    size = abs(delta)
    if size >= 0.15:
        return "strongly"
    if size >= 0.05:
        return "moderately"
    return "slightly"


def _sentence(feature, value, delta, typical_all):
    helps = delta > 0
    verb = "supports approval" if helps else "works against approval"
    strength = _impact(delta)
    if feature == "Employment_Status":
        return f"You are **{value}**, which {strength} {verb}."
    typical = typical_all[feature]
    if feature == "Credit_Score":
        pos = "above" if value > typical else "below"
        return f"Your credit score of **{int(value)}** is {pos} the typical {int(typical)} and {strength} {verb}."
    if feature == "DTI_Ratio":
        pos = "higher" if value > typical else "lower"
        return f"Your debt-to-income ratio of **{value:g}%** is {pos} than the typical {typical:.0f}% and {strength} {verb}."
    if feature == "Income":
        pos = "above" if value > typical else "below"
        return f"Your income of **{value:,.0f}** is {pos} the typical {typical:,.0f} and {strength} {verb}."
    pos = "larger" if value > typical else "smaller"
    return f"Your loan amount of **{value:,.0f}** is {pos} than the typical {typical:,.0f} and {strength} {verb}."


def explain(model, application, prediction):
    """Return (summary, reasons, suggestions) as plain-language strings."""
    typical_all, typical_approved = load_reference()
    row = {k: application[k] for k in ["Text", *NUMERIC]}
    base = _p_approved(model, row)

    effects = []
    for feature in NUMERIC:
        swapped = dict(row)
        swapped[feature] = typical_all[feature]
        effects.append((feature, base - _p_approved(model, swapped)))
    effects.sort(key=lambda e: abs(e[1]), reverse=True)

    reasons = [_sentence(f, row[f], d, typical_all) for f, d in effects if abs(d) >= 0.01][:4]
    if not reasons:
        reasons = ["No single factor stands out; the result comes from the combination of your inputs."]

    approved = prediction.lower() == "approved"
    summary = (
        "The model approves this application mainly because of the factors below."
        if approved else
        "The model rejects this application mainly because of the factors below."
    )

    suggestions = []
    if not approved:
        for feature, _ in effects:
            if feature == "Loan_Amount":
                continue
            better = dict(row)
            better[feature] = typical_approved[feature]
            if _p_approved(model, better) > 0.5:
                target = typical_approved[feature]
                if feature == "Employment_Status":
                    suggestions.append("Being **employed** would change the result to approved.")
                elif feature == "Credit_Score":
                    suggestions.append(f"Raising the credit score to about **{int(target)}** would change the result to approved.")
                elif feature == "DTI_Ratio":
                    suggestions.append(f"Lowering the debt-to-income ratio to about **{target:.0f}%** would change the result to approved.")
                elif feature == "Income":
                    suggestions.append(f"An income of about **{target:,.0f}** would change the result to approved.")
        if not suggestions:
            suggestions.append("No single change flips the result; improving credit score and lowering debt-to-income together helps most.")
    return summary, reasons, suggestions
