"""Streamlit interface for the Loan Approval Classifier."""
from pathlib import Path
import os

import joblib
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from explain import explain

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "loan_approval_pipeline.pkl"
load_dotenv(BASE_DIR / ".env")

PURPOSES = [
    "I need a loan for education expenses.",
    "I want to make home improvements like installing solar panels.",
    "I need funds to upgrade my computer and buy software for freelance work.",
    "I need a loan to buy a truck and start a moving business.",
    "I want to purchase land to start an organic farming venture.",
    "I need money to pay for a vocational training course.",
    "I need a loan to cover moving expenses after being transferred to another city.",
]

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="centered")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2.2rem; max-width: 760px;}
    h1 {font-weight: 700; letter-spacing: -0.5px;}
    div[data-testid="stMetric"] {
        background: #f6f8fb; border: 1px solid #e3e8ef; border-radius: 10px; padding: 14px 18px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model file loan_approval_pipeline.pkl was not found.")
    return joblib.load(MODEL_PATH)


def get_secret(name, default=""):
    value = os.getenv(name, "")
    if not value:
        try:
            value = st.secrets.get(name, "")
        except Exception:
            value = ""
    return (value or default).strip()


def get_ai_client():
    api_key = get_secret("OPENAI_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        return None
    try:
        from openai import OpenAI
        return OpenAI(api_key=api_key)
    except Exception:
        return None


def ai_response(client, messages):
    instructions = (
        "You are a loan-application analyst assistant. Explain the model's result in clear, "
        "professional language using only the supplied application fields and model scores. "
        "Point out which inputs (credit score, employment status, debt-to-income ratio, income, "
        "loan amount) look strong or weak relative to typical approval patterns, and suggest "
        "what the applicant could improve. Do not invent bank policies or specific thresholds. "
        "Keep answers concise."
    )
    response = client.responses.create(
        model=get_secret("OPENAI_MODEL", "gpt-4o-mini"),
        instructions=instructions,
        input=messages,
    )
    return response.output_text


st.title("🏦 Loan Approval Predictor")
st.write("Machine-learning model that evaluates a loan application from financial profile and loan purpose.")

try:
    model = load_model()
except Exception as exc:
    st.error(f"Unable to load the model: {exc}")
    st.stop()

with st.form("loan_application"):
    st.subheader("Applicant details")
    purpose_choice = st.selectbox("Loan purpose", PURPOSES + ["Other (describe below)"])
    custom_purpose = st.text_input("Describe the purpose", placeholder="Only needed if you chose Other")
    c1, c2 = st.columns(2)
    with c1:
        income = st.number_input("Annual income", min_value=20000.0, max_value=200000.0, value=75000.0, step=5000.0)
        credit_score = st.number_input("Credit score", min_value=300, max_value=850, value=720, step=1)
        employment = st.selectbox("Employment status", ["employed", "unemployed"])
    with c2:
        loan_amount = st.number_input("Loan amount", min_value=1000.0, max_value=160000.0, value=15000.0, step=1000.0)
        dti_ratio = st.number_input("Debt-to-income ratio (%)", min_value=0.0, max_value=250.0, value=25.0, step=1.0)
    submitted = st.form_submit_button("Predict approval", type="primary", use_container_width=True)

if submitted:
    purpose = custom_purpose.strip() if purpose_choice.startswith("Other") else purpose_choice
    if not purpose:
        st.warning("Please describe the loan purpose.")
    else:
        application = pd.DataFrame([{
            "Text": purpose,
            "Income": income,
            "Credit_Score": int(credit_score),
            "Loan_Amount": loan_amount,
            "DTI_Ratio": dti_ratio,
            "Employment_Status": employment,
        }])
        prediction = model.predict(application)[0]
        probs = model.predict_proba(application)[0]
        st.session_state["loan_result"] = {
            "application": application.to_dict(orient="records")[0],
            "prediction": str(prediction),
            "probabilities": {str(k): float(v) for k, v in zip(model.classes_, probs)},
        }
        st.session_state["chat_messages"] = []

result = st.session_state.get("loan_result")
if result:
    st.divider()
    st.subheader("Result")
    if result["prediction"].lower() == "approved":
        st.success(f"✅ Loan {result['prediction']}")
    else:
        st.error(f"❌ Loan {result['prediction']}")
    cols = st.columns(len(result["probabilities"]))
    for col, (label, score) in zip(cols, result["probabilities"].items()):
        col.metric(f"{label} probability", f"{score:.1%}")

    st.subheader("Why this result?")
    summary, reasons, suggestions = explain(
        model, result["application"], result["prediction"]
    )
    st.write(summary)
    for reason in reasons:
        st.markdown(f"- {reason}")
    if suggestions:
        st.markdown("**What could change the outcome**")
        for tip in suggestions:
            st.markdown(f"- {tip}")

    client = get_ai_client()
    if client is not None:
        st.subheader("AI analysis")
        if st.button("Explain this result", use_container_width=True):
            context = (
                "Explain this result. Application: " + str(result["application"])
                + ". Prediction: " + result["prediction"]
                + ". Scores: " + str(result["probabilities"])
            )
            with st.spinner("Analyzing..."):
                try:
                    answer = ai_response(client, [{"role": "user", "content": context}])
                    st.session_state["chat_messages"] = [{"role": "assistant", "content": answer}]
                except Exception:
                    st.error("The analysis is temporarily unavailable. Please try again.")
        for message in st.session_state.get("chat_messages", []):
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        question = st.chat_input("Ask a follow-up question about this application")
        if question:
            history = st.session_state.get("chat_messages", [])
            history.append({"role": "user", "content": question})
            st.session_state["chat_messages"] = history
            with st.chat_message("user"):
                st.markdown(question)
            context = ("Application: " + str(result["application"]) + ". Prediction: "
                       + result["prediction"] + ". Scores: " + str(result["probabilities"]))
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        answer = ai_response(client, [{"role": "user", "content": context}] + history)
                        st.markdown(answer)
                        st.session_state["chat_messages"].append({"role": "assistant", "content": answer})
                    except Exception:
                        st.error("The assistant could not respond. Please try again.")
                        st.session_state["chat_messages"].pop()
