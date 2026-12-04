"""Streamlit interface for the Loan Approval Classifier demo."""
from pathlib import Path
import os

import joblib
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "loan_approval_pipeline.pkl"
load_dotenv(BASE_DIR / ".env")

st.set_page_config(page_title="Loan Approval Classifier", page_icon="🏦", layout="centered")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("The saved model is missing. Ask the project owner to include loan_approval_pipeline.pkl.")
    return joblib.load(MODEL_PATH)

def get_ai_client():
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "your_api_key_here":
        return None
    try:
        from openai import OpenAI
        return OpenAI(api_key=api_key)
    except Exception as exc:
        st.error(f"Could not initialize the AI assistant: {exc}")
        return None

def ai_response(client, messages):
    model_name = os.getenv("OPENAI_MODEL", "gpt-5.5").strip()
    instructions = (
        "You are an educational assistant explaining a machine-learning loan prediction. "
        "Use only the application fields, model prediction, and model probability scores supplied. "
        "Do not claim to know why a real bank would approve or reject an application. Do not invent "
        "bank rules or thresholds. Explain that model probabilities are not guaranteed real-world "
        "approval chances and that this educational project is not validated for lending decisions. "
        "Use simple, clear language."
    )
    response = client.responses.create(model=model_name, instructions=instructions, input=messages)
    return response.output_text

st.title("🏦 Loan Approval Classifier")
st.write("Enter sample applicant details to see the machine-learning model's prediction.")
st.caption("Educational demonstration only — not a real lending or credit decision.")

try:
    model = load_model()
except Exception as exc:
    st.error(f"Unable to load the saved model: {exc}")
    st.stop()

with st.form("loan_application"):
    loan_purpose = st.text_area("Loan purpose", placeholder="Example: I need a loan for education expenses.")
    c1, c2 = st.columns(2)
    with c1:
        income = st.number_input("Annual income", min_value=0.0, value=800000.0, step=10000.0)
        credit_score = st.number_input("Credit score", min_value=300, max_value=850, value=720, step=1)
        employment = st.selectbox("Employment status", ["employed", "unemployed"])
    with c2:
        loan_amount = st.number_input("Loan amount", min_value=0.0, value=300000.0, step=5000.0)
        dti_ratio = st.number_input("Debt-to-income ratio (%)", min_value=0.0, max_value=100.0, value=25.0, step=1.0)
    submitted = st.form_submit_button("Predict loan approval", type="primary", use_container_width=True)

if submitted:
    if not loan_purpose.strip():
        st.warning("Please enter the loan purpose before predicting.")
    else:
        application = pd.DataFrame([{
            "Text": loan_purpose.strip(),
            "Income": income,
            "Credit_Score": int(credit_score),
            "Loan_Amount": loan_amount,
            "DTI_Ratio": dti_ratio,
            "Employment_Status": employment,
        }])
        prediction = model.predict(application)[0]
        probs = model.predict_proba(application)[0] if hasattr(model, "predict_proba") else []
        probability_map = dict(zip(model.classes_, probs)) if len(probs) else {}
        st.session_state["loan_result"] = {
            "application": application.to_dict(orient="records")[0],
            "prediction": str(prediction),
            "probabilities": {str(k): float(v) for k, v in probability_map.items()},
        }
        st.session_state["chat_messages"] = []

result = st.session_state.get("loan_result")
if result:
    st.divider()
    st.subheader("Prediction result")
    if result["prediction"].lower() == "approved":
        st.success(f"Model prediction: {result['prediction']}")
    else:
        st.warning(f"Model prediction: {result['prediction']}")
    if result["probabilities"]:
        st.write("**Model probability scores**")
        cols = st.columns(len(result["probabilities"]))
        for col, (label, score) in zip(cols, result["probabilities"].items()):
            col.metric(label, f"{score:.2%}")
    st.info("These are model scores, not guaranteed real-world approval chances or a lender's decision.")

    st.subheader("AI explanation and follow-up")
    client = get_ai_client()
    if client is None:
        st.caption("AI assistant is optional. The prediction works without an API key. To enable explanations, configure OPENAI_API_KEY in a private .env file or the deployment's secrets.")
    else:
        if st.button("Explain this prediction", use_container_width=True):
            context = (
                "Explain this model result. Application fields: " + str(result["application"])
                + ". Model prediction: " + result["prediction"]
                + ". Model probability scores: " + str(result["probabilities"])
            )
            with st.spinner("Generating explanation..."):
                try:
                    answer = ai_response(client, [{"role": "user", "content": context}])
                    st.session_state["chat_messages"] = [{"role": "assistant", "content": answer}]
                except Exception as exc:
                    st.error(f"The AI explanation could not be generated: {exc}")
        for message in st.session_state.get("chat_messages", []):
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        question = st.chat_input("Ask a follow-up question about this prediction")
        if question:
            history = st.session_state.get("chat_messages", [])
            history.append({"role": "user", "content": question})
            st.session_state["chat_messages"] = history
            with st.chat_message("user"):
                st.markdown(question)
            context = "Application: " + str(result["application"]) + ". Prediction: " + result["prediction"] + ". Scores: " + str(result["probabilities"])
            api_history = [{"role": "user", "content": context}] + history
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        answer = ai_response(client, api_history)
                        st.markdown(answer)
                        st.session_state["chat_messages"].append({"role": "assistant", "content": answer})
                    except Exception as exc:
                        st.error(f"The AI assistant could not respond: {exc}")
                        st.session_state["chat_messages"].pop()
