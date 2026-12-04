"""Optional ChatGPT-style explanation and follow-up assistant for a prediction."""
import os
from dotenv import load_dotenv

load_dotenv()

def chat_about_prediction(application, prediction, probabilities):
    """Answer follow-up questions using the prediction context."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("\\nAI explanation is not configured. Add OPENAI_API_KEY to your local .env file.")
        return

    try:
        from openai import OpenAI
    except ImportError:
        print("\\nOpenAI package is missing. Run: pip install -r requirements.txt")
        return

    model_name = os.getenv("OPENAI_MODEL", "gpt-5.5")
    client = OpenAI(api_key=api_key)

    probability_text = ", ".join(
        f"{label}: {float(prob):.2%}" for label, prob in probabilities.items()
    )
    context = (
        f"Application fields: {application.to_dict(orient='records')[0]}\\n"
        f"ML model prediction: {prediction}\\n"
        f"Model probability scores: {probability_text}"
    )

    instructions = (
        "You are an educational loan-application model explainer. Explain the model output "
        "in simple, neutral language using only the supplied application fields and model output. "
        "Do not claim to know the actual reasons a lender would approve or reject an application. "
        "Do not invent thresholds, bank policies, or causal explanations. Make clear that model "
        "probabilities are not guaranteed real-world approval chances and this project is not "
        "validated for lending decisions. If asked for financial/legal advice, give general "
        "educational information only."
    )

    print("\\nAI explanation assistant (type 'exit' to stop).")
    history = [{"role": "developer", "content": instructions},
               {"role": "user", "content": "Explain this model result:\\n" + context}]
    try:
        response = client.responses.create(
            model=model_name,
            input=history,
        )
        answer = response.output_text
        print("\\nAI:", answer)
        history.append({"role": "assistant", "content": answer})
    except Exception as exc:
        print(f"\\nCould not get AI explanation: {exc}")
        return

    while True:
        question = input("\\nAsk a follow-up question (or type 'exit'): ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        history.append({"role": "user", "content": question})
        try:
            response = client.responses.create(model=model_name, input=history)
            answer = response.output_text
            print("\\nAI:", answer)
            history.append({"role": "assistant", "content": answer})
        except Exception as exc:
            print(f"Could not get AI response: {exc}")
            history.pop()
            break
