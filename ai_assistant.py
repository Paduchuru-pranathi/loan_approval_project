"""Optional ChatGPT-style explanation and follow-up assistant for a prediction."""
import os
from dotenv import load_dotenv

load_dotenv()

def chat_about_prediction(application, prediction, probabilities):
    """Answer follow-up questions using the prediction context."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("\nAI explanation is not configured. Add OPENAI_API_KEY to your local .env file.")
        return

    try:
        from openai import OpenAI
    except ImportError:
        print("\nOpenAI package is missing. Run: pip install -r requirements.txt")
        return

    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    client = OpenAI(api_key=api_key)

    probability_text = ", ".join(
        f"{label}: {float(prob):.2%}" for label, prob in probabilities.items()
    )
    context = (
        f"Application fields: {application.to_dict(orient='records')[0]}\n"
        f"ML model prediction: {prediction}\n"
        f"Model probability scores: {probability_text}"
    )

    instructions = (
        "You are a loan-application analyst assistant. Explain the model's result in clear, "
        "professional language using only the supplied application fields and model scores. "
        "Point out which inputs (credit score, employment status, debt-to-income ratio, income, "
        "loan amount) look strong or weak relative to typical approval patterns, and suggest "
        "what the applicant could improve. Do not invent bank policies or specific thresholds."
    )

    print("\nAI explanation assistant (type 'exit' to stop).")
    history = [{"role": "developer", "content": instructions},
               {"role": "user", "content": "Explain this model result:\n" + context}]
    try:
        response = client.responses.create(
            model=model_name,
            input=history,
        )
        answer = response.output_text
        print("\nAI:", answer)
        history.append({"role": "assistant", "content": answer})
    except Exception as exc:
        print(f"\nCould not get AI explanation: {exc}")
        return

    while True:
        question = input("\nAsk a follow-up question (or type 'exit'): ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        history.append({"role": "user", "content": question})
        try:
            response = client.responses.create(model=model_name, input=history)
            answer = response.output_text
            print("\nAI:", answer)
            history.append({"role": "assistant", "content": answer})
        except Exception as exc:
            print(f"Could not get AI response: {exc}")
            history.pop()
            break
