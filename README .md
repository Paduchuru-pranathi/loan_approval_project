# Loan Approval Predictor

A machine-learning web app that predicts whether a loan application will be **Approved** or **Rejected** and explains the result in plain language.

**🔗 Live demo:** [loan-approval-predicator-project.streamlit.app](https://loan-approval-predicator-project.streamlit.app/)

## Features

- Predicts loan approval from the loan purpose and applicant financial details
- Shows approval and rejection probabilities
- **"Why this result?"** section that lists the key factors and what could change the outcome
- Optional AI analysis and follow-up chat powered by OpenAI

## Tech Stack

Python · scikit-learn (TF-IDF + Random Forest pipeline) · pandas · Streamlit · OpenAI API (optional)

## Model Performance

Stratified 80/20 train-test split on 24,000 records (4,800 test rows).

| Metric | Score |
|---|---|
| Accuracy | 96.6% |
| Balanced accuracy | 96.5% |
| Approved class precision / recall | 0.85 / 0.96 |

The dataset is synthetic, and credit score and employment status drive most decisions. The loan-purpose text contributes very little, which `train_model.py` shows by comparing the model with and without it.

## Run Locally

```bash
git clone https://github.com/Paduchuru-pranathi/loan_approval_project.git
cd loan_approval_project
pip install -r requirements.txt
streamlit run app.py
```

The trained model is included, so no training is needed. To retrain and re-evaluate:

```bash
python train_model.py
```

## Optional: AI Explanation

Copy `.env.example` to `.env` and add your key:

```
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-4o-mini
```

Without a key the app works normally; only the AI section is hidden. When deploying on Streamlit Cloud, add these values under the app's **Secrets** instead of committing them.

## Project Structure

```
├── app.py                        # Streamlit web app
├── explain.py                    # Plain-language reasons for each prediction
├── train_model.py                # Training and evaluation
├── predict.py                    # Command-line prediction
├── ai_assistant.py               # Command-line AI assistant
├── loan_approval_pipeline.pkl    # Saved model pipeline
├── loan_data.csv                 # Dataset
├── loan_project.ipynb            # Notebook workflow
├── model_report.txt              # Latest evaluation output
├── requirements.txt
└── .env.example
```
