# Loan Approval Classifier with AI Explanation

An educational machine-learning project that predicts a loan application's `Approval` label from loan-purpose text and applicant financial fields. It includes a Streamlit web interface and an optional OpenAI-powered explanation/follow-up assistant.

## Run it locally (recommended demo)

**The saved model is already included**, so you do not need to train it before opening the app.

1. Install Python 3.10 or 3.11.
2. Extract this project folder and open a terminal inside `loan_approval_project`.
3. (Recommended) Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   Windows PowerShell:
   ```powershell
   .venv\Scripts\Activate.ps1
   ```

   Windows Command Prompt:
   ```cmd
   .venv\Scripts\activate
   ```

   macOS/Linux:
   ```bash
   source .venv/bin/activate
   ```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the web app:

   ```bash
   streamlit run app.py
   ```

6. Streamlit opens the application in your browser (usually at `http://localhost:8501`). Enter the sample loan details and click **Predict loan approval**.

You do **not** need to run `train_model.py` for the normal demo. Run it only if you want to retrain and evaluate the model using `loan_data.csv`:

```bash
python train_model.py
```

## Deploy online for an interviewer (no local setup for the reviewer)

To share a browser link, publish this repository with Streamlit Community Cloud:

1. Push the complete `loan_approval_project` folder contents to a GitHub repository.
2. Sign in to Streamlit Community Cloud with GitHub and choose **Create app**.
3. Select your repository, branch, and `app.py` as the main file path.
4. Deploy. Streamlit will install packages from `requirements.txt` and provide a public app URL.
5. Share that URL with the interviewer. They can use the app in a browser without installing Python or running commands.

The AI explanation is optional. To enable it on the hosted app, add `OPENAI_API_KEY` and (optionally) `OPENAI_MODEL` in the app's **Secrets** settings. Do not put the key in GitHub. Without the secret, the prediction interface still works.

## Optional AI explanation

The prediction interface works without an OpenAI API key. To enable the explanation and follow-up assistant:

1. Copy `.env.example` to `.env` in this folder.
2. Add your own API key to `OPENAI_API_KEY` in `.env`.
3. Optionally set `OPENAI_MODEL` to a model available to your API account.
4. Restart Streamlit.

Never commit `.env` or share your API key. API usage may incur charges. If the key is not configured, loan prediction remains available and only the AI explanation is disabled.

## Files

- `app.py` — Streamlit user interface.
- `loan_approval_pipeline.pkl` — saved preprocessing + Random Forest pipeline.
- `predict.py` — command-line prediction option.
- `train_model.py` — model training/evaluation script.
- `ai_assistant.py` — command-line AI explanation and follow-up assistant.
- `loan_data.csv` — training/evaluation dataset.
- `loan_project.ipynb` — notebook workflow.
- `.env.example` — private API-key configuration template.

## Recorded evaluation

The included `TEST_REPORT.txt` records results from the corrected model run: 24,000 rows, 19,200 training rows, 4,800 test rows, 96.56% accuracy, and 96.36% balanced accuracy. These are recorded results for that run, not a guarantee of future performance.

## Important limitations

- This is an educational classification project, not a validated credit-risk system. Do not use it to make real lending decisions.
- Model probability scores are not guaranteed real-world approval chances.
- The AI assistant explains the model output; it cannot know the actual reasons a bank or lender would approve or reject an application.
- Only load pickle/joblib files that you created or trust. Scikit-learn model files may not be compatible across library versions.
