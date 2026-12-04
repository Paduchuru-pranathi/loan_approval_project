# Loan Approval Classifier (Fixed)

A machine-learning project that predicts the `Approval` label using the loan purpose text and applicant financial fields.

## Files
- `loan_data.csv` — dataset used for training and evaluation.
- `train_model.py` — trains and evaluates the complete pipeline.
- `predict.py` — loads the saved pipeline and predicts one new application.
- `loan_approval_pipeline.pkl` — fitted preprocessing + classifier pipeline.
- `loan_project.ipynb` — updated notebook workflow.

## Setup

Use Python 3.10 or 3.11 in a virtual environment.

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

## Train and evaluate

Keep `loan_data.csv` in the same folder as the scripts, then run:

```bash
python train_model.py
```

The script performs a stratified 80/20 train-test split, fits preprocessing only on the training data, prints accuracy, balanced accuracy, a classification report and a confusion matrix, then saves the entire fitted pipeline.

## Make a prediction

```bash
python predict.py
```

Enter the loan purpose, income, credit score, loan amount, debt-to-income ratio and employment status when prompted.

## Important modelling notes

- Text vectorisation and categorical encoding are fitted inside a scikit-learn `Pipeline` and `ColumnTransformer`. This prevents fitting those transformations on the test set.
- The original dataset is imbalanced. The classifier uses `class_weight="balanced_subsample"`; this avoids applying SMOTE to the held-out test data.
- The saved `.pkl` file contains preprocessing and the classifier together. Do not pass raw input directly to the classifier step.
- Accuracy alone can hide poor minority-class performance. Review balanced accuracy, per-class precision/recall and the confusion matrix.
- This is an educational classification project, not a validated credit-risk system. It must not be used to make real lending decisions.
- Only load pickle/joblib files that you created or trust. Scikit-learn model files are not guaranteed to be compatible across library versions.
