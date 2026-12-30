# 🏦 Loan Default Risk Predictor

An end-to-end machine learning application that predicts loan default probability and explains individual predictions using SHAP.

**[🚀 Live Demo](https://loandefaultriskpredictor-hdl75ofdxggtywdj2ghnxm.streamlit.app/)** | **[📘 API Documentation](https://loan-default-risk-predictor-withdocker.onrender.com/docs)** | **[💻 GitHub Repository](https://github.com/AD-2007-C/LOAN_DEFAULT_RISK_PREDICTOR)**

**Tech Stack:** Python · Pandas · scikit-learn · XGBoost · SHAP · FastAPI · Streamlit · Plotly · Docker

> Educational machine learning project. Not intended for real-world lending decisions.
Overview

The application accepts an applicant's financial and credit-profile information and returns:

Estimated probability of loan default.

A model-generated decision based on a cost-sensitive threshold.

A risk classification relative to that threshold.

SHAP-based explanations showing which applicant features increased or decreased the prediction.

The application separates the user interface from the prediction service, allowing the model to be accessed independently through a REST API.

Architecture

flowchart LR
    U[Applicant] --> S[Streamlit Frontend]
    S -->|POST /predict| A[FastAPI Backend]
    A --> F[Feature Engineering]
    F --> P[Preprocessing Pipeline]
    P --> X[XGBoost Model]
    X --> R[Default Probability]
    X --> H[SHAP Explainer]
    R --> O[Decision and Probability]
    H --> O
    O --> S

Technology stack

Component

Technology

Language

Python

Data processing

Pandas, NumPy

Machine learning

scikit-learn, XGBoost

Explainable AI

SHAP

Backend

FastAPI, Pydantic

Frontend

Streamlit

Visualizations

Plotly

Model persistence

Joblib

Containerization

Docker

Deployment

Render, Streamlit Community Cloud

Machine Learning

Model development

The training workflow includes:

Exploratory data analysis and data-quality checks.

Missing-value and feature analysis.

Feature engineering.

Categorical encoding and numerical preprocessing.

Model comparison and validation.

Final model training and held-out test evaluation.

Threshold selection using an explicit misclassification-cost assumption.

The deployed model is an XGBoost binary classifier.

Feature engineering

The pipeline creates additional financial indicators from the applicant's original inputs.

Engineered feature

Calculation

Annual income

Monthly income × 12

Loan-to-income ratio

Loan amount / Annual income

Principal-to-income ratio

(Loan amount / Loan term) / Monthly income

These transformations are implemented in backend/credit_features.py and are included in the saved scikit-learn pipeline. This ensures that training and inference use the same feature transformations.

Prediction scope

The deployed model is scoped to applications with the required financial information recorded:

Loan-to-value ratio (LTV)

Debt-to-income ratio (DTI)

Income

Applications outside this scope should be referred for manual review rather than treated as valid model predictions.

Model Evaluation

The deployed model metadata records the following results on a held-out test set.

Metric

Result

ROC-AUC

0.7801

PR-AUC / Average Precision

0.5358

Test observations

24,818

Model version

v2-complete-rows

The test set is separate from the validation data used for model selection and threshold selection.

Decision threshold

The deployed decision threshold is 0.37.

Threshold selection uses an assumed cost ratio:

False negative (missed defaulter): 5

False positive (incorrectly flagged borrower): 1

The threshold is selected on validation data by minimizing the specified expected misclassification cost.

A prediction at or above the threshold is flagged for review. A prediction below it receives the model's APPROVE output.

The threshold is a configurable modelling decision, not a universal lending standard.

Explainable AI with SHAP

The application uses shap.TreeExplainer to explain individual XGBoost predictions.

For each prediction, the backend:

Transforms the applicant's inputs using the fitted preprocessing pipeline.

Calculates SHAP contributions.

Groups one-hot encoded categorical contributions back into their original features.

Returns the most influential factors through the API.

The frontend visualizes these contributions using an interactive Plotly bar chart.

Positive SHAP contributions push the model prediction towards default.

Negative SHAP contributions push the prediction away from default.

This provides an interpretable view of why the model produced a particular estimate.

Application Features

Applicant input interface

The Streamlit application accepts:

Loan amount

Monthly income

Loan term

Credit score

Loan-to-value ratio

Debt-to-income ratio

Negative amortization

Loan limit

Age group

Loan purpose

Pre-approval status

Credit worthiness

Categorical options are fetched dynamically from the backend rather than independently hardcoded in the frontend.

Risk assessment

After submission, the application displays the estimated default probability, decision, threshold and risk classification.

Feature-level explanations

A SHAP visualization presents the most influential factors, with a contribution table showing the applicant values and direction of impact.

REST API

The FastAPI service exposes the following endpoints:

Endpoint

Method

Purpose

/health

GET

Service status, model version and explanation availability

/schema

GET

Valid categorical input values

/model-info

GET

Model version, threshold, scope and test metrics

/predict

POST

Default probability, decision and SHAP explanations

Interactive API documentation:

Open Swagger UI

Example prediction request

curl -X POST \
  https://loan-default-risk-predictor-withdocker.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{
    "loan_amount": 250000,
    "income": 6000,
    "term": 360,
    "Credit_Score": 720,
    "LTV": 78.5,
    "dtir1": 36,
    "Neg_ammortization": "not_neg",
    "age": "35-44",
    "loan_purpose": "p1",
    "loan_limit": "cf",
    "approv_in_adv": "nopre",
    "Credit_Worthiness": "l1"
  }'

Example response structure (illustrative values):

{
  "default_probability": 0.14,
  "decision": "APPROVE",
  "threshold": 0.37,
  "model_version": "v2-complete-rows",
  "reasons": [
    {
      "feature": "LTV",
      "value": 78.5,
      "shap_log_odds": 0.31,
      "effect": "raises risk"
    }
  ]
}

Repository Structure

LOAN_DEFAULT_RISK_PREDICTOR/
│
├── backend/
│   ├── main.py
│   ├── credit_features.py
│   ├── model_meta.json
│   └── loan_defaulter_pipeline.joblib
│
├── frontend/
│   ├── app.py
│   └── requirements.txt
│
├── Loan_Defaulter_BinaryClassifier_new.ipynb
├── DockerFile
├── requirements.txt
├── runtime.txt
└── README.md

Run Locally

1. Clone the repository

git clone https://github.com/AD-2007-C/LOAN_DEFAULT_RISK_PREDICTOR.git

cd LOAN_DEFAULT_RISK_PREDICTOR

2. Set up the backend

python3.12 -m venv .venv

source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

Start the FastAPI service from the repository root:

uvicorn backend.main:app --reload

The API will be available at:

http://127.0.0.1:8000

Swagger documentation:

http://127.0.0.1:8000/docs

3. Set up the frontend

Open a second terminal:

cd LOAN_DEFAULT_RISK_PREDICTOR

source .venv/bin/activate

pip install streamlit requests plotly

Run the Streamlit application:

API_URL=http://127.0.0.1:8000 streamlit run frontend/app.py

The frontend will connect to the local FastAPI backend.

Deployment

The project uses two independently deployed services:

Service

Platform

FastAPI prediction API

Render

Streamlit web application

Streamlit Community Cloud

The frontend communicates with the backend through the API_URL environment variable.

The backend is containerized using Docker, with the model pipeline and metadata loaded during application startup.

Limitations and Responsible Use

The model is trained on a public dataset and has not been validated on a real lender's portfolio.

The model only supports applications within its defined input scope.

Age is included as a model feature; fairness and error rates across demographic groups require further auditing.

The dataset covers a limited time period, and temporal drift has not been fully evaluated.

The provenance of some dataset fields, including credit worthiness, is not fully documented.

The API currently does not implement authentication or authorization.

SHAP explanations describe the model's behavior; they do not establish causation.

This project is intended for experimentation and demonstration, not actual credit approval or rejection.

Future Improvements

Probability calibration and reliability analysis.

Fairness and subgroup performance audits.

Temporal validation and drift monitoring.

API authentication and rate limiting.

Automated model and API testing.

Production monitoring and model-version tracking.

Built by AD-2007-C.
