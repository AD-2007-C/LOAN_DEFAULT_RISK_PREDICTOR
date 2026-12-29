# 🏦 Loan Default Risk Predictor

An end-to-end machine learning project that estimates the probability a loan will default and **explains which factors pushed that estimate up or down**. It covers the full path: data audit, model, explainable API and a web app.

| | |
|---|---|
| **Live demo** | 🔧 FILL: your Streamlit link |
| **API docs** | https://loandefaultriskpredictor-production.up.railway.app/docs |
| **Stack** | Python · pandas · scikit-learn · XGBoost · SHAP · FastAPI · Streamlit · Railway |

> Educational project. It is not a real lending decision tool.

---

## The key finding: a data artifact inflated my first model

My first version scored **ROC-AUC ≈ 0.87** with 0.74 precision and 0.69 recall. Those numbers did not hold up.

While auditing missing values I found that the dataset has three very different groups of rows:

| Group | Rows | Default rate | What is blank |
|---|---:|---:|---|
| Complete applications | 124,437 | 16.3% | nothing relevant |
| No income recorded | 9,135 | 13.4% | debt-to-income (99% of these rows) |
| **No property value** | **15,098** | **100%** | LTV, debt-to-income, `rate_of_interest`, `Upfront_charges`, `Interest_rate_spread` (all 100%) |

That is 148,670 rows overall, with a 24.6% default rate. Every one of the 15,098 "no property value" rows is a default, and together they hold about **41% of all defaulters**. A real loan portfolio does not behave like this, so I treated the block as a **recording artifact, not credit risk**. A model can score well simply by noticing which fields are blank.

I tested this directly on the validation set, using the same model scored on different slices:

| Scored on | Rows | ROC-AUC | PR-AUC |
|---|---:|---:|---:|
| All validation rows (my original headline) | 29,734 | 0.869 | 0.807 |
| Only rows with real `LTV` and `dtir1` | 24,945 | **0.783** | 0.548 |
| Only rows with blank fields | 4,789 | 0.978 | 0.991 |
| Model **trained** on complete rows, scored on complete rows | 24,945 | 0.785 | 0.552 |

Two more signals pointed the same way:

- The model scored 0.978 on the blank rows, which is far too easy to be real credit signal.
- The SHAP weight of `LTV` fell from 0.978 to 0.488 once the blank rows were removed from the evaluation.

Training on complete rows only costs nothing on the realistic use case (0.783 vs 0.785), so the final model is **scoped to applications with income, property value and debt-to-income on file**. Everything below reports the honest, scoped numbers.

Earlier in the project I had already removed three columns (`rate_of_interest`, `Upfront_charges`, `Interest_rate_spread`) because their missingness tracked the outcome.

## Results

Evaluated on a held-out test set (about 25,000 rows) that was never used for training, early stopping, model selection or choosing the threshold. The split is 60/20/20 and stratified.

| Metric | Value |
|---|---|
| ROC-AUC | 🔧 FILL: test ROC-AUC |
| PR-AUC (default rate on these rows is about 16%) | 🔧 FILL: test PR-AUC |

A ROC-AUC in the high 0.70s is realistic for default prediction from application-time data alone, because much of what causes a default (job loss, illness, house prices) happens after the loan is issued. Results in the 0.90s on this kind of task usually point to leakage, which is exactly what the earlier 0.87 turned out to be.

XGBoost, a neural network and logistic regression were compared on the validation set, and XGBoost is the model deployed. 🔧 FILL: one-line result, for example "XGBoost 0.78 vs logistic regression 0.77".

**Ranking quality:** 🔧 FILL: one sentence from your decile lift table, for example "the riskiest 20% of applicants contain X% of all defaulters (Y× lift)".

**Decision threshold:** applications are flagged for review when the predicted probability is at least 🔧 FILL: your threshold. It was chosen on the validation set by minimising expected cost, assuming a missed defaulter costs 🔧 FILL: your cost ratio times a wrongly flagged good borrower. Precision and recall depend on this choice, so I don't quote them as single numbers.

## How it works

```mermaid
flowchart LR
  U[User] --> S[Streamlit app]
  S -->|POST predict| A[FastAPI backend]
  A --> P[Pipeline: features, preprocessing, XGBoost]
  A --> H[SHAP explainer]
  P --> A
  H --> A
  A -->|probability, decision, reasons| S
```

1. **Scope:** applications with `LTV`, `dtir1` (debt-to-income) and `income` recorded. Anything else is out of scope and belongs in manual review.
2. **Features:** loan amount, monthly income, term, LTV, debt-to-income, credit score, negative amortization, loan limit, pre-approval status, age group, loan purpose and credit worthiness, plus engineered ratios: loan to annual income and monthly principal to income.
3. **Model:** XGBoost with early stopping on a validation set. Class weights are not used, so the predicted probabilities stay close to real default rates.
4. **One pipeline:** feature engineering, imputation and encoding are all inside a single scikit-learn pipeline (`backend/credit_features.py`), so the API applies exactly the same transformations as training.
5. **Explainability:** every prediction returns its top SHAP factors, with one-hot columns grouped back into the original field (all the loan-purpose columns count as one factor).

## API

`POST /predict`

```bash
curl -X POST https://loandefaultriskpredictor-production.up.railway.app/predict \
  -H "Content-Type: application/json" \
  -d '{"loan_amount": 250000, "income": 6000, "term": 360, "Credit_Score": 720,
       "LTV": 78.5, "dtir1": 36, "Neg_ammortization": "not_neg", "age": "35-44",
       "loan_purpose": "p1", "loan_limit": "cf", "approv_in_adv": "nopre"}'
```

Example response shape (values are illustrative):

```json
{
  "default_probability": 0.14,
  "decision": "APPROVE",
  "threshold": 0.20,
  "model_version": "v2-complete-rows",
  "reasons": [
    {"feature": "LTV", "value": 78.5, "shap_log_odds": 0.31, "effect": "raises risk"}
  ]
}
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Probability, decision and top risk factors |
| `GET /schema` | Valid values for each categorical field |
| `GET /model-info` | Model version, threshold, scope and test metrics |
| `GET /health` | Service status |

`LTV`, `dtir1` and `income` are required. Unknown category values return a clear `422` error that lists the allowed values.

## Repository layout

```
backend/    FastAPI service, model pipeline, feature code, model metadata
frontend/   Streamlit app (dropdowns and metrics are read from the API)
Notebook/   Full analysis: EDA, leakage audit, ablations, modelling, SHAP
```

## Run locally

```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload            # http://127.0.0.1:8000/docs

# in a second terminal
pip install streamlit requests
API_URL=http://127.0.0.1:8000 streamlit run frontend/app.py
```

## Limitations and responsible use

- The model does not score applications with missing property value or income, because the data for those rows looks unreliable.
- `age` is a sensitive attribute in lending and is currently one of the inputs. I have not yet audited error rates across age groups.
- The data covers a single year and I used a random split, so I could not test for drift over time.
- It is one public dataset. A real lender would need to validate the model on its own data and monitor it in production.
- The `Credit_Worthiness` field comes from the dataset and its origin is undocumented, so its contribution should be treated with caution.
- The API has no authentication, which is fine for a demo but not for production.

## What I would do next

Calibration plot, a fairness audit across more groups, drift monitoring on input features, and checking extra columns such as property value and occupancy type through the same leakage audit before using them.

## Data

🔧 FILL: link to the dataset source (Loan_Default.csv). The raw CSV is not included in this repository.

---

Built by [AD-2007-C](https://github.com/AD-2007-C).