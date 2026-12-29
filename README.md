# Loan Default Risk Predictor

Predicts the probability that a mortgage-style loan defaults, and **explains which factors pushed the estimate up or down**. Built end to end: data audit, model, explainable API, web app.

- **Live demo:** TODO add your Streamlit URL
- **API docs:** https://loandefaultriskpredictor-production.up.railway.app/docs
- **Stack:** XGBoost · scikit-learn · SHAP · FastAPI · Streamlit · Railway

> Educational project. Not a real lending decision tool.

---

## The most important finding: a data artifact inflated the first model

My first model reached **ROC-AUC 0.87**. That number was misleading. Auditing missing values showed that about **10% of the rows (15,098 of 148,670) have no property value, no debt-to-income ratio, and no interest-rate fields, and every one of them is labelled as a default**. A real portfolio does not behave that way, so these rows look like a recording artifact, not credit risk. About 41% of all defaulters sit in this block, so a model can score well just by noticing which fields are blank.

Validation ROC-AUC of the same model, scored on different subsets:

| Scored on | ROC-AUC |
|---|---|
| All rows (original headline) | 0.869 |
| Rows with real `LTV` and `dtir1` only | **0.783** |
| Rows with blank fields only | 0.978 (suspiciously easy) |
| Model trained on complete rows only, scored on complete rows | 0.785 |

I excluded the artifact rows, retrained, and report the honest number. Training on complete rows costs nothing on the realistic use case (0.783 vs 0.785).

Earlier I had already removed three columns (`rate_of_interest`, `Upfront_charges`, `Interest_rate_spread`) because their missingness tracked the outcome.

## Results (held-out test set)

TODO: fill from the final run (Cell 5 of `validation_cells.py` and `model_meta.json`).

| Metric | Value |
|---|---|
| ROC-AUC | TODO |
| PR-AUC | TODO (default rate on these rows is about 16%) |
| 95% CI for ROC-AUC (bootstrap) | TODO |
| Logistic regression baseline ROC-AUC | TODO |

Metrics come from rows never used for training, early stopping or choosing the threshold (60/20/20 stratified split).

**Ranking quality (test set):** TODO paste the decile lift table, for example "the riskiest 20% of applicants contain X% of all defaulters".

**Decision threshold:** TODO value, chosen on the validation set by minimising expected cost, assuming a missed defaulter costs 5× a wrongly flagged good borrower (TODO state your own justification). Precision and recall depend on this choice, so they are reported as a trade-off table rather than a single number:

TODO paste a short threshold / precision / recall / approval-rate table.

## How it works

1. **Scope:** applications with property value (`LTV`), debt-to-income and income on file. Others are out of scope and should go to manual review.
2. **Features:** loan amount, income, term, LTV, DTI, credit score, a few categorical fields, plus engineered ratios (loan / annual income, monthly principal / income).
3. **Model:** XGBoost with early stopping on a validation set. No class weights, so predicted probabilities stay close to real default rates.
4. **Pipeline:** feature engineering, imputation and encoding all live inside one scikit-learn pipeline (`backend/credit_features.py`), so the API gets exactly the same transformations as training.
5. **Explainability:** every prediction returns its top SHAP factors, grouped back to the original fields (for example all one-hot columns of loan purpose count as one factor).

## API

`POST /predict`

```bash
curl -X POST https://loandefaultriskpredictor-production.up.railway.app/predict \
  -H "Content-Type: application/json" \
  -d '{"loan_amount":250000,"income":6000,"term":360,"Credit_Score":720,
       "LTV":78.5,"dtir1":36,"Neg_ammortization":"not_neg","age":"35-44",
       "loan_purpose":"p1","loan_limit":"cf","approv_in_adv":"nopre"}'
```

Response shape (values illustrative):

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

Other endpoints: `GET /health`, `GET /schema` (valid category values), `GET /model-info` (version, threshold, scope, test metrics). `LTV`, `dtir1` and `income` are required; unknown categories get a clear 422 error.

## Repository layout

```
backend/    FastAPI service, model pipeline, feature code, model metadata
frontend/   Streamlit app (reads dropdown values and metrics from the API)
Notebook/   Full analysis: EDA, leakage audit, ablations, modelling, SHAP
```

## Run locally

```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload          # http://127.0.0.1:8000/docs

# in another terminal
pip install streamlit requests
API_URL=http://127.0.0.1:8000 streamlit run frontend/app.py
```

## Limitations and responsible use

- The model never scores applications with missing property value or income; the data for those rows looks unreliable.
- `age` is a sensitive attribute in lending and is currently a feature. TODO add your fairness check by age group, or state that you plan to review it.
- Trained on a single public dataset; real-world performance would need validation on a lender's own data and monitoring for drift.
- The `Credit_Worthiness` field comes from the dataset and its origin is undocumented, so treat its contribution with caution.

## What I would do next

Calibration plot, drift monitoring on input features, fairness audit across more groups, and checking extra columns (property value, occupancy type) through the same leakage audit before adding them.