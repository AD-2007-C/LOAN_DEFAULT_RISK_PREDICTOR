import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
 
TARGET = "Status"
 
RAW_NUM_COLS = ["loan_amount", "income", "term", "LTV", "dtir1", "Credit_Score"]
RAW_CAT_COLS = [
    "Neg_ammortization",
    "loan_limit",
    "approv_in_adv",
    "age",
    "loan_purpose",
    "Credit_Worthiness",
]
FEATURE_COLS = RAW_NUM_COLS + RAW_CAT_COLS
 
 
class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
 
    def transform(self, X):
        df = X.copy()
 
        # API payloads can arrive as strings/None; coercing is a no-op on clean floats.
        for c in ("loan_amount", "income", "term"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
 
        df["annual_income"] = df["income"] * 12.0
 
        annual_safe = df["annual_income"].replace(0, np.nan)
        df["loan_income_ratio"] = df["loan_amount"] / annual_safe
 
        term_safe = df["term"].replace(0, np.nan)
        income_safe = df["income"].replace(0, np.nan)
        ratio = (df["loan_amount"] / term_safe) / income_safe
        df["principal_to_income_ratio"] = np.clip(ratio, 0.0, 1.0)
 
        return df
 