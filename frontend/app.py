"""
frontend/app.py - Streamlit front end for the Loan Default Risk API.

Talks to the FastAPI backend (backend/main.py). Dropdown options and the model's
numbers come FROM the API (/schema, /model-info), so this file never hard-codes
category strings or metrics that could drift out of date.

Set API_URL (environment variable) to point at a different backend, e.g. localhost:
    API_URL=http://127.0.0.1:8000 streamlit run frontend/app.py
"""
import os

import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go

API_BASE = os.environ.get(
    "API_URL",
    "https://loan-default-risk-predictor-withdocker.onrender.com"
).rstrip("/")

st.set_page_config(page_title="Loan Default Risk Predictor", page_icon="🏦", layout="wide")

# --------------------------------------------------------------------------- helpers
FRIENDLY = {
    "LTV": "Loan-to-value (LTV)",
    "dtir1": "Debt-to-income (DTI)",
    "Credit_Score": "Credit score",
    "loan_amount": "Loan amount",
    "income": "Monthly income",
    "annual_income": "Annual income",
    "term": "Loan term (months)",
    "loan_income_ratio": "Loan / annual income",
    "principal_to_income_ratio": "Monthly principal / income",
    "Neg_ammortization": "Negative amortization",
    "loan_limit": "Loan limit",
    "approv_in_adv": "Pre-approval",
    "age": "Age group",
    "loan_purpose": "Loan purpose",
    "Credit_Worthiness": "Credit worthiness",
}
# Friendly labels for known category codes. Unknown codes fall back to the raw value.
LABELS = {
    "Neg_ammortization": {"neg_amm": "Yes", "not_neg": "No"},
    "loan_limit": {"cf": "Conforming (cf)", "ncf": "Non-conforming (ncf)"},
    "approv_in_adv": {"pre": "Pre-approved", "nopre": "Not pre-approved"},
}
AGE_ORDER = ["<25", "25-34", "35-44", "45-54", "55-64", "65-74", ">74"]
NOT_PROVIDED = "Not provided"
DECISION_TEXT = {"APPROVE": "Standard approval", "FLAG_FOR_REVIEW": "Refer for review"}


@st.cache_data(ttl=600, show_spinner=False)
def fetch_json(path: str):

    r = requests.get(f"{API_BASE}{path}", timeout=30)
    r.raise_for_status()
    return r.json()


def fmt_value(v):
    if v is None:
        return "-"
    if isinstance(v, (int, float)):
        return f"{v:,.2f}"
    return LABELS.get("", {}).get(v, str(v))


def error_text(resp: requests.Response) -> str:
    try:
        detail = resp.json().get("detail", resp.text)
    except ValueError:
        return resp.text[:300]
    if isinstance(detail, list):  # pydantic validation errors
        return "; ".join(f"{'.'.join(map(str, d.get('loc', [])[1:]))}: {d.get('msg')}" for d in detail)
    return str(detail)


# --------------------------------------------------------------------------- sidebar / header
with st.sidebar:
    st.header("About")
    st.write(
        "Loan Default Risk Predictor\n\n"
        "Model: XGBoost\n\nBackend: FastAPI\n\nFrontend: Streamlit"
    )
    st.caption("Educational demo. Not a real lending decision.")

st.title("🏦 Loan Default Risk Predictor")
st.markdown(
    "Estimates the probability that a loan defaults, and **explains which factors "
    "pushed the estimate up or down**."
)

# Load the valid dropdown values from the API (so they always match the trained model).
try:
    schema = fetch_json("/schema")
except Exception as exc:
    st.warning(
        "The prediction service is not reachable yet. If it was idle it may be waking up; "
        "wait a few seconds and refresh the page."
    )
    st.caption(f"Details: {exc}")
    st.stop()

try:
    info = fetch_json("/model-info")
except Exception:
    info = None

if info and info.get("scope"):
    st.info(f"**Scope:** {info['scope']}")

st.divider()

# --------------------------------------------------------------------------- inputs
def pick(col: str, label: str, optional: bool = False):
    opts = list(schema.get(col, []))
    if col == "age":
        opts.sort(key=lambda a: AGE_ORDER.index(a) if a in AGE_ORDER else 99)
    if optional:
        opts = [NOT_PROVIDED] + opts
    value = st.selectbox(label, opts, format_func=lambda v: LABELS.get(col, {}).get(v, v))
    return None if value == NOT_PROVIDED else value


col1, col2 = st.columns(2)
with col1:
    st.subheader("Financial information")
    loan_amount = st.number_input("Loan amount", min_value=1.0, value=250000.0)
    income = st.number_input("Monthly income", min_value=1.0, value=6500.0)
    term = st.number_input("Loan term (months)", min_value=1.0, value=360.0)
    credit_score = st.number_input("Credit score", min_value=300.0, max_value=900.0, value=720.0)

with col2:
    st.subheader("Risk profile")
    ltv = st.number_input("Loan-to-value ratio, LTV (%)", min_value=0.0, value=75.0)
    dti = st.number_input("Debt-to-income ratio, DTI (%)", min_value=0.0, value=35.0)
    neg_am = pick("Neg_ammortization", "Negative amortization")
    loan_limit = pick("loan_limit", "Loan limit")

st.divider()
col3, col4 = st.columns(2)
with col3:
    age = pick("age", "Age group")
    purpose = pick("loan_purpose", "Loan purpose")
with col4:
    approv = pick("approv_in_adv", "Pre-approval status")
    worthiness = pick("Credit_Worthiness", "Credit worthiness (optional)", optional=True)

st.divider()

# --------------------------------------------------------------------------- predict
if st.button("🔍 Assess risk", use_container_width=True):
    payload = {
        "loan_amount": loan_amount,
        "income": income,
        "term": term,
        "Credit_Score": credit_score,
        "LTV": ltv,
        "dtir1": dti,
        "Neg_ammortization": neg_am,
        "loan_limit": loan_limit,
        "approv_in_adv": approv,
        "age": age,
        "loan_purpose": purpose,
        "Credit_Worthiness": worthiness,
    }

    with st.spinner("Scoring application..."):
        try:
            response = requests.post(f"{API_BASE}/predict", json=payload, timeout=60)
        except requests.RequestException as exc:
            st.error(f"Could not reach the prediction service: {exc}")
            st.stop()

    if response.status_code != 200:
        st.error(f"The service rejected this request ({response.status_code}).")
        st.write(error_text(response))
        st.stop()

    result = response.json()
    prob = result["default_probability"]
    threshold = result["threshold"]
    decision = result["decision"]
    reasons = result.get("reasons", [])

    # Risk tiers are defined relative to the model's own review threshold, which was
    # chosen from the cost of missing a defaulter vs. wrongly flagging a good borrower.
    if prob >= threshold:
        tier, tier_msg, show = "🔴 Higher risk", "Above the review threshold. Refer to an underwriter.", st.error
    elif prob >= 0.5 * threshold:
        tier, tier_msg, show = "🟡 Moderate risk", "Below the review threshold but not clearly low. A quick check is sensible.", st.warning
    else:
        tier, tier_msg, show = "🟢 Lower risk", "Well below the review threshold.", st.success

    st.subheader("Risk assessment")
    a, b, c = st.columns(3)
    a.metric("Default probability", f"{prob * 100:.1f}%")
    b.metric("Decision", DECISION_TEXT.get(decision, decision))
    c.metric("Review threshold", f"{threshold * 100:.0f}%")

    st.progress(min(max(prob, 0.0), 1.0))
    st.subheader(tier)
    show(tier_msg)

    # ---- explanation
    
# ---- SHAP explanation
    st.divider()
    st.subheader("Risk explanation")
    st.caption(
    "Understand which applicant characteristics increased or reduced "
    "the model's estimated default risk."
)

    if reasons:
      rows = [
        {
            "Feature": FRIENDLY.get(r["feature"], r["feature"]),
            "Applicant value": LABELS.get(r["feature"], {}).get(
                r["value"], fmt_value(r["value"])
            ),
            "Impact": float(r["shap_log_odds"]),
            "Direction": (
                "Increases risk"
                if float(r["shap_log_odds"]) > 0
                else "Reduces risk"
            ),
        }
        for r in reasons
    ]

      df_reasons = pd.DataFrame(rows)

    # Show the most influential features
      plot_df = (
        df_reasons.assign(
            Magnitude=df_reasons["Impact"].abs()
        )
        .nlargest(8, "Magnitude")
        .sort_values("Impact")
    )

    # Professional horizontal SHAP chart
      colors = [
        "#E05D5D" if value > 0 else "#20A37A"
        for value in plot_df["Impact"]
    ]

      fig = go.Figure()
  
      fig.add_trace(go.Bar(
        x=plot_df["Impact"],
        y=plot_df["Feature"],
        orientation="h",
        marker=dict(
            color=colors,
            line=dict(width=0)
        ),
        customdata=plot_df[
            ["Applicant value", "Direction"]
        ].values,
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Applicant value: %{customdata[0]}<br>"
            "Effect: %{customdata[1]}<br>"
            "SHAP impact: %{x:.4f}"
            "<extra></extra>"
        ),
    ))

      fig.add_vline(
        x=0,
        line_width=1,
        line_color="#888888",
        line_dash="solid"
    )

      fig.update_layout(
        title=dict(
            text="What drives the default prediction?",
            x=0.02,
            font=dict(size=18)
        ),
        xaxis_title="SHAP impact (log-odds)",
        yaxis_title="",
        template="plotly_white",
        height=max(350, len(plot_df) * 55),
        margin=dict(l=15, r=20, t=65, b=45),
        showlegend=False,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(
            family="Arial",
            size=12,
            color="#334155"
        ),
        xaxis=dict(
            zeroline=False,
            gridcolor="#E2E8F0"
        ),
        yaxis=dict(
            gridcolor="rgba(0,0,0,0)"
        ),
    )

      st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )

      st.markdown("#### Feature contribution details")

      display_df = df_reasons.copy()
      display_df["Impact"] = display_df["Impact"].map(
        lambda x: f"{x:+.4f}"
    )

      st.dataframe(
        display_df[
            ["Feature", "Applicant value", "Direction", "Impact"]
        ],
        hide_index=True,
        use_container_width=True
    )

      st.caption(
        "Positive SHAP values push the prediction towards default; "
        "negative values push it away from default. Values are in log-odds."
    )

    else:
      st.info("No feature explanations were returned for this prediction.")

    
    # ---- model facts, from the API
    st.divider()
    st.subheader("About this model")
    metrics = (info or {}).get("test_metrics")
    if metrics:
        m1, m2, m3 = st.columns(3)
        m1.metric("ROC-AUC (held-out test)", f"{metrics['roc_auc']:.3f}")
        m2.metric("PR-AUC (held-out test)", f"{metrics['pr_auc']:.3f}")
        m3.metric("Model version", result.get("model_version", "-"))
        st.caption(
            "Metrics come from rows the model never saw during training or tuning. "
            "Precision and recall depend on the review threshold, so they are not quoted as single numbers."
        )
    st.caption(f"Predicted probability of default: {prob:.4f}")