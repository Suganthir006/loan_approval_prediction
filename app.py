"""
Loan Approval Prediction - Streamlit User Interface
Clean form-style layout using the exact columns from loan_data_new.csv
"""

import streamlit as st
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="💰",
    layout="centered",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_PATH = BASE_DIR / "models" / "loan_approval_artifacts.pkl"


@st.cache_resource
def load_artifacts():
    """Load model + encoders. Path is relative to this file (works on Render)."""
    if not ARTIFACTS_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {ARTIFACTS_PATH}. "
            "Ensure models/loan_approval_artifacts.pkl is committed to the repo."
        )
    return joblib.load(ARTIFACTS_PATH)


def preprocess_input(data: dict, artifacts: dict) -> pd.DataFrame:
    cat_cols = artifacts["cat_cols"]
    num_cols = artifacts["num_cols"]
    encoders = artifacts["encoders"]
    feature_names = artifacts["feature_names"]

    row = {}
    for col in cat_cols:
        le = encoders[col]
        val = str(data[col])
        row[col] = le.transform([val])[0] if val in le.classes_ else 0

    for col in num_cols:
        row[col] = float(data[col])

    return pd.DataFrame([row])[feature_names]


def main():
    # ── Custom CSS for form-style look ───────────────────────
    st.markdown("""
    <style>
        .main-title {
            text-align: center;
            font-size: 2rem;
            font-weight: 700;
            color: #1a1a2e;
            margin-bottom: 0.2rem;
        }
        .sub-title {
            text-align: center;
            color: #666;
            margin-bottom: 1.5rem;
        }
        div[data-testid="stForm"] {
            background: #f8f9fa;
            padding: 1.5rem 2rem;
            border-radius: 12px;
            border: 1px solid #e0e0e0;
        }
        .stButton > button {
            width: 100%;
            background-color: #0d6efd;
            color: white;
            font-weight: 600;
            font-size: 1.1rem;
            padding: 0.6rem;
            border-radius: 8px;
        }
        .result-box {
            text-align: center;
            padding: 1.2rem;
            border-radius: 10px;
            font-size: 1.4rem;
            font-weight: 700;
            margin-top: 1rem;
        }
        .approved { background: #d4edda; color: #155724; border: 2px solid #28a745; }
        .rejected { background: #f8d7da; color: #721c24; border: 2px solid #dc3545; }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<p class="main-title">💰 Loan Approval Prediction</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Enter applicant details and click PREDICT</p>', unsafe_allow_html=True)

    # Load model
    try:
        artifacts = load_artifacts()
        model = artifacts["model"]
        metrics = artifacts.get("metrics", {})
    except Exception as e:
        st.error(f"Model not found. Please run training first.\n{e}")
        st.stop()

    # ── Form ─────────────────────────────────────────────────
    with st.form("loan_form"):
        st.markdown("#### Applicant Information")

        # Row 1
        c1, c2 = st.columns(2)
        with c1:
            gender = st.selectbox("Gender", ["male", "female"], index=0)
        with c2:
            education = st.selectbox(
                "Education",
                ["High School", "Associate", "Bachelor", "Master", "Doctorate"],
                index=2,
            )

        # Row 2
        c3, c4 = st.columns(2)
        with c3:
            home_ownership = st.selectbox(
                "Home Ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"], index=0
            )
        with c4:
            loan_intent = st.selectbox(
                "Loan Intent",
                ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"],
                index=0,
            )

        # Row 3
        c5, c6 = st.columns(2)
        with c5:
            previous_loan = st.selectbox("Previous Loan Default?", ["No", "Yes"], index=0)
        with c6:
            age = st.number_input("Age", min_value=18, max_value=100, value=30, step=1)

        # Row 4 – Income & Experience
        c7, c8 = st.columns(2)
        with c7:
            person_income = st.number_input(
                "Person Annual Income ($)", min_value=0, max_value=10_000_000, value=50000, step=1000
            )
        with c8:
            employee_experience = st.number_input(
                "Employee Experience (years)", min_value=0, max_value=50, value=5, step=1
            )

        # Row 5 – Loan details
        c9, c10 = st.columns(2)
        with c9:
            loan_amount = st.number_input(
                "Loan Amount ($)", min_value=500, max_value=100_000, value=10000, step=500
            )
        with c10:
            loan_interest_rate = st.number_input(
                "Loan Interest Rate (%)", min_value=5.0, max_value=25.0, value=11.0, step=0.1
            )

        # Row 6 – Credit metrics
        c11, c12 = st.columns(2)
        with c11:
            loan_percentage = st.number_input(
                "Loan Percentage of Income", min_value=0.0, max_value=1.0, value=0.20, step=0.01, format="%.2f"
            )
        with c12:
            credit_history = st.number_input(
                "Credit History (years)", min_value=0, max_value=30, value=5, step=1
            )

        # Row 7
        credit_score = st.number_input(
            "Credit Score", min_value=300, max_value=850, value=650, step=1
        )

        st.markdown("")  # spacer
        submitted = st.form_submit_button("PREDICT")

    # ── Prediction ───────────────────────────────────────────
    if submitted:
        input_data = {
            "Gender": gender,
            "Education": education,
            "Home_Ownership": home_ownership,
            "Loan_Intent": loan_intent,
            "Previous_Loan": previous_loan,
            "Age": age,
            "Person_Income": person_income,
            "Employee_Experience": employee_experience,
            "Loan_Amount": loan_amount,
            "Loan_interest_Rate": loan_interest_rate,
            "Loan_percentage": loan_percentage,
            "Credit_History": credit_history,
            "Credit_Score": credit_score,
        }

        try:
            X = preprocess_input(input_data, artifacts)
            proba = model.predict_proba(X)[0]
            pred = int(model.predict(X)[0])
            confidence = float(proba[pred])

            st.markdown("---")
            if pred == 1:
                st.markdown(
                    f'<div class="result-box approved">✅ LOAN APPROVED<br>'
                    f'<span style="font-size:1rem;font-weight:500">Confidence: {confidence:.1%}</span></div>',
                    unsafe_allow_html=True,
                )
                st.balloons()
            else:
                st.markdown(
                    f'<div class="result-box rejected">❌ LOAN REJECTED<br>'
                    f'<span style="font-size:1rem;font-weight:500">Confidence: {confidence:.1%}</span></div>',
                    unsafe_allow_html=True,
                )

            # Probability bars
            st.markdown("##### Probability Breakdown")
            pcol1, pcol2 = st.columns(2)
            pcol1.metric("Rejected (0)", f"{proba[0]:.1%}")
            pcol2.metric("Approved (1)", f"{proba[1]:.1%}")
            st.progress(float(proba[1]), text=f"Approval Probability: {proba[1]:.1%}")

        except Exception as e:
            st.error(f"Prediction error: {e}")

    # ── Footer metrics ───────────────────────────────────────
    st.markdown("---")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{metrics.get('Accuracy', 0):.1%}")
    m2.metric("F1-Score", f"{metrics.get('F1-Score', 0):.1%}")
    m3.metric("ROC-AUC", f"{metrics.get('ROC-AUC', 0):.1%}")
    m4.metric("Model", "XGBoost")
    st.caption("Model trained on 45,000 loan applications · For demonstration purposes only")


if __name__ == "__main__":
    main()
