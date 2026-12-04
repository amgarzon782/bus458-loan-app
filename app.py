Python
import streamlit as st
import pandas as pd
import pickle

with open('my_model.pkl', 'rb') as f:
    model = pickle.load(f)

st.set_page_config(page_title="Loan Approval & Lender Routing Predictor", layout="centered")
st.title("Loan Approval & Optimal Lender Predictor")
st.write("Enter applicant details below to predict loan approval likelihood and identify the highest-payout lending partner.")

col1, col2 = st.columns(2)

with col1:
    fico_score = st.number_input("FICO Score", min_value=300, max_value=850, value=660)
    monthly_income = st.number_input("Monthly Gross Income ($)", min_value=0.0, value=5500.0, step=100.0)
    requested_amount = st.number_input("Requested Loan Amount ($)", min_value=1000.0, value=35000.0, step=1000.0)
    housing_payment = st.number_input("Monthly Housing Payment ($)", min_value=0, value=1400, step=50)

with col2:
    reason = st.selectbox("Loan Reason", [
        'credit_card_refinancing', 'debt_conslidation', 'home_improvement',
        'major_purchase', 'cover_an_unexpected_cost', 'other'
    ])
    emp_status = st.selectbox("Employment Status", ['full_time', 'part_time', 'unemployed'])
    emp_sector = st.selectbox("Employment Sector", [
        'information_technology', 'health_care', 'financials', 'real_estate',
        'consumer_staples', 'industrials', 'communication_services',
        'materials', 'energy', 'utilities', 'consumer_discretionary', 'Unknown'
    ])
    bankrupt = st.selectbox("Ever Bankrupt or Foreclosed?", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")

lender_choice = st.selectbox("Selected Lender (for single-lender prediction)", ['A', 'B', 'C'])

def build_input_row(selected_lender):
    raw = pd.DataFrame([{
        'Reason': reason,
        'Requested_Loan_Amount': requested_amount,
        'FICO_score': fico_score,
        'Employment_Status': emp_status,
        'Employment_Sector': emp_sector,
        'Monthly_Gross_Income': monthly_income,
        'Monthly_Housing_Payment': housing_payment,
        'Ever_Bankrupt_or_Foreclose': bankrupt,
        'Lender': selected_lender
    }])
    encoded = pd.get_dummies(raw)
    expected_cols = model.feature_names_in_
    encoded = encoded.reindex(columns=expected_cols, fill_value=0)
    return encoded

if st.button("Predict Approval & Recommend Lender"):
    X_input = build_input_row(lender_choice)
    pred = model.predict(X_input)[0]
    prob = model.predict_proba(X_input)[0][1]

    st.subheader(f"Prediction for Lender {lender_choice}")
    if pred == 1:
        st.success(f"**Approved** (Model Score / Probability: {prob:.2%})")
    else:
        st.error(f"**Denied** (Model Score / Probability: {prob:.2%})")

    payouts = {'A': 250, 'B': 350, 'C': 150}
    comparison = []
    for lndr, bounty in payouts.items():
        p = model.predict_proba(build_input_row(lndr))[0][1]
        comparison.append({
            'Lender': lndr,
            'Bounty ($)': bounty,
            'Approval Score': f"{p:.2%}",
            'Expected Value ($)': round(p * bounty, 2)
        })
    comp_df = pd.DataFrame(comparison).sort_values('Expected Value ($)', ascending=False)
    best_lender = comp_df.iloc[0]['Lender']

    st.subheader("Optimal Lender Routing Comparison")
    st.info(f"**Recommended Lender:** **Lender {best_lender}** (Highest Expected Payout: **${comp_df.iloc[0]['Expected Value ($)']:.2f}**)")
    st.table(comp_df)
