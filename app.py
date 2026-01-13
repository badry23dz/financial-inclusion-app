import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Financial Inclusion Predictor", page_icon="🏦")

st.title("🏦 Financial Inclusion Predictor")
st.write("Predict whether an individual is likely to have a bank account.")

@st.cache_resource
def load_artifacts():
    model = joblib.load("artifacts/model.joblib")
    features = joblib.load("artifacts/features.joblib")
    return model, features

model, feature_cols = load_artifacts()

st.subheader("Enter individual information")

with st.form("prediction_form"):
    user_input = {}

    for col in feature_cols:
        user_input[col] = st.text_input(col, "")

    submitted = st.form_submit_button("Predict")

if submitted:
    X_new = pd.DataFrame([user_input], columns=feature_cols)

    # Try converting numeric values
    for c in X_new.columns:
        X_new[c] = pd.to_numeric(X_new[c], errors="ignore")

    proba = model.predict_proba(X_new)[0][1]
    prediction = int(proba >= 0.5)

    st.markdown("---")
    st.write(f"**Probability of having a bank account:** {proba:.3f}")

    if prediction == 1:
        st.success("✅ Likely HAS a bank account")
    else:
        st.warning("❌ Likely does NOT have a bank account")

