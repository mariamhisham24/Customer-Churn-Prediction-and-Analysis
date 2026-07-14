"""
Milestone 4: Interactive Dashboard
Customer Churn Prediction and Analysis

Run with:
    streamlit run dashboard.py

Provides:
  - Single-customer prediction form (real-time scoring)
  - Batch prediction via CSV upload
  - Model performance & business insights overview
"""
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------
# CONFIG — adjust BASE_DIR if your folder layout differs
# ---------------------------------------------------------------
BASE_DIR = "C:/Users/engis/Desktop/project/data/churn_project"
MODEL_DIR = f"{BASE_DIR}/models"
DATA_PATH = f"{BASE_DIR}/data/telco_churn_features.csv"

st.set_page_config(page_title="Customer Churn Dashboard", page_icon="📉", layout="wide")


@st.cache_resource
def load_model():
    preprocessor = joblib.load(f"{MODEL_DIR}/preprocessor.joblib")
    model = joblib.load(f"{MODEL_DIR}/churn_model.joblib")
    with open(f"{MODEL_DIR}/model_metadata.json") as f:
        metadata = json.load(f)
    return preprocessor, model, metadata


@st.cache_data
def load_reference_data():
    return pd.read_csv(DATA_PATH)


preprocessor, model, METADATA = load_model()
ref_df = load_reference_data()
EXPECTED_COLS = METADATA["features_numeric"] + METADATA["features_categorical"]


def engineer_features(raw: dict) -> pd.DataFrame:
    """Same feature engineering used in training / the API, applied to one record."""
    row = dict(raw)
    addon_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                  "TechSupport", "StreamingTV", "StreamingMovies"]
    row["num_addon_services"] = sum(1 for c in addon_cols if row.get(c) == "Yes")
    tenure = row["tenure"] if row["tenure"] else 1
    row["avg_monthly_spend"] = row["TotalCharges"] / (tenure if tenure else 1)
    row["has_streaming"] = int(row.get("StreamingTV") == "Yes" or row.get("StreamingMovies") == "Yes")
    row["has_security_bundle"] = int(row.get("OnlineSecurity") == "Yes" and row.get("TechSupport") == "Yes")
    row["has_multiple_services"] = int(row.get("PhoneService") == "Yes" and row.get("InternetService") != "No")
    row["log_total_charges"] = np.log1p(row["TotalCharges"])
    row["high_risk_profile"] = int(row.get("Contract") == "Month-to-month" and
                                     row.get("PaymentMethod") == "Electronic check")
    t = row["tenure"]
    if t <= 12:
        row["tenure_group"] = "0-1yr"
    elif t <= 24:
        row["tenure_group"] = "1-2yr"
    elif t <= 48:
        row["tenure_group"] = "2-4yr"
    else:
        row["tenure_group"] = "4-6yr"
    return pd.DataFrame([row])


def predict_one(raw: dict):
    df_row = engineer_features(raw)[EXPECTED_COLS]
    X_proc = preprocessor.transform(df_row)
    proba = float(model.predict_proba(X_proc)[0, 1])
    return proba


def risk_bucket(p):
    if p >= 0.6:
        return "High Risk", "#E8830A"
    elif p >= 0.3:
        return "Medium Risk", "#E8B02A"
    return "Low Risk", "#1C7293"


# ---------------------------------------------------------------
# SIDEBAR NAV
# ---------------------------------------------------------------
st.sidebar.title("📉 Churn Dashboard")
page = st.sidebar.radio("Go to", ["Overview", "Predict Single Customer", "Batch Prediction", "Model Performance"])
st.sidebar.markdown("---")
st.sidebar.caption(f"Active model: **{METADATA['model_name']}**")
st.sidebar.caption(f"Test F1: {METADATA['test_metrics']['f1']}  |  ROC-AUC: {METADATA['test_metrics']['roc_auc']}")

# ---------------------------------------------------------------
# PAGE: OVERVIEW
# ---------------------------------------------------------------
if page == "Overview":
    st.title("Customer Churn — Business Overview")
    churn_rate = (ref_df["Churn"] == "Yes").mean()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(ref_df):,}")
    c2.metric("Historical Churn Rate", f"{churn_rate:.1%}")
    c3.metric("Model Recall", f"{METADATA['test_metrics']['recall']:.1%}")
    c4.metric("Model ROC-AUC", f"{METADATA['test_metrics']['roc_auc']:.3f}")

    st.markdown("### Churn Rate by Key Drivers")
    col1, col2 = st.columns(2)
    with col1:
        rate = ref_df.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean()).reset_index()
        rate.columns = ["Contract", "Churn Rate"]
        fig = px.bar(rate, x="Contract", y="Churn Rate", color="Churn Rate",
                     color_continuous_scale=["#1C7293", "#E8830A"], title="Churn Rate by Contract Type")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        rate = ref_df.groupby("PaymentMethod")["Churn"].apply(lambda s: (s == "Yes").mean()).reset_index()
        rate.columns = ["PaymentMethod", "Churn Rate"]
        fig = px.bar(rate, x="PaymentMethod", y="Churn Rate", color="Churn Rate",
                     color_continuous_scale=["#1C7293", "#E8830A"], title="Churn Rate by Payment Method")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Tenure vs. Monthly Charges")
    fig = px.scatter(ref_df.sample(min(2000, len(ref_df)), random_state=1),
                      x="tenure", y="MonthlyCharges", color="Churn",
                      color_discrete_map={"Yes": "#E8830A", "No": "#1C7293"}, opacity=0.5)
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------
# PAGE: SINGLE PREDICTION
# ---------------------------------------------------------------
elif page == "Predict Single Customer":
    st.title("Predict Churn Risk — Single Customer")
    st.caption("Fill in the customer's details to get a real-time churn risk score.")

    with st.form("predict_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Has Partner", ["Yes", "No"])
            dependents = st.selectbox("Has Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No"])
        with col2:
            internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online Security", ["Yes", "No"])
            online_backup = st.selectbox("Online Backup", ["Yes", "No"])
            device_protection = st.selectbox("Device Protection", ["Yes", "No"])
            tech_support = st.selectbox("Tech Support", ["Yes", "No"])
            streaming_tv = st.selectbox("Streaming TV", ["Yes", "No"])
            streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No"])
        with col3:
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
            monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0)
            total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, float(70.0 * tenure))

        submitted = st.form_submit_button("Predict Churn Risk", type="primary")

    if submitted:
        raw = {
            "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
            "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple_lines,
            "InternetService": internet, "OnlineSecurity": online_security, "OnlineBackup": online_backup,
            "DeviceProtection": device_protection, "TechSupport": tech_support,
            "StreamingTV": streaming_tv, "StreamingMovies": streaming_movies,
            "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges, "TotalCharges": total_charges,
        }
        proba = predict_one(raw)
        bucket, color = risk_bucket(proba)

        st.markdown("---")
        c1, c2 = st.columns([1, 2])
        with c1:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=proba * 100,
                number={"suffix": "%"},
                gauge={"axis": {"range": [0, 100]},
                       "bar": {"color": color},
                       "steps": [{"range": [0, 30], "color": "#E8F1F5"},
                                 {"range": [30, 60], "color": "#F4E4CC"},
                                 {"range": [60, 100], "color": "#F7D9C4"}]},
                title={"text": "Churn Probability"},
            ))
            fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.markdown(f"### Risk Level: **:orange[{bucket}]**" if bucket == "High Risk" else f"### Risk Level: **{bucket}**")
            st.write(f"Predicted churn probability: **{proba:.1%}**")
            if bucket == "High Risk":
                st.warning("Recommended action: prioritize retention outreach — consider a contract upgrade "
                           "incentive or switching this customer off electronic check billing.")
            elif bucket == "Medium Risk":
                st.info("Recommended action: monitor and consider a light-touch retention nudge (loyalty offer, check-in).")
            else:
                st.success("Recommended action: no intervention needed — this customer shows a healthy retention profile.")

# ---------------------------------------------------------------
# PAGE: BATCH PREDICTION
# ---------------------------------------------------------------
elif page == "Batch Prediction":
    st.title("Batch Prediction")
    st.caption("Upload a CSV with the same raw columns as the training data to score many customers at once.")
    st.code(", ".join([
        "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService", "MultipleLines",
        "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
        "MonthlyCharges", "TotalCharges",
    ]), language="text")

    uploaded = st.file_uploader("Upload customer CSV", type="csv")
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        try:
            results = []
            for _, row in batch_df.iterrows():
                proba = predict_one(row.to_dict())
                results.append(proba)
            batch_df["churn_probability"] = results
            batch_df["risk_level"] = batch_df["churn_probability"].apply(lambda p: risk_bucket(p)[0])
            batch_df = batch_df.sort_values("churn_probability", ascending=False)

            st.success(f"Scored {len(batch_df)} customers.")
            c1, c2, c3 = st.columns(3)
            c1.metric("High Risk", int((batch_df["risk_level"] == "High Risk").sum()))
            c2.metric("Medium Risk", int((batch_df["risk_level"] == "Medium Risk").sum()))
            c3.metric("Low Risk", int((batch_df["risk_level"] == "Low Risk").sum()))

            st.dataframe(batch_df, use_container_width=True, height=400)
            csv_out = batch_df.to_csv(index=False).encode("utf-8")
            st.download_button("Download scored results (CSV)", csv_out, "scored_customers.csv", "text/csv")
        except Exception as e:
            st.error(f"Could not score file — check that all required columns are present. Error: {e}")

# ---------------------------------------------------------------
# PAGE: MODEL PERFORMANCE
# ---------------------------------------------------------------
elif page == "Model Performance":
    st.title("Model Performance")
    m = METADATA["test_metrics"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{m['accuracy']:.1%}")
    c2.metric("Precision", f"{m['precision']:.1%}")
    c3.metric("Recall", f"{m['recall']:.1%}")
    c4.metric("F1 Score", f"{m['f1']:.3f}")
    c5.metric("ROC-AUC", f"{m['roc_auc']:.3f}")

    st.markdown("### Model Details")
    st.json(METADATA)

    st.markdown("### Why Logistic Regression was selected")
    st.write(
        "Logistic Regression achieved substantially higher recall (79.7%) than Gradient Boosting (61.2%), "
        "meaning it catches far more true churners. For a retention use case, missing an at-risk customer "
        "is typically costlier than a slightly unnecessary retention offer, so recall and F1 were prioritized "
        "over raw accuracy. It's also more interpretable for business stakeholders."
    )
