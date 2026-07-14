"""
Milestone 4: Model Deployment
Flask REST API serving the Customer Churn Prediction model.

Run with:
    python app.py
Then POST customer JSON to http://localhost:5000/predict

Example request body (all fields required, matching training schema):
{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
  "tenure": 1, "PhoneService": "No", "MultipleLines": "No",
  "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
  "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85
}
"""
import json
import time
import logging
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify

logger = logging.getLogger("churn_api")
logger.setLevel(logging.INFO)
logger.propagate = False  # don't let werkzeug/root handlers write non-JSON lines into this file
_handler = logging.FileHandler("C:/Users/engis/Desktop/project/data/churn_project/api/prediction_log.jsonl")
_handler.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(_handler)

app = Flask(__name__)

MODEL_DIR = "C:/Users/engis/Desktop/project/data/churn_project/models"
preprocessor = joblib.load(f"{MODEL_DIR}/preprocessor.joblib")
model = joblib.load(f"{MODEL_DIR}/churn_model.joblib")
with open(f"{MODEL_DIR}/model_metadata.json") as f:
    METADATA = json.load(f)

REQUIRED_RAW_FIELDS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges",
]


def engineer_features(raw: dict) -> pd.DataFrame:
    """Apply the same feature engineering used during training to a single raw record."""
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


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": METADATA["model_name"]})


@app.route("/model-info", methods=["GET"])
def model_info():
    return jsonify(METADATA)


@app.route("/predict", methods=["POST"])
def predict():
    start = time.time()
    payload = request.get_json(force=True, silent=True)
    if payload is None:
        return jsonify({"error": "Invalid or missing JSON body"}), 400

    missing = [f for f in REQUIRED_RAW_FIELDS if f not in payload]
    if missing:
        return jsonify({"error": f"Missing required fields: {missing}"}), 400

    try:
        df_row = engineer_features(payload)
        # align column order/subset to what preprocessor expects
        expected_cols = METADATA["features_numeric"] + METADATA["features_categorical"]
        df_row = df_row[expected_cols]
        X_proc = preprocessor.transform(df_row)
        proba = float(model.predict_proba(X_proc)[0, 1])
        pred = int(proba >= 0.5)
    except Exception as e:
        logger.info(json.dumps({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "error": str(e),
            "payload": payload,
        }))
        return jsonify({"error": f"Prediction failed: {e}"}), 500

    latency_ms = round((time.time() - start) * 1000, 2)
    result = {
        "churn_prediction": "Yes" if pred == 1 else "No",
        "churn_probability": round(proba, 4),
        "model": METADATA["model_name"],
        "latency_ms": latency_ms,
    }

    # Monitoring log: every prediction request is logged for drift analysis
    logger.info(json.dumps({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "input": payload,
        "output": result,
    }))

    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
