"""
Milestone 4: Model Monitoring
Analyzes the prediction log to track model performance and detect drift.

Run periodically (e.g., via cron) against api/prediction_log.jsonl.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

LOG_PATH = Path("C:/Users/engis/Desktop/project/data/churn_project/api/prediction_log.jsonl")
TRAIN_REF_PATH = Path("C:/Users/engis/Desktop/project/data/churn_project/data/telco_churn_features.csv")

# Alert thresholds (tune to business risk tolerance)
CHURN_RATE_DRIFT_THRESHOLD = 0.10   # absolute change in predicted churn rate vs training baseline
MEAN_PROBA_DRIFT_THRESHOLD = 0.10
MIN_REQUESTS_FOR_CHECK = 20


def load_predictions():
    if not LOG_PATH.exists():
        return pd.DataFrame()
    records = []
    with open(LOG_PATH) as f:
        for line in f:
            line = line.strip()
            if not line or "error" in json.loads(line):
                continue
            records.append(json.loads(line))
    if not records:
        return pd.DataFrame()
    df = pd.json_normalize(records)
    return df


def get_baseline_churn_rate():
    ref = pd.read_csv(TRAIN_REF_PATH)
    return (ref["Churn"] == "Yes").mean()


def run_monitoring_check():
    preds = load_predictions()
    baseline_rate = get_baseline_churn_rate()

    print(f"Training baseline churn rate: {baseline_rate:.4f}")

    if preds.empty or len(preds) < MIN_REQUESTS_FOR_CHECK:
        print(f"Only {len(preds)} logged predictions (< {MIN_REQUESTS_FOR_CHECK}); "
              f"not enough volume yet for a reliable drift check.")
        return

    live_churn_rate = (preds["output.churn_prediction"] == "Yes").mean()
    mean_proba = preds["output.churn_probability"].mean()
    mean_latency = preds["output.latency_ms"].mean()

    print(f"Live predicted churn rate ({len(preds)} requests): {live_churn_rate:.4f}")
    print(f"Mean churn probability: {mean_proba:.4f}")
    print(f"Mean latency: {mean_latency:.2f} ms")

    rate_drift = abs(live_churn_rate - baseline_rate)
    alerts = []
    if rate_drift > CHURN_RATE_DRIFT_THRESHOLD:
        alerts.append(
            f"ALERT: Predicted churn rate drifted by {rate_drift:.3f} "
            f"(live={live_churn_rate:.3f} vs baseline={baseline_rate:.3f}). "
            f"Possible data drift or population shift -> consider retraining."
        )
    if mean_latency > 500:
        alerts.append(f"ALERT: Mean inference latency ({mean_latency:.1f} ms) exceeds 500ms SLA.")

    if alerts:
        print("\n".join(alerts))
    else:
        print("No drift or performance alerts triggered.")

    return {
        "n_requests": len(preds),
        "baseline_churn_rate": baseline_rate,
        "live_churn_rate": live_churn_rate,
        "mean_probability": mean_proba,
        "mean_latency_ms": mean_latency,
        "alerts": alerts,
    }


if __name__ == "__main__":
    run_monitoring_check()
