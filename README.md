# 📉 Customer Churn Prediction & Analysis

An end-to-end data science project that predicts which telecom customers are likely to churn, and turns that prediction into a usable business tool — an interactive dashboard and a REST API — so that retention teams can act on it in real time.

Built on the [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset (7,043 customers).

---

## ✨ What this project does

1. **Explores & cleans** raw customer data (demographics, subscribed services, billing info).
2. **Engineers features** that capture retention risk (e.g. number of add-on services, high-risk billing profile, average monthly spend).
3. **Trains and tunes** multiple ML models (Logistic Regression, Random Forest, Gradient Boosting), handles class imbalance with SMOTE, and selects the best one based on business priorities.
4. **Deploys** the final model as:
   - An interactive **Streamlit dashboard** for business users
   - A **Flask REST API** for system-to-system integration
5. **Monitors** live predictions for data/performance drift.

---

## 🏆 Final model performance

| Metric | Score |
|---|---|
| Model | Logistic Regression (tuned) |
| Accuracy | 74.1% |
| Precision | 50.8% |
| **Recall** | **79.7%** |
| F1 Score | 0.620 |
| ROC-AUC | 0.846 |

**Why Logistic Regression?** It achieves substantially higher recall than Gradient Boosting (79.7% vs 61.2%), meaning it catches far more true churners. For a retention use case, missing an at-risk customer is usually costlier than an unnecessary retention offer — so recall and F1 were prioritized over raw accuracy. It's also more interpretable for business stakeholders.

---

## 📁 Project structure

```
churn_project/
├── data/
│   ├── Telco-Customer-Churn.csv        # Raw dataset
│   ├── telco_churn_clean.csv           # Cleaned dataset
│   └── telco_churn_features.csv        # Dataset with engineered features
│
├── code/
│   ├── m1_eda_preprocessing.py         # Data exploration & cleaning
│   ├── m2_feature_engineering.py       # Statistical tests, feature selection (RFE), new features
│   └── m3_model_development.py         # Model training, tuning (GridSearchCV), SMOTE, evaluation
│
├── models/
│   ├── churn_model.joblib              # Trained model
│   ├── preprocessor.joblib             # Fitted preprocessing pipeline (scaling + one-hot encoding)
│   └── model_metadata.json             # Feature list & test metrics
│
├── dashboard/
│   └── dashboard.py                    # Streamlit app (business overview, single & batch prediction)
│
├── api/
│   ├── app.py                          # Flask REST API for scoring
│   ├── monitor.py                      # Drift / performance monitoring script
│   └── prediction_log.jsonl            # Log of live prediction requests
│
├── figures/                             # EDA & model evaluation plots (12 charts)
│
└── reports/
    ├── Final_Project_Report.docx
    ├── Final_Presentation.pptx
    ├── model_comparison_baseline.csv
    ├── model_comparison_final.csv
    ├── rfe_feature_ranking.csv
    └── statistical_tests.csv
```

---

## 🖥️ Dashboard

Run locally with:

```bash
streamlit run dashboard/dashboard.py
```

The dashboard has four pages:

| Page | What it's for |
|---|---|
| **Overview** | Key business metrics (customer count, historical churn rate, model recall/ROC-AUC) and churn-rate breakdowns by contract type and payment method |
| **Predict Single Customer** | Fill in one customer's details and get a real-time churn-risk score with a recommended action |
| **Batch Prediction** | Upload a CSV of customers and score them all at once; download the results with risk levels |
| **Model Performance** | Full metrics, model metadata, and the rationale behind the model choice |

> ⚠️ Before running, update `BASE_DIR` at the top of `dashboard/dashboard.py` to point to your local path to the `churn_project` folder.

---

## 🔌 API

Run locally with:

```bash
python api/app.py
```

The API serves on `http://localhost:5000` with these endpoints:

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Health check, returns active model name |
| `/model-info` | GET | Returns model metadata (features used, test metrics) |
| `/predict` | POST | Scores a single customer (JSON body), returns churn probability & prediction |

**Example request:**

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "No", "MultipleLines": "No",
    "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85
  }'
```

**Example response:**

```json
{
  "churn_prediction": "Yes",
  "churn_probability": 0.6423,
  "model": "LogisticRegression_tuned",
  "latency_ms": 12.4
}
```

Every request/response is logged to `api/prediction_log.jsonl` for monitoring.

> ⚠️ Before running, update `MODEL_DIR` and the log file path at the top of `api/app.py` to your local path.

---

## 📈 Monitoring

`api/monitor.py` reads `prediction_log.jsonl` and compares the live predicted churn rate against the training baseline to flag potential data or model drift. Intended to be run periodically (e.g. via a cron job).

---

## ⚙️ Setup

```bash
# Clone the repo
git clone <your-repo-url>
cd churn_project

# Create a virtual environment
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate

# Install dependencies
pip install pandas numpy scikit-learn imbalanced-learn joblib \
            matplotlib seaborn scipy flask streamlit plotly
```

Then run the pipeline in order if you want to retrain from scratch:

```bash
python code/m1_eda_preprocessing.py
python code/m2_feature_engineering.py
python code/m3_model_development.py
```

Or just use the pre-trained model in `models/` directly with the dashboard or API.

---

## 📊 Key insights from EDA

- Customers on **month-to-month contracts** churn at a far higher rate than those on one- or two-year contracts.
- Customers paying via **electronic check** churn more than those using automatic payment methods.
- **Tenure** is strongly related to churn — newer customers are much more likely to leave.
- Customers without add-on services (online security, tech support, etc.) show higher churn risk.

See `figures/` for the full set of charts and `reports/Final_Project_Report.docx` for the complete write-up.

---

## 🧰 Tech stack

- **Data processing:** pandas, numpy
- **Modeling:** scikit-learn, imbalanced-learn (SMOTE)
- **Visualization:** matplotlib, seaborn, plotly
- **Dashboard:** Streamlit
- **API:** Flask
- **Serialization:** joblib

---

## 📄 License

Add your preferred license here (e.g. MIT).
