"""
Milestone 2: Advanced Data Analysis, Visualization & Feature Engineering
Customer Churn Prediction and Analysis
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

sns.set_style("whitegrid")
FIG_DIR = "C:/Users/engis/Desktop/project/data/churn_project/figures"

df = pd.read_csv("C:/Users/engis/Desktop/project/data/churn_project/data/telco_churn_clean.csv")
df["Churn_bin"] = (df["Churn"] == "Yes").astype(int)

# ---------------------------------------------------------------
# 1. STATISTICAL TESTS
# ---------------------------------------------------------------
results = []

# t-tests for numeric features (churned vs not churned)
for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
    grp_yes = df.loc[df["Churn"] == "Yes", col]
    grp_no = df.loc[df["Churn"] == "No", col]
    t_stat, p_val = stats.ttest_ind(grp_yes, grp_no, equal_var=False)
    results.append(["t-test", col, round(t_stat, 3), round(p_val, 6)])

# Chi-squared tests for categorical features
cat_cols = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
            "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
            "Contract", "PaperlessBilling", "PaymentMethod"]
for col in cat_cols:
    ct = pd.crosstab(df[col], df["Churn"])
    chi2, p_val, dof, _ = stats.chi2_contingency(ct)
    results.append(["chi-squared", col, round(chi2, 3), round(p_val, 6)])

stats_df = pd.DataFrame(results, columns=["test", "feature", "statistic", "p_value"])
stats_df = stats_df.sort_values("p_value")
stats_df.to_csv("C:/Users/engis/Desktop/project/data/churn_project/reports/statistical_tests.csv", index=False)
print("Top significant features (p < 0.05):")
print(stats_df[stats_df["p_value"] < 0.05].to_string(index=False))

# ---------------------------------------------------------------
# 2. FEATURE ENGINEERING
# ---------------------------------------------------------------
fe = df.copy()

# Tenure buckets (customer lifecycle stage)
fe["tenure_group"] = pd.cut(
    fe["tenure"], bins=[-1, 12, 24, 48, 72],
    labels=["0-1yr", "1-2yr", "2-4yr", "4-6yr"]
)

# Count of subscribed add-on services (engagement indicator)
addon_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
              "TechSupport", "StreamingTV", "StreamingMovies"]
fe["num_addon_services"] = (fe[addon_cols] == "Yes").sum(axis=1)

# Average monthly spend so far (proxy for value/engagement, avoids div by 0)
fe["avg_monthly_spend"] = fe["TotalCharges"] / fe["tenure"].replace(0, 1)

# Has any streaming service
fe["has_streaming"] = ((fe["StreamingTV"] == "Yes") | (fe["StreamingMovies"] == "Yes")).astype(int)

# Has internet-based security bundle
fe["has_security_bundle"] = ((fe["OnlineSecurity"] == "Yes") & (fe["TechSupport"] == "Yes")).astype(int)

# Multiple services flag (phone + internet)
fe["has_multiple_services"] = ((fe["PhoneService"] == "Yes") & (fe["InternetService"] != "No")).astype(int)

# Log-transform skewed TotalCharges
fe["log_total_charges"] = np.log1p(fe["TotalCharges"])

# Contract risk score: month-to-month + paperless + electronic check = high churn risk profile (from EDA)
fe["high_risk_profile"] = (
    (fe["Contract"] == "Month-to-month") &
    (fe["PaymentMethod"] == "Electronic check")
).astype(int)

print("\nNew engineered features added:",
      ["tenure_group", "num_addon_services", "avg_monthly_spend", "has_streaming",
       "has_security_bundle", "has_multiple_services", "log_total_charges", "high_risk_profile"])

# ---------------------------------------------------------------
# 3. RECURSIVE FEATURE ELIMINATION (RFE) - relevance check
# ---------------------------------------------------------------
rfe_df = fe.copy()
label_encoders = {}
for col in rfe_df.select_dtypes(include="object").columns:
    if col in ("customerID", "Churn"):
        continue
    le = LabelEncoder()
    rfe_df[col] = le.fit_transform(rfe_df[col].astype(str))
    label_encoders[col] = le
rfe_df["tenure_group"] = rfe_df["tenure_group"].astype(str)
le_tg = LabelEncoder()
rfe_df["tenure_group"] = le_tg.fit_transform(rfe_df["tenure_group"])

feature_cols = [c for c in rfe_df.columns if c not in ("customerID", "Churn", "Churn_bin")]
X_rfe = rfe_df[feature_cols].fillna(0)
y_rfe = rfe_df["Churn_bin"]

rfe_model = LogisticRegression(max_iter=2000)
rfe = RFE(rfe_model, n_features_to_select=12)
rfe.fit(X_rfe, y_rfe)
ranked = pd.DataFrame({"feature": feature_cols, "selected": rfe.support_, "rank": rfe.ranking_})
ranked = ranked.sort_values("rank")
ranked.to_csv("C:/Users/engis/Desktop/project/data/churn_project/reports/rfe_feature_ranking.csv", index=False)
print("\nTop RFE-selected features:")
print(ranked[ranked["selected"]].to_string(index=False))

# ---------------------------------------------------------------
# 4. ADVANCED VISUALIZATIONS
# ---------------------------------------------------------------
# Segmentation: churned vs non-churned by tenure group & contract
fig, ax = plt.subplots(figsize=(8, 5))
seg = fe.groupby(["tenure_group", "Contract"])["Churn_bin"].mean().unstack()
seg.plot(kind="bar", ax=ax)
ax.set_title("Churn Rate by Tenure Group & Contract Type")
ax.set_ylabel("Churn Rate")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/06_churn_by_tenure_contract.png"); plt.close()

# Add-on services vs churn
fig, ax = plt.subplots(figsize=(6, 5))
sns.barplot(data=fe, x="num_addon_services", y="Churn_bin", ax=ax, color="#2c7fb8")
ax.set_title("Churn Rate vs Number of Add-on Services")
ax.set_ylabel("Churn Rate")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/07_churn_by_addons.png"); plt.close()

# High risk profile visualization
fig, ax = plt.subplots(figsize=(5, 5))
sns.barplot(data=fe, x="high_risk_profile", y="Churn_bin", ax=ax, color="#e34a33")
ax.set_xticklabels(["Other", "Month-to-month +\nElectronic Check"])
ax.set_title("Churn Rate: High-Risk Profile vs Rest")
ax.set_ylabel("Churn Rate")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/08_high_risk_profile.png"); plt.close()

# Feature importance-ish: RFE ranking chart
fig, ax = plt.subplots(figsize=(7, 6))
top_ranked = ranked.head(12).sort_values("rank", ascending=False)
ax.barh(top_ranked["feature"], 1 / top_ranked["rank"], color="#2c7fb8")
ax.set_title("Top Features by RFE Rank (inverse rank shown)")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/09_rfe_top_features.png"); plt.close()

print("\nSaved 4 advanced EDA figures.")

# ---------------------------------------------------------------
# 5. SAVE FEATURE-ENGINEERED DATASET
# ---------------------------------------------------------------
fe_path = "C:/Users/engis/Desktop/project/data/churn_project/data/telco_churn_features.csv"
fe.to_csv(fe_path, index=False)
print("\nFeature-engineered dataset saved to", fe_path)
print("Final shape:", fe.shape)
