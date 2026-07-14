"""
Milestone 1: Data Collection, Exploration & Preprocessing
Customer Churn Prediction and Analysis
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

DATA_PATH = "C:/Users/engis/Desktop/project/data/churn_project/data/Telco-Customer-Churn.csv"
FIG_DIR = "C:/Users/engis/Desktop/project/data/churn_project/figures"

# ---------------------------------------------------------------
# 1. DATA COLLECTION
# ---------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
print(df.dtypes)

# ---------------------------------------------------------------
# 2. DATA EXPLORATION
# ---------------------------------------------------------------
# TotalCharges is read as object due to blank strings for new customers (tenure=0)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

missing = df.isnull().sum()
missing = missing[missing > 0]
print("\nMissing values:\n", missing)

dupes = df.duplicated(subset=["customerID"]).sum()
print("\nDuplicate customerIDs:", dupes)

print("\nChurn distribution:\n", df["Churn"].value_counts(normalize=True))

# ---------------------------------------------------------------
# 3. PREPROCESSING
# ---------------------------------------------------------------
# Rows with missing TotalCharges all have tenure == 0 (brand-new customers) -> impute as 0
assert (df.loc[df["TotalCharges"].isnull(), "tenure"] == 0).all()
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Standardize "No internet service" / "No phone service" -> "No" (redundant category)
service_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies"]
for c in service_cols:
    df[c] = df[c].replace({"No internet service": "No"})
df["MultipleLines"] = df["MultipleLines"].replace({"No phone service": "No"})

# Outlier check on numeric columns
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
print("\nNumeric summary:\n", df[num_cols].describe())

# ---------------------------------------------------------------
# 4. EDA VISUALIZATIONS
# ---------------------------------------------------------------
# Churn balance
fig, ax = plt.subplots(figsize=(5, 4))
df["Churn"].value_counts().plot(kind="bar", color=["#2c7fb8", "#e34a33"], ax=ax)
ax.set_title("Churn Class Distribution")
ax.set_xlabel("Churn"); ax.set_ylabel("Count")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/01_churn_distribution.png"); plt.close()

# Numeric histograms
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col in zip(axes, num_cols):
    sns.histplot(data=df, x=col, hue="Churn", kde=True, ax=ax, element="step", stat="density")
    ax.set_title(f"{col} by Churn")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/02_numeric_histograms.png"); plt.close()

# Correlation heatmap (numeric + encoded churn)
tmp = df.copy()
tmp["Churn_bin"] = (tmp["Churn"] == "Yes").astype(int)
corr = tmp[num_cols + ["SeniorCitizen", "Churn_bin"]].corr()
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
ax.set_title("Correlation Heatmap (numeric features)")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/03_correlation_heatmap.png"); plt.close()

# Categorical churn rate bar charts
cat_cols_of_interest = ["Contract", "InternetService", "PaymentMethod", "TechSupport"]
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, col in zip(axes.ravel(), cat_cols_of_interest):
    rate = df.groupby(col)["Churn"].apply(lambda s: (s == "Yes").mean()).sort_values(ascending=False)
    rate.plot(kind="bar", ax=ax, color="#e34a33")
    ax.set_title(f"Churn Rate by {col}")
    ax.set_ylabel("Churn Rate")
    ax.tick_params(axis="x", rotation=30)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/04_churn_rate_by_category.png"); plt.close()

# Pairplot-style: tenure vs monthly charges colored by churn
fig, ax = plt.subplots(figsize=(6, 5))
sns.scatterplot(data=df, x="tenure", y="MonthlyCharges", hue="Churn", alpha=0.5, ax=ax)
ax.set_title("Tenure vs Monthly Charges by Churn")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/05_tenure_vs_charges.png"); plt.close()

print("\nSaved 5 EDA figures to", FIG_DIR)

# ---------------------------------------------------------------
# 5. SAVE CLEANED DATASET
# ---------------------------------------------------------------
clean_path = "C:/Users/engis/Desktop/project/data/churn_project/data/telco_churn_clean.csv"
df.to_csv(clean_path, index=False)
print("\nCleaned dataset saved to", clean_path)
print("Final shape:", df.shape)
