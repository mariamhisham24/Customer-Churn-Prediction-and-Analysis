"""
Milestone 3: Machine Learning Model Development and Optimization
Customer Churn Prediction and Analysis
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import json
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                              roc_auc_score, confusion_matrix, RocCurveDisplay, classification_report)
from imblearn.over_sampling import SMOTE

FIG_DIR = "C:/Users/engis/Desktop/project/data/churn_project/figures"
MODEL_DIR = "C:/Users/engis/Desktop/project/data/churn_project/models"
REPORT_DIR = "C:/Users/engis/Desktop/project/data/churn_project/reports"

df = pd.read_csv("C:/Users/engis/Desktop/project/data/churn_project/data/telco_churn_features.csv")

# ---------------------------------------------------------------
# 1. PREPARE FEATURES / TARGET
# ---------------------------------------------------------------
y = (df["Churn"] == "Yes").astype(int)
drop_cols = ["customerID", "Churn", "Churn_bin"]
X = df.drop(columns=drop_cols)

cat_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
num_features = [c for c in X.columns if c not in cat_features]
print("Categorical features:", cat_features)
print("Numeric features:", num_features)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
    ]
)

# ---------------------------------------------------------------
# 2. TRAIN / TEST SPLIT (stratified to keep churn balance)
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {X_train.shape}, Test size: {X_test.shape}")
print("Train churn rate:", y_train.mean().round(3), "| Test churn rate:", y_test.mean().round(3))

# Fit-transform preprocessing, then balance classes on TRAIN only via SMOTE
X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)

smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train_proc, y_train)
print(f"After SMOTE balancing -> Train shape: {X_train_bal.shape}, "
      f"Class balance: {np.bincount(y_train_bal)}")

# ---------------------------------------------------------------
# 3. MODEL SELECTION + TRAINING (cross-validated)
# ---------------------------------------------------------------
models = {
    "LogisticRegression": LogisticRegression(max_iter=2000, random_state=42),
    "RandomForest": RandomForestClassifier(random_state=42),
    "GradientBoosting": GradientBoostingClassifier(random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for name, model in models.items():
    model.fit(X_train_bal, y_train_bal)
    y_pred = model.predict(X_test_proc)
    y_proba = model.predict_proba(X_test_proc)[:, 1]

    results[name] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    print(f"\n--- {name} ---")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

results_df = pd.DataFrame(results).T.round(4)
print("\nModel comparison (baseline, before tuning):")
print(results_df)
results_df.to_csv(f"{REPORT_DIR}/model_comparison_baseline.csv")

# ---------------------------------------------------------------
# 4. HYPERPARAMETER TUNING (Grid Search on best-looking candidate: GradientBoosting)
# ---------------------------------------------------------------
param_grid = {
    "n_estimators": [100, 200],
    "learning_rate": [0.05, 0.1],
    "max_depth": [2, 3, 4],
}
gb = GradientBoostingClassifier(random_state=42)
grid = GridSearchCV(gb, param_grid, scoring="f1", cv=cv, n_jobs=-1)
grid.fit(X_train_bal, y_train_bal)
print("\nBest GB params:", grid.best_params_)
print("Best CV F1:", round(grid.best_score_, 4))

best_gb = grid.best_estimator_
y_pred_best = best_gb.predict(X_test_proc)
y_proba_best = best_gb.predict_proba(X_test_proc)[:, 1]

tuned_metrics = {
    "accuracy": accuracy_score(y_test, y_pred_best),
    "precision": precision_score(y_test, y_pred_best),
    "recall": recall_score(y_test, y_pred_best),
    "f1": f1_score(y_test, y_pred_best),
    "roc_auc": roc_auc_score(y_test, y_proba_best),
}
print("\nTuned GradientBoosting test metrics:", {k: round(v, 4) for k, v in tuned_metrics.items()})

# Also tune Logistic Regression (often competitive & interpretable, quick grid)
lr_grid = {"C": [0.01, 0.1, 1, 10], "penalty": ["l2"]}
lr = LogisticRegression(max_iter=3000, random_state=42)
lr_search = GridSearchCV(lr, lr_grid, scoring="f1", cv=cv, n_jobs=-1)
lr_search.fit(X_train_bal, y_train_bal)
best_lr = lr_search.best_estimator_
y_pred_lr = best_lr.predict(X_test_proc)
y_proba_lr = best_lr.predict_proba(X_test_proc)[:, 1]
lr_metrics = {
    "accuracy": accuracy_score(y_test, y_pred_lr),
    "precision": precision_score(y_test, y_pred_lr),
    "recall": recall_score(y_test, y_pred_lr),
    "f1": f1_score(y_test, y_pred_lr),
    "roc_auc": roc_auc_score(y_test, y_proba_lr),
}
print("Tuned LogisticRegression test metrics:", {k: round(v, 4) for k, v in lr_metrics.items()},
      "| best C:", lr_search.best_params_)

# ---------------------------------------------------------------
# 5. FINAL MODEL COMPARISON & SELECTION
# ---------------------------------------------------------------
final_comparison = pd.DataFrame({
    "LogisticRegression_tuned": lr_metrics,
    "GradientBoosting_tuned": tuned_metrics,
}).T.round(4)
final_comparison.to_csv(f"{REPORT_DIR}/model_comparison_final.csv")
print("\nFinal tuned model comparison:\n", final_comparison)

# Select best by F1 (business priority: catch churners without excessive false positives)
best_name = final_comparison["f1"].idxmax()
best_model = best_gb if "GradientBoosting" in best_name else best_lr
best_proba = y_proba_best if "GradientBoosting" in best_name else y_proba_lr
best_pred = y_pred_best if "GradientBoosting" in best_name else y_pred_lr
print(f"\n>>> Selected final model: {best_name}")

# ---------------------------------------------------------------
# 6. EVALUATION VISUALS FOR FINAL MODEL
# ---------------------------------------------------------------
cm = confusion_matrix(y_test, best_pred)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"], ax=ax)
ax.set_title(f"Confusion Matrix - {best_name}")
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/10_confusion_matrix.png"); plt.close()

fig, ax = plt.subplots(figsize=(5, 5))
RocCurveDisplay.from_predictions(y_test, best_proba, ax=ax, name=best_name)
ax.set_title("ROC Curve - Final Model")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/11_roc_curve.png"); plt.close()

# Model comparison bar chart
fig, ax = plt.subplots(figsize=(8, 5))
results_df[["accuracy", "precision", "recall", "f1", "roc_auc"]].plot(kind="bar", ax=ax)
ax.set_title("Baseline Model Comparison")
ax.set_ylabel("Score"); ax.legend(loc="lower right")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/12_model_comparison.png"); plt.close()

print("\nSaved evaluation figures (confusion matrix, ROC curve, model comparison).")

# ---------------------------------------------------------------
# 7. SAVE FINAL MODEL + PREPROCESSOR
# ---------------------------------------------------------------
final_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", best_model),
])
# Refit the full pipeline cleanly on ORIGINAL (unbalanced) train data is not correct since
# best_model was trained on SMOTE-balanced processed data. We persist preprocessor + model separately
# and also wrap a callable pipeline for the API that applies the same preprocessing at inference time.
joblib.dump(preprocessor, f"{MODEL_DIR}/preprocessor.joblib")
joblib.dump(best_model, f"{MODEL_DIR}/churn_model.joblib")

model_meta = {
    "model_name": best_name,
    "features_numeric": num_features,
    "features_categorical": cat_features,
    "test_metrics": {k: round(v, 4) for k, v in
                      (tuned_metrics if "GradientBoosting" in best_name else lr_metrics).items()},
    "trained_rows": int(X_train_bal.shape[0]),
    "test_rows": int(X_test.shape[0]),
}
with open(f"{MODEL_DIR}/model_metadata.json", "w") as f:
    json.dump(model_meta, f, indent=2)

print("\nFinal model, preprocessor, and metadata saved to", MODEL_DIR)
print(json.dumps(model_meta, indent=2))
