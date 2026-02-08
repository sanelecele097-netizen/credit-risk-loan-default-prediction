"""Generate common report figures for the credit risk project."""

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import shap
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Paths
DATA_PATH = "/Users/sanelecele/credit-risk-loan-default-prediction/data/customer_data.csv"
FIG_DIR = Path("/Users/sanelecele/credit-risk-loan-default-prediction/reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Load data
data = pd.read_csv(DATA_PATH)

# Basic cleaning
if "id" in data.columns:
    data = data.drop("id", axis=1)

data = data.dropna()

# Split
X = data.drop("label", axis=1)
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)
model.fit(X_train_scaled, y_train)

# ===== Confusion Matrix =====
y_pred = model.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(FIG_DIR / "confusion_matrix.png", dpi=160)
plt.close()

# ===== Feature Importance =====
importances = model.feature_importances_
feat_importance = pd.Series(importances, index=X.columns).sort_values(ascending=False)

plt.figure(figsize=(8, 4))
feat_importance.head(10).plot(kind="bar")
plt.title("Top 10 Feature Importances")
plt.tight_layout()
plt.savefig(FIG_DIR / "feature_importance.png", dpi=160)
plt.close()

# ===== SHAP Summary =====
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test_scaled)

plt.figure()
shap.summary_plot(shap_values, X_test, show=False)
plt.title("SHAP Summary")
plt.tight_layout()
plt.savefig(FIG_DIR / "shap_summary.png", dpi=160)
plt.close()

print("Saved figures to:", FIG_DIR)
