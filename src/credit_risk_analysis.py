# ===============================
# CUSTOMER DEFAULT PREDICTION MODEL (Business-Ready)
# ===============================

# ===== IMPORT LIBRARIES =====
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ===== LOAD DATA =====
DATA_PATH = "/Users/sanelecele/credit-risk-loan-default-prediction/data/customer_data.csv"

print("Loading dataset...")
data = pd.read_csv(DATA_PATH)

print("\nDataset shape:", data.shape)
print("\nColumns:\n", data.columns)

# ===== HANDLE MISSING VALUES =====
print("\nMissing values in each column:")
print(data.isnull().sum())

# Drop rows with ANY missing values (spotless dataset requirement)
data = data.dropna()

print("\nAfter dropping NaNs, dataset shape:", data.shape)
print("Any NaNs left?", data.isnull().any().any())

# ===== CLASS DISTRIBUTION CHECK =====
print("\nClass distribution:")
print(data["label"].value_counts())

# ===== DROP ID COLUMN =====
if "id" in data.columns:
    data = data.drop("id", axis=1)

# ===== SPLIT TARGET AND FEATURES =====
TARGET_COL = "label"
y = data[TARGET_COL]
X = data.drop(TARGET_COL, axis=1)

# ===== TRAIN TEST SPLIT =====
print("\nSplitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ===== FEATURE SCALING =====
print("\nScaling features...")
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ===== TRAIN MODEL =====
print("\nTraining Random Forest model...")
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"  # Handle class imbalance
)
model.fit(X_train, y_train)

# ===== MODEL EVALUATION =====
print("\nEvaluating model...")
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ===== FEATURE IMPORTANCE =====
print("\nGenerating feature importance plot...")
feature_names = X.columns
importances = model.feature_importances_

feat_importance = pd.Series(importances, index=feature_names)
feat_importance = feat_importance.sort_values(ascending=False)

plt.figure(figsize=(10, 6))
feat_importance.head(15).plot(kind="bar")
plt.title("Top 15 Feature Importances")
plt.show()

# ===== SHAP EXPLAINABILITY =====
print("\nGenerating SHAP explainability...")
explainer = shap.TreeExplainer(model)
X_test_df = pd.DataFrame(X_test, columns=feature_names)
shap_values = explainer.shap_values(X_test_df)

plt.figure()
shap.summary_plot(shap_values, X_test_df)

# ===== SAVE MODEL =====
MODEL_PATH = "/Users/sanelecele/credit-risk-loan-default-prediction/models/customer_default_model.pkl"
print("\nSaving trained model...")
joblib.dump(model, MODEL_PATH)
print("\nModel saved at:", MODEL_PATH)

print("\nPipeline completed successfully!")
