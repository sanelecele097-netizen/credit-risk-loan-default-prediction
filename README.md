# Customer Default Prediction Project

## otivation & Business Context
Lending institutions face significant risk when customers default on loans. This project builds a machine learning model to predict customer loan default risk, helping reduce financial losses and improve lending decisions.

## roject Overview
- Dataset: `data/customer_data.csv` (synthetic but realistic financial/behavioral data).
- Target: `label` (1 = default, 0 = no default).
- Features: `fea_1` … `fea_11`.

## Procedures Performed
1. Data exploration and cleaning (drop missing values, remove `id`).
2. Feature engineering (scaling with StandardScaler).
3. Model building (Random Forest Classifier with `class_weight="balanced"`).
4. Evaluation (accuracy, confusion matrix).
5. Explainability (feature importance, SHAP plots).
6. Model saving (`models/customer_default_model.pkl`).

## Repository Structure
credit-risk-loan-default-prediction/
│
├── data/              # Raw dataset(s)
├── src/               # Source code scripts
├── notebooks/         # Jupyter notebooks
├── models/            # Saved models
├── README.md           # Project documentation
├── requirements.txt    # Python dependencies
└── report.pdf          # Full project report

## How to Run
bash

# Clone repo
git clone https://github.com/<your-username>/credit-risk-loan-default-prediction.git
cd credit-risk-loan-default-prediction

# Install dependencies
pip install -r requirements.txt

# Run training script
python src/train_model.py
