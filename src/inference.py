import pandas as pd
import joblib

# ===== LOAD MODEL =====
model = joblib.load("models/customer_default_model.pkl")

# Example: new customer data (replace with real values)
new_customer = pd.DataFrame({
    "fea_1": [0.5],
    "fea_2": [1.2],
    "fea_3": [0.8],
    "fea_4": [2.1],
    "fea_5": [0.0],
    "fea_6": [1.5],
    "fea_7": [0.3],
    "fea_8": [2.7],
    "fea_9": [1.1],
    "fea_10": [0.9],
    "fea_11": [1.4]
})

# ===== PREDICT =====
prediction = model.predict(new_customer)
print("Prediction:", prediction)  # 0 = safe, 1 = default

