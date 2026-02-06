import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

# ===== LOAD DATA =====
DATA_PATH = "/Users/sanelecele/credit-risk-loan-default-prediction/data/customer_data.csv"
data = pd.read_csv(DATA_PATH)
print("Dataset loaded successfully, shape:", data.shape)

# ===== EXPLORATION =====
print(data.head())
print("\nMissing values per column:\n", data.isnull().sum())
print("\nClass distribution:\n", data['label'].value_counts())

# ===== CLEANING =====
data = data.dropna()
if "id" in data.columns:
    data = data.drop("id", axis=1)

# ===== SPLIT =====
y = data["label"]
X = data.drop("label", axis=1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ===== SCALING =====
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ===== MODEL =====
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)
model.fit(X_train, y_train)

# ===== EVALUATION =====
y_pred = model.predict(X_test)
print("\nModel Evaluation")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred, zero_division=0))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ===== SAVE MODEL =====
joblib.dump(model, "models/customer_default_model.pkl")
print("\nModel saved to models/customer_default_model.pkl")
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

# ===== LOAD DATA =====
DATA_PATH = "/Users/sanelecele/credit-risk-loan-default-prediction/data/customer_data.csv"
data = pd.read_csv(DATA_PATH)
print("Dataset loaded successfully, shape:", data.shape)

# ===== EXPLORATION =====
print(data.head())
print("\nMissing values per column:\n", data.isnull().sum())
print("\nClass distribution:\n", data['label'].value_counts())

# ===== CLEANING =====
data = data.dropna()
if "id" in data.columns:
    data = data.drop("id", axis=1)

# ===== SPLIT =====
y = data["label"]
X = data.drop("label", axis=1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ===== SCALING =====
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ===== MODEL =====
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)
model.fit(X_train, y_train)

# ===== EVALUATION =====
y_pred = model.predict(X_test)
print("\nModel Evaluation")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(
    y_test, y_pred, zero_division=0))
