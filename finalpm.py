import os
import joblib
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report
)
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier

# ============================================================
# CONFIG
# ============================================================
MODEL_DIR = "model_files"

pipeline = joblib.load(os.path.join(MODEL_DIR, "full_pipeline.joblib"))
mlp = joblib.load(os.path.join(MODEL_DIR, "mlp_price_model.joblib"))
rf = joblib.load(os.path.join(MODEL_DIR, "fraud_classifier.joblib"))
processed_columns = joblib.load(os.path.join(MODEL_DIR, "processed_columns.joblib"))
q5 = joblib.load(os.path.join(MODEL_DIR, "ppsq_q5.joblib"))

print("✔ Loaded pipeline, MLP, RF, processed_columns")

# ============================================================
# LOAD DATASET
# ============================================================
DATA_PATH = "india_housing_prices.csv"
df = pd.read_csv(DATA_PATH)
print("✔ Dataset loaded:", df.shape)

# ============================================================
# REQUIRED PREPROCESSING BEFORE PIPELINE
# (pipeline cannot convert Yes/No, must map manually)
# ============================================================

for col in ["Parking_Space", "Security"]:
    df[col] = df[col].astype(str).str.strip().map({"Yes": 1, "No": 0}).fillna(0)

# Missing passthrough columns (pipeline expects these)
required_cols = [
    "Nearby_Schools", "Nearby_Hospitals", "Pool", "Clubhouse",
    "Playground", "Gym", "Garden", "Total_Floors", "Floor_No"
]

for col in required_cols:
    if col not in df.columns:
        df[col] = 0

# Price_per_SqFt
df["Price_per_SqFt"] = df["Price_per_SqFt"].fillna(df["Price_per_SqFt"].median())

# Age_of_Property (if missing)
if "Age_of_Property" not in df.columns and "Year_Built" in df.columns:
    df["Age_of_Property"] = 2025 - df["Year_Built"]

# ============================================================
# APPLY PIPELINE (this performs ALL official preprocessing)
# ============================================================
print("✔ Applying pipeline...")
X_all = pipeline.transform(df)
if hasattr(X_all, "toarray"):
    X_all = X_all.toarray()

X_df = pd.DataFrame(X_all, columns=processed_columns)

X = X_df.drop(columns=["Price_in_Lakhs"])
y_true_price = X_df["Price_in_Lakhs"]

# ============================================================
# MLP PRICE PREDICTION
# ============================================================
print("✔ Predicting prices with MLP...")
pred_price = mlp.predict(X)
pred_price = pd.Series(pred_price, index=df.index)

df["Predicted_Price"] = pred_price
df["Price_Error"] = abs(pred_price - y_true_price)


# ============================================================
# MLP PRICE MODEL PERFORMANCE
# ============================================================
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("\n================= MLP PRICE MODEL PERFORMANCE =================\n")

true_prices = y_true_price
pred_prices = pred_price

mae = mean_absolute_error(true_prices, pred_prices)
mse = mean_squared_error(true_prices, pred_prices)
rmse = np.sqrt(mse)
r2 = r2_score(true_prices, pred_prices)
mape = np.mean(np.abs((true_prices - pred_prices) / true_prices)) * 100

print(f"MAE  : {mae:.4f} Lakhs")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f} Lakhs")
print(f"R²   : {r2:.4f}")
print(f"MAPE : {mape:.2f}%")

print("\n===============================================================\n")


# ============================================================
# REBUILD TRUE FRAUD LABELS (same rules used during training)
# ============================================================

rule_price = (df["Price_Error"] > df["Price_in_Lakhs"] * 0.40).astype(int)
rule_ppsq = (df["Price_per_SqFt"] < q5).astype(int)
rule_size = (df["Size_in_SqFt"] < df["BHK"] * 300).astype(int)

true_fraud = (rule_price | rule_ppsq | rule_size).astype(int)

df["Final_Fraud_Label"] = true_fraud

print("✔ Fraud labels rebuilt")

# ============================================================
# TRAIN–TEST SPLIT EVALUATION
# ============================================================
print("\n============= TRAIN–TEST SPLIT PERFORMANCE =============\n")

X_train, X_test, y_train, y_test = train_test_split(
    X, true_fraud, test_size=0.20, random_state=42, stratify=true_fraud
)

y_pred = rf.predict(X_test)
y_prob = rf.predict_proba(X_test)[:, 1]

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))
print("ROC-AUC  :", roc_auc_score(y_test, y_prob))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ============================================================
# 5-FOLD CROSS VALIDATION
# ============================================================
print("\n==================== 5-FOLD CROSS VALIDATION ====================\n")

rf_cv = RandomForestClassifier(
    n_estimators=300,
    max_depth=7,
    random_state=42,
    n_jobs=-1,
    class_weight={0: 1, 1: 3}
)

acc_scores = cross_val_score(rf_cv, X, true_fraud, cv=5, scoring="accuracy", n_jobs=-1)
auc_scores = cross_val_score(rf_cv, X, true_fraud, cv=5, scoring="roc_auc", n_jobs=-1)

print("CV Accuracy Mean :", np.mean(acc_scores))
print("CV ROC-AUC Mean  :", np.mean(auc_scores))
print("CV Accuracy List :", acc_scores)
print("CV ROC-AUC List  :", auc_scores)

print("\n======================== END OF EVALUATION ========================\n")
