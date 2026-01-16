import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestClassifier

MODEL_DIR = "model_files"
os.makedirs(MODEL_DIR, exist_ok=True)

full_pipeline_path = MODEL_DIR + "/full_pipeline.joblib"
mlp_path = MODEL_DIR + "/mlp_price_model.joblib"
rf_path = MODEL_DIR + "/fraud_classifier.joblib"
cols_path = MODEL_DIR + "/processed_columns.joblib"

# ============================================================
#  IF MODELS DO NOT EXIST → TRAIN EVERYTHING
# ============================================================
if not (os.path.exists(full_pipeline_path) and os.path.exists(mlp_path) and os.path.exists(rf_path)):
    print("🔧 No model found — training models...")

    df = pd.read_csv("india_housing_prices.csv")

    # ------------ Features ----------------
    num_features = ['BHK', 'Size_in_SqFt', 'Age_of_Property', 'Year_Built']
    onehot_features = ['City', 'Property_Type', 'Furnished_Status', 'Facing',
                       'Owner_Type', 'Availability_Status']
    ordinal_features = ['Public_Transport_Accessibility']

    # Amenities
    if 'Amenities' in df.columns:
        amenity_dummies = df['Amenities'].astype(str).str.get_dummies(sep=", ")
        df = pd.concat([df, amenity_dummies], axis=1)

    # Binary columns
    for col in ['Parking_Space', 'Security']:
        df[col] = df[col].astype(str).str.strip().map({'Yes': 1, 'No': 0}).fillna(0)

    # Drop unused
    drop_cols = ["Amenities", "Locality", "State", "ID"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    # Safety for Price_per_SqFt
    if "Price_per_SqFt" not in df.columns:
        df["Price_per_SqFt"] = 0
    df["Price_per_SqFt"] = df["Price_per_SqFt"].fillna(df["Price_per_SqFt"].median())

    # ------------ Create full preprocessing pipeline ----------------
    pipeline = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_features),

        ("ohe", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]), onehot_features),

        ("ord", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ord", OrdinalEncoder(categories=[["Low", "Medium", "High"]]))
        ]), ordinal_features),

    ], remainder="passthrough")

    # ------------ Fit-transform entire dataset ----------------
    X_all = pipeline.fit_transform(df)
    if hasattr(X_all, "toarray"):
        X_all = X_all.toarray()

    ohe_names = pipeline.named_transformers_["ohe"].named_steps["ohe"].get_feature_names_out(onehot_features)
    processed_columns = num_features + list(ohe_names) + ordinal_features

    remainder = [c for c in df.columns if c not in num_features + onehot_features + ordinal_features]
    processed_columns += remainder

    df_proc = pd.DataFrame(X_all, columns=processed_columns)

    # ============================================================
    #  NEW: OUT-OF-FOLD PRICE PREDICTIONS (correct fraud labels)
    # ============================================================
    X = df_proc.drop(columns=["Price_in_Lakhs"])
    y = df_proc["Price_in_Lakhs"]

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    oof_predictions = np.zeros(len(df_proc))

    for train_index, valid_index in kf.split(X):
        X_train, X_val = X.iloc[train_index], X.iloc[valid_index]
        y_train = y.iloc[train_index]

        mlp_fold = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42)
        mlp_fold.fit(X_train, y_train)

        oof_predictions[valid_index] = mlp_fold.predict(X_val)

    df_proc["Predicted_Price"] = oof_predictions
    df_proc["Price_Error"] = abs(df_proc["Predicted_Price"] - df_proc["Price_in_Lakhs"])

    # ------------------------------------------------------------
    #  FRAUD RULESET (REPLACED SECTION: realistic composite rules)
    #  (replaces the original simple fraud-labeling block)
    # ------------------------------------------------------------

    # Rule 1: Price mismatch > 40% (uses df_proc predictions)
    rule_price = (df_proc["Price_Error"] > df_proc["Price_in_Lakhs"] * 0.40).astype(int)

    # Rule 2: PPSQ extremely cheap (<5% percentile)
    q5 = df["Price_per_SqFt"].quantile(0.05)
    rule_ppsq_low = (df["Price_per_SqFt"] < q5).astype(int)

    # Rule 3: PPSQ extremely expensive (>95% percentile)
    q95 = df["Price_per_SqFt"].quantile(0.95)
    rule_ppsq_high = (df["Price_per_SqFt"] > q95).astype(int)

    # Rule 4: Size too small (<300 sqft per BHK)
    # use raw df for physical features
    rule_size_small = (df["Size_in_SqFt"] < df["BHK"] * 300).astype(int)

    # # Rule 5: Large BHK but very small area (<350 sqft per BHK)
    # rule_large_bhk = (df["Size_in_SqFt"] < df["BHK"] * 350).astype(int)

    # Rule 6: Amenity-price mismatch (luxury amenities but cheap price)
    # ensure amenity columns exist before summation
    amen_cols = ["Pool", "Clubhouse", "Gym", "Garden"]
    luxury_components = [df[c] if c in df.columns else 0 for c in amen_cols]
    luxury_score = sum(luxury_components)
    rule_amenity_mismatch = ((luxury_score >= 3) & (df["Price_per_SqFt"] < q5)).astype(int)

    # Rule 7: Old property but high price (Age>30 yrs AND PPSQ > 90th percentile)
    q90 = df["Price_per_SqFt"].quantile(0.90)
    rule_age_price = ((df["Age_of_Property"] > 30) & (df["Price_per_SqFt"] > q90)).astype(int)

    # FINAL FRAUD LABEL (applied to df_proc rows)
    # Note: combine rules; rules that were computed on raw df align by index with df_proc
    df_proc["Final_Fraud_Label"] = (
        rule_price.values |
        rule_ppsq_low.values |
        rule_ppsq_high.values |
        rule_size_small.values |
        # rule_large_bhk.values |
        rule_amenity_mismatch.values |
        rule_age_price.values
    ).astype(int)

    print("✔ New fraud labels created using realistic rules.")

    # ============================================================
    #  Train FINAL MLP on FULL data (for real predictions)
    # ============================================================
    mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42)
    mlp.fit(X, y)

    print("Price model trained.")

    # ============================================================
    #  Train Fraud Classifier (REPLACED TRAINING CONFIG)
    # ============================================================
    rf = RandomForestClassifier(
        n_estimators=350,
        max_depth=8,
        random_state=42,
        n_jobs=-1,
        class_weight={0: 1, 1: 3}
    )
    rf.fit(X, df_proc["Final_Fraud_Label"])

    print("Fraud model trained.")

    # Save all models
    joblib.dump(pipeline, full_pipeline_path)
    joblib.dump(mlp, mlp_path)
    joblib.dump(rf, rf_path)
    joblib.dump(processed_columns, cols_path)

    # Save PPSQ thresholds
    joblib.dump(q5, os.path.join(MODEL_DIR, "ppsq_q5.joblib"))
    joblib.dump(q95, os.path.join(MODEL_DIR, "ppsq_q95.joblib"))

    print("✔ Model files saved.")

# ============================================================
#  IF MODELS EXIST → LOAD THEM
# ============================================================
else:
    print("✔ Models found — loading...")
    pipeline = joblib.load(full_pipeline_path)
    mlp = joblib.load(mlp_path)
    rf = joblib.load(rf_path)
    processed_columns = joblib.load(cols_path)

# ============================================================
#  TEST PREDICTION ON A RANDOM SAMPLE
# ============================================================
df = pd.read_csv("D:/Anantha/Academic/SEM 5/MLG/final/india_housing_prices.csv")
new_input = df.sample(1, random_state=42).to_dict(orient="records")[0]
print("New input:", new_input)

new_df = pd.DataFrame([new_input])
new_df.drop(columns=[c for c in ["Locality", "State", "ID"] if c in new_df.columns], inplace=True)

for col in ['Parking_Space', 'Security']:
    if col in new_df.columns:
        new_df[col] = new_df[col].astype(str).str.strip().map({'Yes': 1, 'No': 0}).fillna(0)

missing_cols = [
    'Nearby_Schools', 'Pool', 'Clubhouse', 'Nearby_Hospitals',
    'Playground', 'Total_Floors', 'Gym', 'Floor_No', 'Garden', 'Price_in_Lakhs'
]
for col in missing_cols:
    if col not in new_df.columns:
        new_df[col] = 0

x_new = pipeline.transform(new_df)
if hasattr(x_new, "toarray"):
    x_new = x_new.toarray()

x_new_df = pd.DataFrame(x_new, columns=processed_columns)
x_new_final = x_new_df.drop(columns=["Price_in_Lakhs"])

pred_price = mlp.predict(x_new_final)[0]
fraud_class = rf.predict(x_new_final)[0]
fraud_prob = rf.predict_proba(x_new_final)[0][1]

q5 = joblib.load(os.path.join(MODEL_DIR, "ppsq_q5.joblib"))
q95 = joblib.load(os.path.join(MODEL_DIR, "ppsq_q95.joblib"))

ppsq_cheap_flag = int(new_input["Price_per_SqFt"] < q5)
ppsq_expensive_flag = int(new_input["Price_per_SqFt"] > q95)


print("\n======================")
print("Predicted Price:", pred_price)
print("Fraud Detection:", fraud_class)
print("Fraud Probability:", fraud_prob)
print("PPSQ Fraud Flag:", ppsq_cheap_flag, ppsq_expensive_flag)
print("======================\n")
