"""
train.py
--------
Trains a Random Forest regression model to predict car prices.

Pipeline:
1. Load data
2. Clean data (check duplicates / missing values)
3. Split features (X) and target (y)
4. Build a preprocessing + model Pipeline (no data leakage)
5. Train/test split
6. Fit model
7. Evaluate (MAE, RMSE, R2)
8. Save the full pipeline (preprocessing + model) as one .pkl file
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import json
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------
DATA_PATH = "C:/Users/grsan/Downloads/car-price/cars.csv"
MODEL_PATH = "C:/Users/grsan/Downloads/car-price/car_price_model.pkl"
INFO_PATH = "C:/Users/grsan/Downloads/car-price/model_info.json"

df = pd.read_csv(DATA_PATH)
print(f"Loaded dataset with shape: {df.shape}")

# ---------------------------------------------------------------
# 2. Basic cleaning checks
# ---------------------------------------------------------------
print("\nMissing values per column:")
print(df.isnull().sum())

duplicate_count = df.duplicated().sum()
print(f"\nDuplicate rows: {duplicate_count}")
if duplicate_count > 0:
    df = df.drop_duplicates()
    print("Duplicates removed.")

# Drop rows where the target itself is missing (can't train on those)
df = df.dropna(subset=["Price"])

# ---------------------------------------------------------------
# 3. Define target and features
# ---------------------------------------------------------------
TARGET_COL = "Price"

# "Car ID" is a unique identifier with no predictive value -> excluded
ID_COLS = ["Car ID"]

feature_cols = [c for c in df.columns if c not in ID_COLS + [TARGET_COL]]

# Identify numerical vs categorical features automatically
numerical_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df[feature_cols].select_dtypes(exclude=[np.number]).columns.tolist()

print(f"\nTarget column: {TARGET_COL}")
print(f"Numerical features: {numerical_cols}")
print(f"Categorical features: {categorical_cols}")

X = df[feature_cols]
y = df[TARGET_COL]

# ---------------------------------------------------------------
# 4. Preprocessing (fit only on training data via Pipeline)
# ---------------------------------------------------------------
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown="ignore")

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_cols),
        ("cat", categorical_transformer, categorical_cols),
    ]
)

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=None,
    random_state=42,
    n_jobs=-1,
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", model),
])

# ---------------------------------------------------------------
# 5. Train/test split
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------------------------------------
# 6. Train
# ---------------------------------------------------------------
pipeline.fit(X_train, y_train)

# ---------------------------------------------------------------
# 7. Evaluate
# ---------------------------------------------------------------
y_pred = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n--- Model Evaluation ---")
print(f"MAE  (Mean Absolute Error): {mae:,.2f}")
print(f"RMSE (Root Mean Squared Error): {rmse:,.2f}")
print(f"R2 Score: {r2:.4f}")

print("""
What these metrics mean:
- MAE: On average, predictions are off by this many currency units.
- RMSE: Similar to MAE but penalizes larger errors more heavily.
- R2 Score: Proportion of price variation explained by the model (closer to 1.0 is better).
""")

# Actual vs Predicted plot
os.makedirs("model", exist_ok=True)
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.4, color="steelblue")
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], "r--", label="Perfect Prediction")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Car Price")
plt.legend()
plt.tight_layout()
plt.savefig("model/actual_vs_predicted.png")
print("Saved actual-vs-predicted plot to model/actual_vs_predicted.png")

# ---------------------------------------------------------------
# 8. Save trained pipeline (preprocessing + model together)
# ---------------------------------------------------------------
joblib.dump(pipeline, MODEL_PATH)
print(f"\nSaved trained pipeline to {MODEL_PATH}")

# Save extra info for the Streamlit app to display
model_info = {
    "model_used": "Random Forest Regressor",
    "n_training_records": int(len(X_train)),
    "n_features": int(len(feature_cols)),
    "numerical_cols": numerical_cols,
    "categorical_cols": categorical_cols,
    "feature_cols": feature_cols,
    "target_col": TARGET_COL,
    "mae": float(mae),
    "rmse": float(rmse),
    "r2": float(r2),
    # store unique values of each categorical column so the Streamlit
    # app can build selectboxes without re-reading the whole CSV
    "categorical_options": {c: sorted(df[c].dropna().unique().tolist()) for c in categorical_cols},
    "numerical_ranges": {
        c: {"min": float(df[c].min()), "max": float(df[c].max()), "mean": float(df[c].mean())}
        for c in numerical_cols
    },
}

with open(INFO_PATH, "w") as f:
    json.dump(model_info, f, indent=2)

print(f"Saved model info to {INFO_PATH}")
print("\nTraining complete.")
