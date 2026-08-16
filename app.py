"""
app.py
------
Streamlit app for Car Price Prediction.
Loads the trained pipeline (preprocessing + model) and model_info.json,
builds inputs automatically based on the dataset's actual columns,
and predicts price from user input.
"""

import json
import joblib
import pandas as pd
import streamlit as st

DATA_PATH = "C:/Users/grsan/Downloads/car-price/cars.csv"
MODEL_PATH = "C:/Users/grsan/Downloads/car-price/car_price_model.pkl"
INFO_PATH = "C:/Users/grsan/Downloads/car-price/model_info.json"

st.set_page_config(page_title="Car Price Prediction", page_icon="🚗")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_info():
    with open(INFO_PATH, "r") as f:
        return json.load(f)


model = load_model()
info = load_info()

st.title("Car Price Prediction")
st.write("Enter the details of a car below to estimate its price.")

st.divider()
st.subheader("Car Details")

user_input = {}

# --- Numerical inputs ---
for col in info["numerical_cols"]:
    rng = info["numerical_ranges"][col]
    # Year-like columns get integer step; everything else gets float step
    if col.lower() == "year" or "year" in col.lower():
        user_input[col] = st.number_input(
            col,
            min_value=int(rng["min"]),
            max_value=int(rng["max"]) + 1,  # allow a bit beyond max
            value=int(rng["mean"]),
            step=1,
        )
    else:
        user_input[col] = st.number_input(
            col,
            min_value=float(rng["min"]),
            max_value=float(rng["max"]) * 1.5,
            value=float(round(rng["mean"], 2)),
        )

# --- Categorical inputs ---
for col in info["categorical_cols"]:
    options = info["categorical_options"][col]
    user_input[col] = st.selectbox(col, options)

st.divider()

if st.button("Predict Car Price", type="primary"):
    input_df = pd.DataFrame([user_input])[info["feature_cols"]]
    prediction = model.predict(input_df)[0]

    st.subheader("Estimated Car Price")
    st.markdown(f"### $ {prediction:,.2f}")

st.divider()

# --- Model information section ---
with st.expander("Model Information"):
    st.write(f"**Model used:** {info['model_used']}")
    st.write(f"**Training records:** {info['n_training_records']}")
    st.write(f"**Number of features:** {info['n_features']}")
    st.write(f"**R² score:** {info['r2']:.4f}")
    st.write(f"**MAE:** {info['mae']:,.2f}")
    st.write(f"**RMSE:** {info['rmse']:,.2f}")
