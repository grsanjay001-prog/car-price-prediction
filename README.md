<<<<<<< HEAD
# Car Price Prediction

A beginner-friendly, end-to-end machine learning application that predicts car prices
from a set of car attributes, with a Streamlit web interface for interactive predictions.

## Dataset Description

The dataset (`data/cars.csv`) contains 2,500 car records with the following columns:

| Column        | Type        | Notes                                  |
|---------------|-------------|-----------------------------------------|
| Car ID        | Identifier  | Excluded from modeling (no predictive value) |
| Brand         | Categorical | 7 brands (Tesla, BMW, Audi, Ford, Honda, Mercedes, Toyota) |
| Model         | Categorical | 28 unique models |
| Year          | Numerical   | 2000–2023 |
| Engine Size   | Numerical   | 1.0–6.0 |
| Fuel Type     | Categorical | Petrol, Electric, Diesel, Hybrid |
| Transmission  | Categorical | Manual, Automatic |
| Mileage       | Numerical   | 15–299,967 |
| Condition     | Categorical | New, Used, Like New |
| **Price**     | **Target**  | Value to predict |

The dataset had **no missing values and no duplicate rows**, so no imputation or
deduplication was required beyond a safety check in `train.py`.

## ML Approach

- **Target column:** `Price`
- **Excluded column:** `Car ID` (a unique identifier, not a predictive feature)
- **Numerical features:** Year, Engine Size, Mileage → scaled with `StandardScaler`
- **Categorical features:** Brand, Model, Fuel Type, Transmission, Condition → encoded with `OneHotEncoder`
- **Model:** Random Forest Regressor (robust default choice for tabular data with mixed feature types, no heavy tuning required)
- All preprocessing is wrapped in a scikit-learn `Pipeline` + `ColumnTransformer`, fit **only** on the training split, so there is no data leakage. The saved `.pkl` file contains the full pipeline (preprocessing + model), so the Streamlit app can feed it raw user input directly.

### A note on model performance

On this dataset, the trained model's R² score is **close to zero (or slightly negative)**,
and the MAE/RMSE are large relative to the price range. This means the features in this
particular dataset (brand, year, mileage, engine size, etc.) have **very little statistical
relationship with price** — the values appear to be randomly generated rather than following
real-world car pricing patterns. This isn't a bug in the code; it's a property of the data.
If you plug in a real-world car dataset with genuine price relationships, the same pipeline
will produce a much more accurate model.

## Features Used

`Brand, Model, Year, Engine Size, Fuel Type, Transmission, Mileage, Condition`

## Evaluation Metrics

Printed at the end of training and shown in the Streamlit app's "Model Information" panel:

- **MAE (Mean Absolute Error):** average absolute difference between predicted and actual price.
- **RMSE (Root Mean Squared Error):** similar to MAE, but penalizes large errors more heavily.
- **R² Score:** proportion of price variance explained by the model (1.0 = perfect, 0 = no better than guessing the mean).

An actual-vs-predicted scatter plot is saved to `model/actual_vs_predicted.png` after training.

## Project Structure

```text
car-price-prediction/
│
├── data/
│   └── cars.csv
│
├── model/
│   ├── car_price_model.pkl       # trained pipeline (preprocessing + model)
│   ├── model_info.json           # metrics + column info used by the Streamlit app
│   └── actual_vs_predicted.png   # evaluation plot
│
├── train.py
├── app.py
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## How to Train

```bash
python train.py
```

This will clean the data, train the Random Forest pipeline, print evaluation metrics,
save the plot, and save `model/car_price_model.pkl` + `model/model_info.json`.

## How to Run the Streamlit App

```bash
streamlit run app.py
```

This opens a browser window where you can enter car details and click
**Predict Car Price** to see the estimated price.
=======
# car-price-prediction
>>>>>>> 7527fb0dececc09f4e7adbc89a8791de6d81af92
