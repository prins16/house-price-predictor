# House Price Prediction (Streamlit + scikit-learn)

An interactive machine learning web application for predicting residential house prices, benchmarking scikit-learn regression models, and exploring housing market data.

## Features

- **Interactive Price Predictor**: Adjust area, bedrooms, bathrooms, stories, and binary amenities (`mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`) to get instant valuations, error bands (`±MAE`), cross-model estimates, what-if amenity impacts, and comparable listings.
- **Scikit-Learn Pipeline & Model Benchmarking**: Compares `Ridge Regression`, `Linear Regression`, `Gradient Boosting`, and `Random Forest` using `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, 5-fold cross-validation, and an 80/20 train-test split.
- **Data Explorer & Custom CSV Support**: Inspect price distributions, area-vs-price trends, amenity price premiums, or upload your own CSV matching the schema to retrain models live.

## Project Structure

- `data/housing.csv` — Housing dataset (545 rows, 10 columns).
- `ml_pipeline.py` — Data validation, scikit-learn preprocessing & model training pipeline, evaluation, and serialization.
- `train.py` — CLI script to train, benchmark, and persist models under `artifacts/`.
- `app.py` — Streamlit UI application.
- `requirements.txt` — Python dependencies.

## Quick Start

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```
