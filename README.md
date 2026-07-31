# 🚗 Car Price Prediction

A production-ready **Streamlit** web application that predicts the estimated market price of a used car using a trained **Gradient Boosting Regressor** model.

Live demo: *add your Streamlit Community Cloud URL here after deployment*

---

## 📖 Project Overview

This project takes a used-car dataset through a complete machine learning workflow — cleaning, exploratory data analysis, feature engineering, model training, and comparison — and packages the best-performing model into an interactive web app. Users enter a car's details (brand, year, mileage, engine size, fuel type, transmission, and number of previous owners) and receive an instant price estimate.

---

## 📂 Dataset

The dataset (`cars_data.csv`) contains **1,000 records** of used cars with the following columns:

| Column | Description |
|---|---|
| `Brand` | Car manufacturer (BMW, Honda, Hyundai, Kia, Mazda, Mercedes, Nissan, Toyota) |
| `Year` | Manufacturing year |
| `Mileage` | Total distance driven (km) |
| `Engine_Size` | Engine displacement (L) |
| `Fuel_Type` | Diesel, Electric, Hybrid, or Petrol |
| `Transmission` | Automatic or Manual |
| `Previous_Owners` | Number of previous owners |
| `Price` | Sale price (target variable) |

---

## 🔬 Machine Learning Workflow

1. **Data Cleaning** — Handled missing values (categorical columns filled with mode, numerical columns filled with median, rows with missing target dropped) and corrected the `Previous_Owners` column (blank strings converted to numeric).
2. **Exploratory Data Analysis (EDA)** — Analyzed price distribution, brand frequency, fuel type/transmission balance, and correlations between numerical features and price.
3. **Feature Engineering & Encoding** — One-Hot Encoded `Brand`, `Fuel_Type`, and `Transmission` with `drop_first=True` to avoid the dummy variable trap.
4. **Train/Test Split** — 80/20 split with `random_state=42`.
5. **Model Training & Comparison** — Trained and evaluated four regression models.
6. **Model Selection** — The Gradient Boosting Regressor was selected as the final model based on the lowest error and highest R² score.

---

## 🤖 Models Used

| Model | R² Score | MAE | RMSE |
|---|---|---|---|
| Linear Regression | 0.7351 | — | — |
| Decision Tree Regressor | 0.1548 | — | — |
| Random Forest Regressor | 0.7190 | 2127.10 | — |
| **Gradient Boosting Regressor** ✅ | **0.8512** | **1472.71** | **2596.44** |

**Gradient Boosting Regressor** (`n_estimators=200`, `learning_rate=0.1`, `max_depth=3`, `random_state=42`) was the top performer and is the model deployed in this app.

---

## ⚙️ Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
```

---

## ▶️ Run Locally

```bash
streamlit run app.py
```

The app will open automatically in your default browser at `http://localhost:8501`.

---

## ☁️ Deployment on Streamlit Community Cloud

1. Push this repository to GitHub (make sure `app.py`, `best_car_price_model.pkl`, `feature_columns.pkl`, `categories.pkl`, and `requirements.txt` are all committed).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository, branch, and set the main file path to `app.py`.
4. Click **Deploy**. The app will build automatically using `requirements.txt`.

No manual file creation is needed — all model artifacts are included in the repository and load automatically at runtime.

---

## 🗂️ Folder Structure

```
car-price-prediction/
│
├── app.py                      # Streamlit application
├── train_pipeline.py           # Script used to reproduce preprocessing & train the model
├── best_car_price_model.pkl    # Trained Gradient Boosting Regressor
├── feature_columns.pkl         # Exact post-encoding training column order
├── categories.pkl              # Valid categorical values for dropdowns
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
└── .gitignore                  # Files/folders excluded from version control
```

---

## 🚀 Future Improvements

- Add more granular hyperparameter tuning (GridSearchCV / Optuna) for further error reduction.
- Expand the dataset with more brands, regions, and vehicle conditions.
- Add SHAP-based explainability to show users *why* a price was predicted.
- Support batch predictions via CSV upload.
- Add a confidence interval or price range instead of a single point estimate.

---

## 👨‍💻 Developed By

**Abdulrahman Hefnawey**
