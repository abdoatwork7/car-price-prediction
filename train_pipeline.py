import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---- Load ----
df = pd.read_csv('/mnt/user-data/uploads/cars_data.csv')

# ---- Cleaning (exact reproduction of notebook cells 11-16) ----
df['Previous_Owners'] = df['Previous_Owners'].replace(' ', np.nan)
df['Previous_Owners'] = pd.to_numeric(df['Previous_Owners'], errors='coerce')
df['Previous_Owners'] = df['Previous_Owners'].fillna(df['Previous_Owners'].median())

for col in ['Brand', 'Fuel_Type', 'Transmission']:
    df[col] = df[col].fillna(df[col].mode()[0])

for col in ['Year', 'Mileage', 'Engine_Size']:
    df[col] = df[col].fillna(df[col].median())

df.dropna(subset=['Price'], inplace=True)

print("Shape after cleaning:", df.shape)
print("Nulls after cleaning:\n", df.isnull().sum())

# ---- Save categories BEFORE encoding (real unique values) ----
categories = {
    'Brand': sorted(df['Brand'].unique().tolist()),
    'Fuel_Type': sorted(df['Fuel_Type'].unique().tolist()),
    'Transmission': sorted(df['Transmission'].unique().tolist()),
}
print("Categories:", categories)
joblib.dump(categories, 'categories.pkl')

# ---- One-Hot Encoding (exact reproduction of notebook cell 37) ----
df_encoded = pd.get_dummies(
    df,
    columns=['Brand', 'Fuel_Type', 'Transmission'],
    drop_first=True,
    dtype=int
)

X = df_encoded.drop('Price', axis=1)
y = df_encoded['Price']

feature_columns = X.columns.tolist()
print("Feature columns:", feature_columns)
joblib.dump(feature_columns, 'feature_columns.pkl')

# ---- Train/Test Split (exact reproduction, random_state=42) ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---- Train GradientBoostingRegressor (exact hyperparameters from notebook) ----
gb = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)
gb.fit(X_train, y_train)

y_pred = gb.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"\n--- Retrained Gradient Boosting Performance ---")
print(f"MAE : {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2  : {r2:.4f}")

joblib.dump(gb, 'best_car_price_model.pkl')

# Save actual metrics for use in the app sidebar
metrics = {'R2': round(r2, 4), 'MAE': round(mae, 2), 'RMSE': round(rmse, 2)}
joblib.dump(metrics, 'metrics.pkl')

print("\nAll artifacts saved successfully.")
