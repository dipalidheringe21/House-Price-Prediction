
# HOUSE PRICE PREDICTION USING REGRESSION

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

import warnings
warnings.filterwarnings("ignore")


# 1. LOAD DATASET

print("\n========== DATASET LOADING ==========")

try:
    data = fetch_california_housing(as_frame=True)
    df = data.frame
    dataset_name = "California Housing"

except Exception as e:
    print("California dataset unavailable:", e)
    from sklearn.datasets import load_diabetes

    data = load_diabetes(as_frame=True)
    df = data.frame
    dataset_name = "Diabetes (Alternate Dataset)"


print("Dataset:", dataset_name)
print("Dataset Shape:", df.shape)

# 2. SEPARATE FEATURES AND TARGET

X = data.data
y = data.target

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# 3. TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\n========== DATA SPLITTING ==========")
print("Training Rows:", len(X_train))
print("Testing Rows:", len(X_test))

# 4. LINEAR REGRESSION

print("\n========== LINEAR REGRESSION ==========")

linear_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", LinearRegression())
])

linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

linear_rmse = np.sqrt(
    mean_squared_error(y_test, linear_predictions)
)

linear_r2 = r2_score(y_test, linear_predictions)

print("RMSE:", round(linear_rmse, 4))
print("R2 Score:", round(linear_r2, 4))

# 5. RANDOM FOREST REGRESSION

print("\n========== RANDOM FOREST REGRESSION ==========")

rf_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestRegressor(
        n_estimators=50,
        max_depth=8,
        random_state=42
    ))
])

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

rf_rmse = np.sqrt(
    mean_squared_error(y_test, rf_predictions)
)

rf_r2 = r2_score(y_test, rf_predictions)

print("RMSE:", round(rf_rmse, 4))
print("R2 Score:", round(rf_r2, 4))

# 6. MODEL COMPARISON

results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Random Forest Regressor"
    ],
    "RMSE": [
        linear_rmse,
        rf_rmse
    ],
    "R2 Score": [
        linear_r2,
        rf_r2
    ]
})

print("\n========== MODEL COMPARISON ==========")
print(results.to_string(index=False))

if linear_rmse <= rf_rmse:
    best_name = "Linear Regression"
    best_predictions = linear_predictions
else:
    best_name = "Random Forest Regressor"
    best_predictions = rf_predictions

print("\nBest Model Based on RMSE:", best_name)

# 7. ACTUAL VS PREDICTED GRAPH

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    best_predictions,
    alpha=0.5
)

min_value = min(y_test.min(), best_predictions.min())
max_value = max(y_test.max(), best_predictions.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--"
)

plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")

plt.title("Actual vs Predicted - " + best_name)

plt.tight_layout()

plt.savefig("actual_vs_predicted.png", dpi=150)

plt.show()

# 8. FINAL FINDINGS

print("\n========== FINAL FINDINGS ==========")

print("Dataset:", dataset_name)
print("Best Model:", best_name)

if dataset_name == "California Housing":
    print("Target: Median house value")
    print("RMSE unit: $100,000")
    print("RMSE in dollars:", round(
        linear_rmse if best_name == "Linear Regression" else rf_rmse,
        4
    ) * 100000)
else:
    print("Target: Disease progression")
    print("This alternate dataset does NOT predict house prices.")

print(
    "\nLimitation: Historical district-level data may not "
    "represent current housing market conditions."
)

print("\nPROJECT EXECUTION COMPLETED!")
