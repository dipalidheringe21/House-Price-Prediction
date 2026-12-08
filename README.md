# House Price Prediction Using Regression

## Project Overview

This project predicts median house values using the California Housing dataset. It compares two regression algorithms: Linear Regression and Random Forest Regression.

## Dataset

- **Dataset:** California Housing
- **Total records:** 20,640
- **Features:** 8
- **Target:** Median house value
- **Missing values:** 0

The target is measured in units of $100,000.

## Data Preparation

- Separated input features and target values.
- Split the dataset into 80% training data and 20% testing data.
- Used `random_state=42` for reproducibility.
- Applied median imputation through the model pipelines.

## Models

1. Linear Regression
2. Random Forest Regressor (`n_estimators=50`, `max_depth=8`, `random_state=42`)

## Model Evaluation

| Model                   |     RMSE | R² Score |
| ----------------------- | -------: | -------: |
| Linear Regression       | 0.745581 | 0.575788 |
| Random Forest Regressor | 0.584975 | 0.738864 |

## Results and Findings

Random Forest Regressor performed better because it achieved a lower RMSE and a higher R² score.

- **Best model:** Random Forest Regressor
- **Test RMSE:** 0.584975
- **Approximate RMSE in dollars:** $58,500
- **Test R² score:** 0.738864

## Visualization

The executed Jupyter notebook includes an actual-versus-predicted plot for the model with the lower RMSE.

## Limitation

The dataset contains historical district-level measurements, which may not represent current housing market conditions.

## Project Files

- `main.py` — Python source code
- `House_Price_Prediction.ipynb` — Executed notebook with outputs
- `README.md` — Project documentation
- `requirements.txt` — Required Python packages

## How to Run

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the Python program:

```bash
python main.py
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook
