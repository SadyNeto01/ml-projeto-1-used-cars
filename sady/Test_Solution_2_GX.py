# TESTING SOLUTION

from joblib import load
import pandas as pd
from sklearn.metrics import r2_score

modeljob_test = load("trained_model_2_GX.joblib")

test = pd.read_csv("used_cars_verification.csv")

X_test = test[["year", "mileage", "tax", "mpg", "engineSize",
               "brand", "transmission", "fuelType", "model"]]  # Select the predictors expected by your saved pipeline.
y_test = test["price"]  # Extract the target variable: price.

y_pred = modeljob_test.predict(X_test)

print("Final score =", r2_score(y_test, y_pred))
