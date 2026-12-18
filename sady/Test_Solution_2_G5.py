# TESTING SOLUTION
from joblib import load
import pandas as pd
from sklearn.metrics import r2_score

modeljob_test = load("trained_model_2_G5.joblib")
test = pd.read_csv("used_cars_verification.csv")

X_test = test[["year", "mileage", "tax", "mpg", "engineSize",
               "brand", "model", "transmission", "fuelType"]]  # Selecionar os preditores esperados pelo pipeline guardado.
y_test = test["price"]  # Extrair a variável-alvo: price.

y_pred = modeljob_test.predict(X_test)
print("Final score =", r2_score(y_test, y_pred))
