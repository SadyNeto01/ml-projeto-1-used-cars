# Solution_1_GX.py - Fase 2 (so numericos): treina, guarda e avalia o melhor modelo.
# Melhor por CV (Proj1_1_GX.py): HistGradientBoosting. Se a tua CV escolher outro, altera `pipe`.
# IMPORTANTE: usa so classes do sklearn no pipeline guardado (classes definidas aqui,
# como OLSClosedForm, nao se conseguem carregar noutro script).
import pandas as pd
from joblib import dump
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, root_mean_squared_error

NUM = ["year", "mileage", "tax", "mpg", "engineSize"]

train = pd.read_csv("used_cars_train.csv")
X_train, y_train = train[NUM], train["price"]

pipe = HistGradientBoostingRegressor(learning_rate=0.1, max_leaf_nodes=63,
                                     max_iter=300, random_state=42)
pipe.fit(X_train, y_train)
dump(pipe, "trained_model_1_GX.joblib")

ver = pd.read_csv("used_cars_verification.csv")
y_pred = pipe.predict(ver[NUM])
print("R2   =", r2_score(ver["price"], y_pred))
print("RMSE =", root_mean_squared_error(ver["price"], y_pred))
