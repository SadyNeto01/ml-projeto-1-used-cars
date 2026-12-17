# Solution_2_GX.py - Fase 3 (numericos + categoricos): treina, guarda e avalia o melhor pipeline.
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["year", "mileage", "tax", "mpg", "engineSize"]
CAT = ["brand", "transmission", "fuelType", "model"]

train = pd.read_csv("used_cars_train.csv")
X_train, y_train = train[NUM + CAT], train["price"]

prep = ColumnTransformer([
    ("num", StandardScaler(), NUM),
    # categorias novas no teste nao rebentam (vao para 'infrequent' ou zeros)
    ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                          sparse_output=False), CAT),
])
hgb = HistGradientBoostingRegressor(learning_rate=0.1, max_leaf_nodes=63,
                                    max_iter=300, random_state=42)
pipe = TransformedTargetRegressor(regressor=make_pipeline(prep, hgb),
                                  func=np.log, inverse_func=np.exp)
pipe.fit(X_train, y_train)
dump(pipe, "trained_model_2_GX.joblib")

ver = pd.read_csv("used_cars_verification.csv")
y_pred = pipe.predict(ver[NUM + CAT])
print("R2   =", r2_score(ver["price"], y_pred))
print("RMSE =", root_mean_squared_error(ver["price"], y_pred))
