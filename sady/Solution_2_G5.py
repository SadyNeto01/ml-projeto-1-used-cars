# -*- coding: utf-8 -*-
"""
Projeto 1 - Fase 3: melhor solução (preditores numéricos e categóricos)

Neste ficheiro treinámos o pipeline final com used_cars_train.csv, o guardámos
em joblib e o avaliamos com used_cars_verification.csv.
O modelo é um OrdinalEncoder (para as categorias) mais o
HistGradientBoostingRegressor com categorias nativas, e o alvo em log(price).
Os hiperparâmetros vêm de Proj1_2_G5.py (GridSearchCV; R2 médio em validação
cruzada = 0,956). Categorias que nunca vimos no treino viram NaN e o modelo
trata-as como valores em falta.
"""
import os

import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

try:
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    pass

NUM_FEATURES = ["year", "mileage", "tax", "mpg", "engineSize"]
CAT_FEATURES = ["brand", "model", "transmission", "fuelType"]
TARGET = "price"
MODEL_FILE = "trained_model_2_G5.joblib"

# 1. Montamos o pipeline: pré-processamento + modelo, com o alvo em escala logarítmica
prep = ColumnTransformer([
    ("num", "passthrough", NUM_FEATURES),
    ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                           encoded_missing_value=np.nan), CAT_FEATURES),
])
cat_idx = list(range(len(NUM_FEATURES), len(NUM_FEATURES) + len(CAT_FEATURES)))
pipe = TransformedTargetRegressor(
    regressor=Pipeline([
        ("prep", prep),
        ("hgb", HistGradientBoostingRegressor(
            categorical_features=cat_idx, learning_rate=0.1, max_iter=500,
            max_leaf_nodes=63, random_state=42)),
    ]),
    func=np.log, inverse_func=np.exp)

train = pd.read_csv("used_cars_train.csv")
pipe.fit(train[NUM_FEATURES + CAT_FEATURES], train[TARGET])

# 2. Guardamos o pipeline já ajustado
dump(pipe, MODEL_FILE)
print("Modelo guardado em", MODEL_FILE)

# 3. Verificamos com o ficheiro de 5 %
model = load(MODEL_FILE)
test = pd.read_csv("used_cars_verification.csv")
y_pred = model.predict(test[NUM_FEATURES + CAT_FEATURES])
print(f"R2   (verificação) = {r2_score(test[TARGET], y_pred):.4f}")
print(f"RMSE (verificação) = {root_mean_squared_error(test[TARGET], y_pred):,.0f} £")
