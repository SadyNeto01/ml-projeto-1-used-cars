# -*- coding: utf-8 -*-
"""
Projeto 1 - Fase 2: melhor solução (só preditores numéricos)

Neste ficheiro treinámos o pipeline final com used_cars_train.csv, o guardámos
em joblib e o avaliamos com used_cars_verification.csv.
O modelo é o HistGradientBoostingRegressor, com os hiperparâmetros que o
GridSearchCV escolheu em Proj1_1_G5.py (R2 médio em validação cruzada = 0,883).
"""
import os

import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline

try:
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    pass

NUM_FEATURES = ["year", "mileage", "tax", "mpg", "engineSize"]
TARGET = "price"
MODEL_FILE = "trained_model_1_G5.joblib"

# 1. Treinamos com todo o conjunto de treino
train = pd.read_csv("used_cars_train.csv")
pipe = Pipeline([
    ("hgb", HistGradientBoostingRegressor(
        learning_rate=0.1, max_iter=300, max_leaf_nodes=63, random_state=42)),
])
pipe.fit(train[NUM_FEATURES], train[TARGET])

# 2. Guardamos o pipeline já ajustado
dump(pipe, MODEL_FILE)
print("Modelo guardado em", MODEL_FILE)

# 3. Verificamos com o ficheiro de 5 %
model = load(MODEL_FILE)
test = pd.read_csv("used_cars_verification.csv")
y_pred = model.predict(test[NUM_FEATURES])
print(f"R2   (verificação) = {r2_score(test[TARGET], y_pred):.4f}")
print(f"RMSE (verificação) = {root_mean_squared_error(test[TARGET], y_pred):,.0f} £")
