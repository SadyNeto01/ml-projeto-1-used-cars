# -*- coding: utf-8 -*-
"""
MACHINE LEARNING 2026/2027 - PROJ1: REGRESSION
Fase 3: preditores NUMERICOS + CATEGORICOS e comparacao com a Fase 2.

Usa EXATAMENTE os mesmos folds da Fase 2 (KFold 5, shuffle, random_state=42).
Executar na pasta do projeto:  python Proj1_2_GX.py
"""

# %% [markdown]
# # PROJ1 - Fase 3 (numericos + categoricos)
# Grupo GX - nomes e numeros dos membros: TODO

# %% Imports
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
NUM = ["year", "mileage", "tax", "mpg", "engineSize"]
CAT_LOW = ["brand", "transmission", "fuelType"]     # poucas categorias
CAT_ALL = CAT_LOW + ["model"]                       # 'model' tem ~180 categorias

train = pd.read_csv("used_cars_train.csv")
y = train["price"]
folds = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)   # igual a Fase 2

# %% Construcao dos pipelines


def make_ohe():
    # categorias nunca vistas no treino -> 'infrequent' (ou zeros): nao rebenta
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                         sparse_output=False)


def build(kind, cats):
    """kind: ridge | poly2 | hgb.  cats: lista de categoricas ([] = Fase 2)."""
    if kind == "poly2":
        num_tf = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False))
    else:
        num_tf = StandardScaler()
    parts = [("num", num_tf, NUM)]
    if cats:
        parts.append(("cat", make_ohe(), cats))
    prep = ColumnTransformer(parts)          # scaler + encoder aprendem so no treino
    reg = (HistGradientBoostingRegressor(learning_rate=0.1, max_leaf_nodes=63,
                                         max_iter=300, random_state=RANDOM_STATE)
           if kind == "hgb" else Ridge(alpha=10))
    pipe = make_pipeline(prep, reg)
    # alvo em log (price tem cauda longa); a predicao volta a ser em libras
    return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp)


# %% Avaliacao: 3 modelos x 3 conjuntos de preditores
rows = []
for kind in ("ridge", "poly2", "hgb"):
    for label, cats in (("so numericos (Fase 2)", []),
                        ("+ brand, transmission, fuelType", CAT_LOW),
                        ("+ tambem model", CAT_ALL)):
        s = cross_validate(build(kind, cats), train[NUM + CAT_ALL], y, cv=folds,
                           scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error"})
        rows.append(dict(modelo=kind, preditores=label,
                         R2_mean=np.mean(s["test_r2"]), R2_std=np.std(s["test_r2"]),
                         RMSE_mean=-np.mean(s["test_rmse"]), RMSE_std=np.std(s["test_rmse"])))
        print(rows[-1])

results = pd.DataFrame(rows).sort_values("R2_mean", ascending=False)
print(results.round(4).to_string(index=False))
print("\nMELHOR:", results.iloc[0][["modelo", "preditores"]].tolist())

# %% [markdown]
# ### Interpretacao (TODO)
# - Quanto sobe o R2/RMSE ao juntar cada categorica? Qual ajuda mais (brand? model?)
# - O ganho e maior nos lineares ou no gradient boosting? Porque?
# - Custo: quantas colunas gera o one-hot de `model`? Risco de overfitting/variancia entre folds?
# - Como o pipeline lida com categorias novas (handle_unknown)? Testa com um modelo inventado.
# - Qual a escolha final e porque? Compara com o melhor da Fase 2.
