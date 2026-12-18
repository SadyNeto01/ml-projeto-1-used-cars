# -*- coding: utf-8 -*-
"""
Projeto 1 - Regressão: previsão do preço de automóveis usados
Fase 3: modelos com preditores numéricos e categóricos

Machine Learning 2026/2027 - Grupo 5
Neste ficheiro juntámos as colunas de texto às numéricas, com os dados de treino
(used_cars_train.csv, 70 %). Usámos os mesmos 5 folds da Fase 2 para podermos
comparar os resultados diretamente.

Corremos isto no Spyder, célula a célula (Ctrl+Enter) ou o ficheiro todo (F5).
"""

# %% 0. Bibliotecas e configuração
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (OneHotEncoder, OrdinalEncoder,
                                   PolynomialFeatures, StandardScaler)

try:
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    pass

TARGET = "price"
NUM_FEATURES = ["year", "mileage", "tax", "mpg", "engineSize"]
CAT_FEATURES = ["brand", "model", "transmission", "fuelType"]
FIG_DIR = "figuras"
os.makedirs(FIG_DIR, exist_ok=True)
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 10)

df = pd.read_csv("used_cars_train.csv")
X_num = df[NUM_FEATURES]
X_all = df[NUM_FEATURES + CAT_FEATURES]
y = df[TARGET]

# Usamos os mesmos folds da Fase 2 (mesmo n_splits, shuffle e random_state)
CV = KFold(n_splits=5, shuffle=True, random_state=42)
SCORING = {"r2": "r2", "rmse": "neg_root_mean_squared_error"}
results = []


def evaluate(name, model, X, fase):
    """Avalia o modelo com a validação cruzada e guarda o R2 e o RMSE (média e desvio)."""
    cv = cross_validate(model, X, y, cv=CV, scoring=SCORING)
    r2, rmse = cv["test_r2"], -cv["test_rmse"]
    results.append({"modelo": name, "fase": fase,
                    "R2 médio": r2.mean(), "R2 desvio": r2.std(),
                    "RMSE médio": rmse.mean(), "RMSE desvio": rmse.std()})
    print(f"{name:<44} R2 = {r2.mean():.4f} ± {r2.std():.4f}   RMSE = {rmse.mean():,.0f}")


# %% 1. Referência: melhores modelos da Fase 2 (só numéricos)
ridge_num = TransformedTargetRegressor(
    regressor=Pipeline([
        ("poly", PolynomialFeatures(degree=3, include_bias=False)),
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=100)),
    ]),
    func=np.log, inverse_func=np.exp)
evaluate("Fase 2: polinomial + Ridge + log", ridge_num, X_num, "Fase 2")

hgb_params = dict(learning_rate=0.1, max_iter=300, max_leaf_nodes=63, random_state=42)
evaluate("Fase 2: HistGradientBoosting (GridSearchCV)",
         HistGradientBoostingRegressor(**hgb_params), X_num, "Fase 2")

# %% 2. Modelos lineares com One-Hot Encoding
# Com handle_unknown="ignore", uma categoria que nunca vimos no treino fica
# com zeros em vez de dar erro na previsão.
onehot = OneHotEncoder(handle_unknown="ignore")

linear_prep = ColumnTransformer([
    ("num", StandardScaler(), NUM_FEATURES),
    ("cat", onehot, CAT_FEATURES),
])
evaluate("Ridge + One-Hot",
         Pipeline([("prep", linear_prep), ("ridge", Ridge(alpha=1))]),
         X_all, "Fase 3")

evaluate("Ridge + One-Hot + log",
         TransformedTargetRegressor(
             regressor=Pipeline([("prep", linear_prep), ("ridge", Ridge(alpha=1))]),
             func=np.log, inverse_func=np.exp),
         X_all, "Fase 3")

poly_prep = ColumnTransformer([
    ("num", Pipeline([("poly", PolynomialFeatures(degree=3, include_bias=False)),
                      ("scaler", StandardScaler())]), NUM_FEATURES),
    ("cat", onehot, CAT_FEATURES),
])
evaluate("Polinomial + One-Hot + Ridge + log",
         TransformedTargetRegressor(
             regressor=Pipeline([("prep", poly_prep), ("ridge", Ridge(alpha=1))]),
             func=np.log, inverse_func=np.exp),
         X_all, "Fase 3")

# %% 3. HistGradientBoosting com categorias nativas
# O OrdinalEncoder dá um número inteiro a cada categoria e o HGB trata essas
# colunas como categóricas, sem ordem. Uma categoria desconhecida vira NaN, que
# o HGB trata como valor em falta, por isso a previsão continua a funcionar.
tree_prep = ColumnTransformer([
    ("num", "passthrough", NUM_FEATURES),
    ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                           encoded_missing_value=np.nan), CAT_FEATURES),
])
cat_idx = list(range(len(NUM_FEATURES), len(NUM_FEATURES) + len(CAT_FEATURES)))

hgb_cat = Pipeline([
    ("prep", tree_prep),
    ("hgb", HistGradientBoostingRegressor(categorical_features=cat_idx, random_state=42)),
])
grid = GridSearchCV(
    hgb_cat,
    {"hgb__learning_rate": [0.05, 0.1], "hgb__max_leaf_nodes": [31, 63],
     "hgb__max_iter": [500, 1000]},
    cv=CV, scoring="r2", n_jobs=-1)
grid.fit(X_all, y)
print("Melhor combinação:", grid.best_params_)
evaluate("HistGradientBoosting + categorias", grid.best_estimator_, X_all, "Fase 3")

best_hgb_cat = TransformedTargetRegressor(
    regressor=grid.best_estimator_, func=np.log, inverse_func=np.exp)
evaluate("HistGradientBoosting + categorias + log", best_hgb_cat, X_all, "Fase 3")

# %% 4. Comparação Fase 2 vs Fase 3 - Figura 6
res = pd.DataFrame(results).set_index("modelo")
print(res.round(4).sort_values("R2 médio", ascending=False))

order = res.sort_values("R2 médio")
colors = ["tab:gray" if f == "Fase 2" else "tab:blue" for f in order["fase"]]
fig, a = plt.subplots(figsize=(10, 5))
a.barh(order.index, order["R2 médio"], xerr=order["R2 desvio"], color=colors)
a.set(xlabel="R² médio (validação cruzada, mesmos 5 folds)", xlim=(0.7, 1))
a.set_title("Figura 6 - Fase 2 (cinzento) vs Fase 3 (azul)")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig6_fase2_vs_fase3.png", dpi=150)
plt.show()

best2 = res[res["fase"] == "Fase 2"]["R2 médio"].max()
best3 = res[res["fase"] == "Fase 3"]["R2 médio"].max()
print(f"\nMelhor R2 Fase 2 = {best2:.4f} | Fase 3 = {best3:.4f} | ganho = {best3 - best2:+.4f}")

# %% 5. Teste de robustez: categoria nunca vista
final_model = best_hgb_cat.fit(X_all, y)
novo = pd.DataFrame([{"year": 2019, "mileage": 15000, "tax": 145, "mpg": 50.0,
                      "engineSize": 2.0, "brand": "MarcaNova", "model": "ModeloNovo",
                      "transmission": "Manual", "fuelType": "Petrol"}])
print("Previsão para um carro com marca e modelo desconhecidos:",
      f"{final_model.predict(novo)[0]:,.0f} £")

# %% 6. Quanto ajuda cada categórica?
# Quanto ganha cada categórica sozinha? Usamos o HGB com categorias nativas e log(price), com os mesmos folds
def hgb_com(cats):
    partes = [("num", "passthrough", NUM_FEATURES)]
    if cats:
        partes.append(("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                             encoded_missing_value=np.nan), cats))
    hgb = HistGradientBoostingRegressor(
        categorical_features=list(range(len(NUM_FEATURES), len(NUM_FEATURES) + len(cats))) or None,
        learning_rate=0.1, max_iter=500, max_leaf_nodes=63, random_state=42)
    return TransformedTargetRegressor(
        regressor=Pipeline([("prep", ColumnTransformer(partes)), ("hgb", hgb)]),
        func=np.log, inverse_func=np.exp)


for nome, cats in [("só numéricos", [])] + [("+ " + c, [c]) for c in CAT_FEATURES] + [("+ as 4", CAT_FEATURES)]:
    cv = cross_validate(hgb_com(cats), X_all, y, cv=CV, scoring=SCORING)
    print(f"{nome:<16} R2 = {cv['test_r2'].mean():.4f}   RMSE = {-cv['test_rmse'].mean():,.0f}")

print("\nColunas geradas pelo One-Hot:", df[CAT_FEATURES].nunique().to_dict(),
      "-> total", df[CAT_FEATURES].nunique().sum())

# %% 7. Perguntas de análise da Fase 3 e respostas
# 1. Quanto sobem o R² e o RMSE ao juntar cada categórica? Qual ajuda mais?
#    Resposta: Medido na secção 7, com o mesmo HGB e log(price): só numéricos R²
#    0,882 (RMSE £3 449); + model 0,947 (£2 302); + brand 0,930 (£2 658); +
#    transmission 0,896 (£3 230); + fuelType 0,889 (£3 344); as quatro juntas
#    0,956 (£2 102). A que mais ajuda é model, seguida de brand, e a caixa e o
#    combustível acrescentam pouco. Cada modelo pertence a uma só marca, por
#    isso model já traz a informação da marca e mais alguma.
#
# 2. O ganho é maior nos modelos lineares ou no gradient boosting? Porquê?
#    Resposta: Em pontos de R², o ganho é maior nos lineares: o melhor linear
#    passa de 0,798 (Fase 2) para 0,913 com One-Hot + log (+0,115), contra
#    +0,073 no HGB (0,883 → 0,956). Só com os preditores numéricos os modelos
#    lineares não têm a informação da marca, e o boosting já apanhava parte dela
#    pelas interações entre variáveis. Mesmo assim o HGB acaba melhor (0,956
#    contra 0,915).
#
# 3. Qual o custo do One-Hot de model? Há risco de sobreajuste?
#    Resposta: As quatro categóricas geram 199 colunas (9 + 182 + 3 + 5), além
#    das 5 numéricas, e só model gera 182. Há 44 modelos com menos de 10 carros,
#    por isso as colunas deles têm pouca evidência e os modelos lineares podem
#    sobreajustar a elas. O HGB com categorias nativas usa uma só coluna por
#    variável e evita esta explosão. O desvio entre folds continua baixo (0,008
#    a 0,012), por isso não vemos sinal forte de sobreajuste.
#
# 4. Como o pipeline lida com categorias nunca vistas no treino?
#    Resposta: No One-Hot, handle_unknown="ignore" codifica-as com zeros. No
#    OrdinalEncoder, unknown_value=np.nan converte-as em NaN, que o HGB trata
#    como valor em falta. Testámos na secção 5: um carro com marca "MarcaNova" e
#    modelo "ModeloNovo" recebe previsão (£18 391) sem erro. A previsão deve ser
#    menos precisa, porque só usa as outras variáveis, mas não falha.
#
# 5. Qual a escolha final e como se compara com a melhor da Fase 2?
#    Resposta: HGB com categorias nativas + log(price), com R² = 0,956 e RMSE £2
#    102 na validação cruzada, e 0,963 (£1 804) no ficheiro de verificação. A
#    melhor da Fase 2 (HGB só numérico) tem R² = 0,883 (£3 430) e 0,879 (£3 280)
#    na verificação. O ganho é de +0,073 de R² e menos £1 328 de RMSE, porque a
#    marca e o modelo definem o segmento do carro.
