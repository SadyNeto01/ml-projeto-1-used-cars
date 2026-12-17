# -*- coding: utf-8 -*-
"""
MACHINE LEARNING 2026/2027 - PROJ1: REGRESSION
Fases 1 e 2: EDA + regressao com preditores NUMERICOS apenas.

Ficheiro de esqueleto. Tudo o que esta marcado com TODO e para escreveres tu.
Executar na pasta do projeto:  python Proj1_1_GX.py
(Renomeia GX para o numero do teu grupo, ex.: Proj1_1_G3.py)
"""

# %% [markdown]
# # PROJ1 - Fases 1 e 2 (preditores numericos)
# Grupo GX - nomes e numeros dos membros: TODO

# %% Imports
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore")          # GD sem escalar gera overflows de proposito
RANDOM_STATE = 42
NUM = ["year", "mileage", "tax", "mpg", "engineSize"]   # preditores numericos
CAT = ["brand", "model", "transmission", "fuelType"]    # so usados na Fase 3

# %% [markdown]
# ## Fase 1 - Analise exploratoria (EDA)
# Usa SO o ficheiro de treino.

# %% Carregar dados
train = pd.read_csv("used_cars_train.csv")
print(train.shape)
print(train.head())
print(train.dtypes)
print("Valores em falta:\n", train.isna().sum())

# %% Estatisticas descritivas
print(train[NUM + ["price"]].describe().T.to_string())
for c in CAT:
    print(f"\n{c}: {train[c].nunique()} categorias")
    print(train[c].value_counts().head(10).to_string())

# %% Distribuicao do alvo (price)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(train["price"], bins=80)
ax[0].set_title("price (assimetrico, cauda longa)")
ax[1].hist(np.log(train["price"]), bins=80)
ax[1].set_title("log(price) (mais simetrico)")
plt.show()

# %% Distribuicao dos preditores numericos
train[NUM].hist(bins=50, figsize=(11, 6))
plt.tight_layout()
plt.show()

# %% Preditor vs alvo
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, c in zip(axes.ravel(), NUM):
    ax.scatter(train[c], train["price"], s=2, alpha=0.3)
    ax.set_xlabel(c)
    ax.set_ylabel("price")
axes.ravel()[-1].axis("off")
plt.tight_layout()
plt.show()

# %% Correlacoes
corr = train[NUM + ["price"]].corr()
print(corr.round(2).to_string())
plt.figure(figsize=(6, 5))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.xticks(range(len(corr)), corr.columns, rotation=45)
plt.yticks(range(len(corr)), corr.columns)
plt.colorbar()
plt.title("Correlacao (Pearson)")
plt.show()

# %% Outliers (regra do IQR, como no teu Teste 1)
for c in NUM + ["price"]:
    q1, q3 = train[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    n = ((train[c] < q1 - 1.5 * iqr) | (train[c] > q3 + 1.5 * iqr)).sum()
    print(f"{c}: {n} outliers ({100 * n / len(train):.1f}%)")

# %% Categoricas vs alvo (motiva a Fase 3)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, c in zip(axes, ["brand", "transmission", "fuelType"]):
    train.boxplot(column="price", by=c, ax=ax, rot=45)
    ax.set_title(c)
plt.suptitle("")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Interpretacao da EDA (TODO - escreve por palavras tuas)
# - Que forma tem `price`? Isto sugere transformar o alvo?
# - Que preditores tem relacao mais forte com `price`? Linear ou curva?
# - Ha preditores correlacionados entre si (multicolinearidade)?
# - Ha valores suspeitos (ex.: mpg = 470, engineSize = 0)? Mantemos ou tratamos?
# - Que categoricas parecem influenciar o preco?

# %% [markdown]
# ## Fase 2 - Validacao cruzada com os mesmos folds para TODOS os modelos

# %% Dados e folds partilhados
X = train[NUM]
y = train["price"]
folds = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows = []


def evaluate(name, model):
    """CV com os folds partilhados. O scaler vive dentro do pipeline, logo e
    ajustado so no treino de cada fold (sem fuga de dados)."""
    s = cross_validate(model, X, y, cv=folds, error_score=np.nan,
                       scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error"})
    rows.append(dict(model=name,
                     R2_mean=np.mean(s["test_r2"]), R2_std=np.std(s["test_r2"]),
                     RMSE_mean=-np.mean(s["test_rmse"]), RMSE_std=np.std(s["test_rmse"])))
    print(pd.DataFrame(rows[-1:]).to_string(index=False, header=False))


# %% Implementacoes proprias (compativeis com sklearn para entrarem em Pipeline)
class OLSClosedForm(BaseEstimator, RegressorMixin):
    """theta = (X^T X)^-1 X^T y  (equacao normal, como na FP04)."""

    def fit(self, X, y):
        Xb = np.c_[np.ones(len(X)), np.asarray(X, float)]
        self.theta_ = np.linalg.solve(Xb.T @ Xb, Xb.T @ np.asarray(y, float))
        return self

    def predict(self, X):
        return np.c_[np.ones(len(X)), np.asarray(X, float)] @ self.theta_


class BatchGD(BaseEstimator, RegressorMixin):
    """Batch Gradient Descent para MSE (como na FP05A)."""

    def __init__(self, lr=0.1, n_iter=2000):
        self.lr = lr
        self.n_iter = n_iter

    def fit(self, X, y):
        Xb = np.c_[np.ones(len(X)), np.asarray(X, float)]
        y = np.asarray(y, float)
        m = len(Xb)
        theta = np.zeros(Xb.shape[1])
        for _ in range(self.n_iter):
            grad = (2 / m) * Xb.T @ (Xb @ theta - y)   # gradiente do MSE
            theta = theta - self.lr * grad
        self.theta_ = theta
        return self

    def predict(self, X):
        return np.c_[np.ones(len(X)), np.asarray(X, float)] @ self.theta_


# %% 2.1 Baselines: OLS
evaluate("OLS fechada (propria)", OLSClosedForm())
evaluate("OLS sklearn LinearRegression", LinearRegression())

# %% 2.2 Gradient Descent SEM e COM standardizacao
evaluate("GD sem scaling, lr=0.1 (diverge)", BatchGD(lr=0.1))
evaluate("GD sem scaling, lr=1e-10 (lento)", BatchGD(lr=1e-10))
evaluate("GD com StandardScaler, lr=0.1", make_pipeline(StandardScaler(), BatchGD(lr=0.1)))

# %% 2.3 Regressao polinomial (sem regularizacao)
for d in (2, 3):
    evaluate(f"Poly grau {d} + OLS",
             make_pipeline(StandardScaler(), PolynomialFeatures(d, include_bias=False),
                           LinearRegression()))

# %% 2.4 Regularizacao + hiperparametros (Ridge/Lasso x grau x alpha)
pipe = make_pipeline(StandardScaler(), PolynomialFeatures(include_bias=False), Ridge())
grid = [
    {"polynomialfeatures__degree": [1, 2, 3, 4],
     "ridge": [Ridge()], "ridge__alpha": [0.01, 0.1, 1, 10, 100, 1000]},
    {"polynomialfeatures__degree": [1, 2],
     "ridge": [Lasso(max_iter=20000)], "ridge__alpha": [0.1, 1, 10, 100]},
]
gs = GridSearchCV(pipe, grid, cv=folds, scoring="r2", n_jobs=-1)
gs.fit(X, y)
print("Melhor (Ridge/Lasso + Poly):", gs.best_params_, "R2 CV =", round(gs.best_score_, 4))
poly_reg_best = gs.best_estimator_
# NOTA: escolher hiperparametros e reportar o score nos mesmos folds e ligeiramente
# otimista. Discute isto (CV aninhada seria o rigor maximo).
evaluate("Poly + Ridge/Lasso (GridSearch)", poly_reg_best)

# %% 2.5 Alvo em log: price tem cauda longa
log_poly = TransformedTargetRegressor(regressor=poly_reg_best,
                                      func=np.log, inverse_func=np.exp)
evaluate("Poly + Ridge/Lasso, alvo log", log_poly)

# %% 2.6 Tecnica fora das aulas: Gradient Boosting (nao precisa de scaling)
gs_hgb = GridSearchCV(
    HistGradientBoostingRegressor(max_iter=300, random_state=RANDOM_STATE),
    {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31, 63]},
    cv=folds, scoring="r2", n_jobs=-1).fit(X, y)
print("Melhor HGB:", gs_hgb.best_params_)
hgb_best = gs_hgb.best_estimator_
evaluate("HistGradientBoosting (GridSearch)", hgb_best)

# %% Tabela final e escolha do melhor modelo (por CV)
results = pd.DataFrame(rows).sort_values("R2_mean", ascending=False)
print(results.round(4).to_string(index=False))
print("\nMELHOR:", results.iloc[0]["model"])

# %% [markdown]
# ### Interpretacao (TODO)
# - OLS propria == sklearn? Porque?
# - Porque o GD sem scaling falha e com scaling bate a OLS? (escalas: mileage ~1e4, engineSize ~1)
# - O scaling muda R2 da OLS? E dos modelos regularizados?
# - A regressao polinomial ajuda? A partir de que grau comeca overfitting? O Ridge ajuda?
# - O log do alvo ajuda? Porque?
# - O modelo fora das aulas ganha? Porque (nao linearidades, interacoes)?
# - Limitacao: so numericos. O que falta? (-> Fase 3)

# %% [BONUS 5%] Optuna (opcional: pip install optuna)
try:
    import optuna
except ImportError:
    optuna = None
    print("optuna nao instalado: salta o bonus")

if optuna is not None:
    from sklearn.model_selection import cross_val_score
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        model = HistGradientBoostingRegressor(
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 8, 128),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 5, 100),
            l2_regularization=trial.suggest_float("l2", 1e-6, 10, log=True),
            max_iter=300, random_state=RANDOM_STATE)
        return cross_val_score(model, X, y, cv=folds, scoring="r2").mean()

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=30)
    baseline = cross_val_score(HistGradientBoostingRegressor(random_state=RANDOM_STATE),
                               X, y, cv=folds, scoring="r2").mean()
    print("Baseline HGB default R2:", round(baseline, 4))
    print("Optuna melhor R2:", round(study.best_value, 4), study.best_params)
