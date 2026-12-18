# -*- coding: utf-8 -*-
"""
Projeto 1 - Regressão: previsão do preço de automóveis usados
Fases 1 e 2: análise exploratória e modelos só com preditores numéricos

Machine Learning 2026/2027 - Grupo 5
Neste ficheiro olhámos para os dados de treino (used_cars_train.csv, 70 %) e
comparámos vários modelos usando só as colunas numéricas.

Corremos isto no Spyder, célula a célula (Ctrl+Enter) ou o ficheiro todo (F5).
As figuras ficam guardadas na pasta "figuras/".
"""

# %% 0. Bibliotecas e configuração
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as sp
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge, SGDRegressor
from sklearn.model_selection import (GridSearchCV, KFold, cross_val_score,
                                     cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# Mudamos para a pasta deste script, que é onde estão os ficheiros CSV
try:
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
except NameError:  # num notebook não existe __file__, por isso não fazemos nada
    pass


TRAIN_FILE = "used_cars_train.csv"
TARGET = "price"
FIG_DIR = "figuras"

os.makedirs(FIG_DIR, exist_ok=True)
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)

# %% 1. Carregamento e estrutura dos dados
df = pd.read_csv(TRAIN_FILE)

num_cols = [c for c in df.select_dtypes(include="number").columns if c != TARGET]
cat_cols = df.select_dtypes(exclude="number").columns.tolist()

print(f"Dimensão: {df.shape[0]} linhas x {df.shape[1]} colunas\n")
print(df.head(), "\n")
df.info()
print("\nPreditores numéricos  :", num_cols)
print("Preditores categóricos:", cat_cols)

# %% 2. Estatísticas descritivas
def mad(x):
    """Desvio médio absoluto: a média das distâncias de cada valor à média."""
    return np.mean(np.abs(x - np.mean(x)))


rows = []
for col in num_cols + [TARGET]:
    x = df[col].to_numpy()
    q1, q3 = np.percentile(x, [25, 75])
    rows.append({
        "variável": col,
        "média": np.mean(x),
        "mediana": np.median(x),
        "desvio padrão": np.std(x, ddof=1),
        "mín": x.min(),
        "máx": x.max(),
        "IQR": q3 - q1,
        "MAD": mad(x),
        "assimetria": sp.skew(x),
    })

stats = pd.DataFrame(rows).set_index("variável").round(2)
print(stats, "\n")
print(df[cat_cols].describe().T)

# %% 3. Variável-alvo - Figura 1
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist(df[TARGET], bins=60, edgecolor="black")
ax[0].set(title="Preço", xlabel="Preço (£)", ylabel="Nº de carros")
ax[1].hist(np.log(df[TARGET]), bins=60, edgecolor="black", color="tab:orange")
ax[1].set(title="log(Preço)", xlabel="log(Preço)")
fig.suptitle("Figura 1 - Distribuição da variável-alvo")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig1_preco.png", dpi=150)
plt.show()

print(f"Assimetria: preço = {sp.skew(df[TARGET]):.2f} | "
      f"log(preço) = {sp.skew(np.log(df[TARGET])):.2f}")

# %% 4. Outliers - regra do IQR
rows = []
for col in num_cols + [TARGET]:
    q1, q3 = np.percentile(df[col], [25, 75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((df[col] < low) | (df[col] > high)).sum())
    rows.append({
        "variável": col,
        "limite inf.": low,
        "limite sup.": high,
        "nº outliers": n_out,
        "%": 100 * n_out / len(df),
    })

print(pd.DataFrame(rows).set_index("variável").round(2))

# %% 5. Relação com o preço - Figuras 2 e 3
# Usámos só uma amostra de 5 000 carros para o gráfico ficar legível.
# As correlações foram calculadas com todos os dados.
sample = df.sample(5000, random_state=42)

fig, ax = plt.subplots(1, len(num_cols), figsize=(18, 3.8), sharey=True)
for a, col in zip(ax, num_cols):
    r = df[col].corr(df[TARGET])
    a.scatter(sample[col], sample[TARGET], s=4, alpha=0.3)
    a.set(title=f"{col}  (r = {r:.2f})", xlabel=col)
ax[0].set_ylabel("Preço (£)")
fig.suptitle("Figura 2 - Preditores numéricos vs preço")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig2_dispersao.png", dpi=150)
plt.show()

corr = df[num_cols + [TARGET]].corr()
n = len(corr)
fig, a = plt.subplots(figsize=(7, 6))
im = a.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
fig.colorbar(im, ax=a)
a.set_xticks(range(n))
a.set_xticklabels(corr.columns, rotation=45, ha="right")
a.set_yticks(range(n))
a.set_yticklabels(corr.columns)
for i in range(n):
    for j in range(n):
        a.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
a.set_title("Figura 3 - Matriz de correlação (Pearson)")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig3_correlacao.png", dpi=150)
plt.show()

print(corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).round(2))

# %% 6. Preditores categóricos - Figura 4
for col in cat_cols:
    print(f"{col}: {df[col].nunique()} categorias")
print()

for col in ["brand", "transmission", "fuelType"]:
    summary = df.groupby(col)[TARGET].agg(["count", "median"])
    print(summary.sort_values("median", ascending=False), "\n")

order = df.groupby("brand")[TARGET].median().sort_values(ascending=False).index
fig, a = plt.subplots(figsize=(10, 4.5))
a.boxplot([df.loc[df["brand"] == b, TARGET] for b in order], showfliers=False)
a.set_xticks(range(1, len(order) + 1))
a.set_xticklabels(order, rotation=45, ha="right")
a.set(title="Figura 4 - Preço por marca", ylabel="Preço (£)")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig4_marca.png", dpi=150)
plt.show()

print("Modelos com menos de 10 carros:", int((df["model"].value_counts() < 10).sum()))

# %% 7. Perguntas de análise da Fase 1 e respostas
# 1. Que forma tem price? Sugere transformar o alvo?
#    Resposta: A distribuição é assimétrica à direita (assimetria 2,57; média
#    £16 783 > mediana £14 460), com cauda longa até £159 999. Com log(price) a
#    assimetria passa a −0,07 (Figura 1), por isso achamos que vale a pena
#    treinar com o alvo em log (testámos na Fase 2).
#
# 2. Que preditores têm a relação mais forte com price? É linear ou em curva?
#    Resposta: Os mais fortes são engineSize (+0,65), year (+0,49), mileage
#    (−0,41), mpg (−0,34) e tax (+0,30). O preço cresce em curva com o ano
#    (Figuras 2 e 3), o que sugere regressão polinomial.
#
# 3. Há preditores correlacionados entre si (multicolinearidade)?
#    Resposta: Sim. year e mileage têm correlação −0,75 (carros mais novos têm
#    menos quilómetros). Com duas colunas quase redundantes os coeficientes
#    ficam instáveis, por isso vamos testar regularização (Ridge/Lasso).
#
# 4. Há valores suspeitos (mpg = 470, engineSize = 0)? Mantemos ou tratamos?
#    Resposta: mpg chega a 470,8 (assimetria 4,59) e há um engineSize = 0, mas
#    correspondem a carros reais (híbridos/elétricos), e a regra do IQR marca
#    outliers em todos os preditores. tax tem 29,5 % de outliers só porque 48 %
#    dos carros pagam exatamente £145. Mantivemos tudo, porque o conjunto já foi
#    limpo e os extremos são carros verdadeiros (topo de gama, muitos
#    quilómetros).
#
# 5. Que categóricas parecem influenciar o preço?
#    Resposta: Todas as que testámos na Figura 4. Na marca, a mediana é £21 999
#    na Mercedes-Benz e £9 995 na Vauxhall (~2,2×). Na caixa, Semi-Auto £22 046,
#    Automatic £19 191 e Manual £11 000. No combustível, Petrol £11 999, Diesel
#    £16 999 e Hybrid £17 698 (Electric tem só 3 carros e Other 90). model tem
#    182 categorias, 44 delas com menos de 10 carros.
#
# 6. As escalas dos preditores são comparáveis?
#    Resposta: Não. mileage chega a 323 000 e engineSize varia entre 0 e 6. Por
#    isso é preciso standardizar, para o gradiente descendente e para a
#    regularização, e o pré-processamento fica dentro do Pipeline para ser
#    ajustado só na parte de treino de cada fold.

# %% 8. Fase 2 - Dados, validação cruzada e função de avaliação
NUM_FEATURES = ["year", "mileage", "tax", "mpg", "engineSize"]
X = df[NUM_FEATURES]
y = df[TARGET]

# Todos os modelos usam os mesmos 5 folds, para a comparação ser justa
CV = KFold(n_splits=5, shuffle=True, random_state=42)
SCORING = {"r2": "r2", "rmse": "neg_root_mean_squared_error"}
results = []


def evaluate(name, model):
    """Avalia o modelo com a validação cruzada e guarda o R2 e o RMSE (média e desvio)."""
    cv = cross_validate(model, X, y, cv=CV, scoring=SCORING, error_score=np.nan)
    r2, rmse = cv["test_r2"], -cv["test_rmse"]
    results.append({"modelo": name,
                    "R2 médio": np.mean(r2), "R2 desvio": np.std(r2),
                    "RMSE médio": np.mean(rmse), "RMSE desvio": np.std(rmse)})
    if not np.isfinite(np.mean(r2)) or np.mean(r2) < -1:
        print(f"{name:<42} divergiu (R2 = {np.mean(r2):.2e})")
    else:
        print(f"{name:<42} R2 = {np.mean(r2):.4f} ± {np.std(r2):.4f}   "
              f"RMSE = {np.mean(rmse):,.0f}")


# %% 9. OLS em forma fechada (equação normal)
class OLSClosedForm(BaseEstimator, RegressorMixin):
    """Regressão linear pela equação normal: (Xb^T Xb) theta = Xb^T y, com Xb = [1, X].

    Usámos np.linalg.solve para resolver o sistema sem calcular a inversa, o que
    é mais estável (como year ronda 2000 e mileage 10^5, a matriz Xb^T Xb fica
    mal condicionada).
    """

    def fit(self, X, y):
        Xb = np.c_[np.ones(len(X)), np.asarray(X, dtype=float)]
        self.theta_ = np.linalg.solve(Xb.T @ Xb, Xb.T @ np.asarray(y, dtype=float))
        return self

    def predict(self, X):
        Xb = np.c_[np.ones(len(X)), np.asarray(X, dtype=float)]
        return Xb @ self.theta_


evaluate("OLS forma fechada", OLSClosedForm())
evaluate("OLS scikit-learn (verificação)", LinearRegression())

theta = OLSClosedForm().fit(X, y).theta_
print("\nCoeficientes (theta):")
print(pd.Series(theta, index=["intercepto"] + NUM_FEATURES).round(3))

# %% 10. Gradiente descendente sem standardização
gd_raw = SGDRegressor(max_iter=1000, tol=1e-3, eta0=0.01, random_state=42)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # já esperávamos overflow, porque o método diverge
    evaluate("GD sem standardização", gd_raw)

# %% 11. Gradiente descendente com standardização
gd_std = Pipeline([
    ("scaler", StandardScaler()),
    ("gd", SGDRegressor(max_iter=1000, tol=1e-3, eta0=0.01, random_state=42)),
])
evaluate("GD com standardização", gd_std)

# %% 12. Regressão polinomial
for degree in (2, 3, 4):
    poly = Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("scaler", StandardScaler()),
        ("ols", LinearRegression()),
    ])
    evaluate(f"Polinomial grau {degree}", poly)

# %% 13. Regularização Ridge e Lasso (GridSearchCV com os mesmos folds)
poly_reg = Pipeline([
    ("poly", PolynomialFeatures(include_bias=False)),
    ("scaler", StandardScaler()),
    ("reg", Ridge()),
])
param_grid = [
    {"poly__degree": [2, 3], "reg": [Ridge()], "reg__alpha": [0.1, 1, 10, 100]},
    {"poly__degree": [2, 3], "reg": [Lasso(max_iter=20000)], "reg__alpha": [1, 10, 100]},
]
grid_reg = GridSearchCV(poly_reg, param_grid, cv=CV, scoring="r2", n_jobs=-1)
grid_reg.fit(X, y)
print("Melhor combinação:", grid_reg.best_params_)

best_reg = grid_reg.best_estimator_
evaluate("Polinomial + regularização (melhor)", best_reg)

# %% 14. Variável-alvo em log (conclusão da EDA)
log_reg = TransformedTargetRegressor(regressor=best_reg, func=np.log, inverse_func=np.exp)
evaluate("Polinomial + regularização + log(price)", log_reg)

# %% 15. Técnica extra: Histogram Gradient Boosting
evaluate("HistGradientBoosting (base)", HistGradientBoostingRegressor(random_state=42))

grid_hgb = GridSearchCV(
    HistGradientBoostingRegressor(random_state=42),
    {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [31, 63], "max_iter": [300, 600]},
    cv=CV, scoring="r2", n_jobs=-1,
)
grid_hgb.fit(X, y)
print("Melhor combinação:", grid_hgb.best_params_)
evaluate("HistGradientBoosting (GridSearchCV)", grid_hgb.best_estimator_)

# %% 16. Comparação dos modelos - Figura 5
res = pd.DataFrame(results).set_index("modelo")
res = res[res["R2 médio"] > -1]  # tiramos o GD sem standardização, porque divergiu
print(res.round(4).sort_values("R2 médio", ascending=False))

order = res.sort_values("R2 médio")
fig, a = plt.subplots(figsize=(10, 6))
a.barh(order.index, order["R2 médio"], xerr=order["R2 desvio"], color="tab:blue")
a.set(xlabel="R² médio (validação cruzada, 5 folds)", xlim=(0.6, 1))
a.set_title("Figura 5 - Comparação dos modelos (só preditores numéricos)")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig5_modelos_fase2.png", dpi=150)
plt.show()

# %% 17. Perguntas de análise da Fase 2 e respostas
# 1. A OLS própria dá o mesmo que o LinearRegression? Porquê?
#    Resposta: Sim, R² = 0,7180 e RMSE = £5 326 nos dois. Ambos resolvem o mesmo
#    problema de mínimos quadrados, que tem solução única. A nossa implementação
#    usa np.linalg.solve na equação normal em vez de inverter a matriz, o que é
#    mais estável.
#
# 2. Porque o gradiente descendente sem standardização falha e com standardização iguala a OLS?
#    Resposta: Sem standardização, mileage (até 323 000) domina o gradiente e o
#    passo é grande demais para as outras variáveis, por isso o erro explode (R²
#    = −1,24e+27). Com o StandardScaler todas as colunas têm a mesma escala, o
#    mesmo passo serve a todas e o método converge para a solução da OLS (R² =
#    0,717, contra 0,718, porque o método iterativo pára pouco antes do ótimo
#    exato).
#
# 3. O scaling muda o R² da OLS? E dos modelos regularizados?
#    Resposta: Na OLS não muda: a solução exata é a mesma e só os coeficientes
#    ficam noutra escala. Nos modelos Ridge/Lasso a penalização atua sobre o
#    tamanho dos coeficientes, por isso só é justa se as variáveis estiverem na
#    mesma escala. O StandardScaler está dentro do pipeline em todos eles. Não
#    medimos o Ridge sem scaling neste notebook, por isso não sabemos quanto
#    muda.
#
# 4. A regressão polinomial ajuda? A partir de que grau há sobreajuste? O Ridge ajuda?
#    Resposta: Ajuda. O grau 2 sobe o R² de 0,718 (OLS) para 0,783. O grau 3 já
#    fica instável (R² 0,783, desvio 0,039 entre folds, contra 0,010 no grau 2)
#    e o grau 4 cai para 0,664 com desvio 0,181, que é sobreajuste. O Ridge
#    (grau 3, α = 100) estabiliza o modelo: R² = 0,791 com desvio 0,005.
#
# 5. O log do alvo ajuda? Porquê?
#    Resposta: Ajuda um pouco nos modelos só com numéricos. No polinómio +
#    Ridge, o R² passa de 0,791 para 0,798 e o RMSE de £4 587 para £4 506. O
#    preço é muito assimétrico (2,57) e em log fica quase simétrico (−0,07), o
#    que equilibra os erros entre carros baratos e caros. O efeito é bem maior
#    na Fase 3 com modelos lineares (0,853 → 0,913).
#
# 6. O Gradient Boosting ganha aos outros modelos? Porquê?
#    Resposta: Sim. O HistGradientBoostingRegressor tem R² = 0,873 (base) e
#    0,883 com GridSearchCV, com RMSE £3 430, contra 0,798 e £4 506 do melhor
#    polinómio. Junta muitas árvores pequenas, cada uma a corrigir os erros das
#    anteriores, e apanha curvas e interações entre variáveis sem as definirmos
#    à mão. Também não precisa de standardização.
#
# 7. Qual a limitação de usar só preditores numéricos?
#    Resposta: O modelo não sabe a marca, o modelo, a caixa nem o combustível, e
#    carros com o mesmo ano, quilómetros e motor podem custar muito diferente
#    consoante a marca. Isto deixa um teto de desempenho (R² ≈ 0,88), que a Fase
#    3 ultrapassa ao acrescentar as categóricas.
#
# 8. Qual o modelo escolhido e como se comporta no ficheiro de verificação?
#    Resposta: O HistGradientBoostingRegressor com os parâmetros do GridSearchCV
#    (learning_rate=0.1, max_iter=300, max_leaf_nodes=63), porque tem o maior R²
#    médio (0,883) e o menor RMSE (£3 430) na validação cruzada. No ficheiro de
#    verificação, que só usámos para confirmar o fluxo e nunca para escolher,
#    deu R² = 0,879 e RMSE = £3 280. O melhor modelo linear foi o polinómio +
#    Ridge com log (R² 0,798).
