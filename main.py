# ============================================================
# PROJETO - DETECÇÃO DE FRAUDES EM TRANSAÇÕES BANCÁRIAS
# ============================================================

# ============================================================
# 1. Bibliotecas
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    auc
)

# XGBoost
from xgboost import XGBClassifier

# ============================================================
# 2. Link para colatar dados
# ============================================================

url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"

df = pd.read_csv(url)

# Visualizar primeiras linhas
print("Primeiras linhas do dataset:")
print(df.head())

# ============================================================
# 3. Informaçoes dos dados
# ============================================================

print("\nDimensões do dataset:")
print(df.shape)

print("\nInformações do dataset:")
print(df.info())

print("\nEstatísticas descritivas:")
print(df.describe())

print("\nValores ausentes:")
print(df.isnull().sum())

# ============================================================
# 4. Classes e derivações
# ============================================================

print("\nQuantidade de transações por classe:")
print(df["Class"].value_counts())

print("\nProporção das classes:")
print(df["Class"].value_counts(normalize=True))

# Gráfico da distribuição
df["Class"].value_counts().plot(
    kind="bar",
    title="Distribuição das Classes"
)

plt.xlabel("Classe")
plt.ylabel("Quantidade")
plt.xticks(
    ticks=[0, 1],
    labels=["Normal", "Fraude"],
    rotation=0
)
plt.show()

# ============================================================
# 5. Feature Eng
# ============================================================

# Criando uma variável transformada para Amount
# A transformação logarítmica reduz a diferença entre
# valores muito pequenos e valores muito grandes.

df["Amount_log"] = np.log1p(df["Amount"])

print("\nExemplo da nova variável Amount_log:")
print(df[["Amount", "Amount_log"]].head())

# ============================================================
# 6. Variavel padronizada
# ============================================================

scaler = StandardScaler()

df["Amount_scaled"] = scaler.fit_transform(
    df[["Amount"]]
)

print("\nExemplo após padronização:")
print(df[["Amount", "Amount_scaled"]].head())

# ============================================================
# 7. Classificação 
# ============================================================

X = df.drop("Class", axis=1)

y = df["Class"]

print("\nDimensão de X:")
print(X.shape)

print("\nDimensão de y:")
print(y.shape)

# ============================================================
# 8. Treino de Test
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

print("\nTamanho do conjunto de treinamento:")
print(X_train.shape)

print("\nTamanho do conjunto de teste:")
print(X_test.shape)

print("\nDistribuição das classes no treino:")
print(y_train.value_counts(normalize=True))

print("\nDistribuição das classes no teste:")
print(y_test.value_counts(normalize=True))

# ============================================================
# 9. Logistica: Regreção
# ============================================================

print("\n" + "=" * 60)
print("REGRESSÃO LOGÍSTICA")
print("=" * 60)

logistic_model = LogisticRegression(
    max_iter=1000
)

# Treinamento
logistic_model.fit(
    X_train,
    y_train
)

# Previsões
y_pred_logistic = logistic_model.predict(
    X_test
)

# Probabilidades
y_prob_logistic = logistic_model.predict_proba(
    X_test
)[:, 1]

# ============================================================
# 10. Logistica: Resultado da classificação
# ============================================================

print("\nClassification Report - Regressão Logística:")

print(
    classification_report(
        y_test,
        y_pred_logistic
    )
)

# Matriz de confusão
cm = confusion_matrix(
    y_test,
    y_pred_logistic
)

print("\nMatriz de Confusão:")
print(cm)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Fraude"]
).plot()

plt.title("Matriz de Confusão - Regressão Logística")
plt.show()

# ============================================================
# 11. Roc
# ============================================================

fpr, tpr, thresholds = roc_curve(
    y_test,
    y_prob_logistic
)

roc_auc = roc_auc_score(
    y_test,
    y_prob_logistic
)

print("\nROC AUC:")
print(round(roc_auc, 4))

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"ROC AUC = {roc_auc:.2f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Curva ROC - Regressão Logística")
plt.legend()

plt.show()

# ============================================================
# 12. Recall
# ============================================================

precision, recall, pr_thresholds = precision_recall_curve(
    y_test,
    y_prob_logistic
)

pr_auc = auc(
    recall,
    precision
)

print("\nPrecision-Recall AUC:")
print(round(pr_auc, 4))

plt.figure(figsize=(8, 6))

plt.plot(
    recall,
    precision,
    label=f"PR AUC = {pr_auc:.2f}"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Curva Precision-Recall")
plt.legend()

plt.show()

# ============================================================
# 13. Under Sampling
# ============================================================

# Separando as classes

fraudes = df[df["Class"] == 1]

normais = df[df["Class"] == 0]

# Pegando a mesma quantidade de transações normais
# que temos de fraudes

normais_under = normais.sample(
    n=len(fraudes),
    random_state=42
)

# Juntando as duas classes

df_under = pd.concat(
    [fraudes, normais_under]
)

# Embaralhando

df_under = df_under.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

print("\nDistribuição após Under Sampling:")
print(df_under["Class"].value_counts())

# ============================================================
# 14. Over Sampling
# ============================================================

# Criando novos exemplos da classe minoritária
# através de amostragem com reposição.

fraudes_over = fraudes.sample(
    n=len(normais),
    replace=True,
    random_state=42
)

df_over = pd.concat(
    [normais, fraudes_over]
)

df_over = df_over.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

print("\nDistribuição após Over Sampling:")
print(df_over["Class"].value_counts())

# ============================================================
# 15. Random Forest
# ============================================================

print("\n" + "=" * 60)
print("RANDOM FOREST")
print("=" * 60)

random_forest = RandomForestClassifier(
    n_estimators=50,
    max_depth=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Treinamento
random_forest.fit(
    X_train,
    y_train
)

# Previsões
y_pred_rf = random_forest.predict(
    X_test
)

# Probabilidades
y_prob_rf = random_forest.predict_proba(
    X_test
)[:, 1]

print("\nClassification Report - Random Forest:")

print(
    classification_report(
        y_test,
        y_pred_rf
    )
)

# ============================================================
# 16. Confusão - Random Forest
# ============================================================

cm_rf = confusion_matrix(
    y_test,
    y_pred_rf
)

print("\nMatriz de Confusão - Random Forest:")
print(cm_rf)

ConfusionMatrixDisplay(
    confusion_matrix=cm_rf,
    display_labels=["Normal", "Fraude"]
).plot()

plt.title("Matriz de Confusão - Random Forest")
plt.show()

# ============================================================
# 17. ROC AUC - Random Forest
# ============================================================

roc_auc_rf = roc_auc_score(
    y_test,
    y_prob_rf
)

print("\nROC AUC - Random Forest:")
print(round(roc_auc_rf, 4))

# ============================================================
# 18. PIPELINE + STANDARD SCALER + REGRESSÃO LOGÍSTICA
# ============================================================

print("\n" + "=" * 60)
print("PIPELINE - REGRESSÃO LOGÍSTICA")
print("=" * 60)

pipeline = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),
    (
        "model",
        LogisticRegression(
            max_iter=1000
        )
    )
])

# Treinamento
pipeline.fit(
    X_train,
    y_train
)

# Probabilidades
y_prob_pipeline = pipeline.predict_proba(
    X_test
)[:, 1]

# ============================================================
# 19. Ajuste do Threshold
# ============================================================

# Threshold padrão:
# 0.5

# Threshold utilizado na aula:
# 0.3

threshold = 0.3

y_pred_threshold = (
    y_prob_pipeline >= threshold
).astype(int)

print("\nClassification Report - Threshold 0.3:")

print(
    classification_report(
        y_test,
        y_pred_threshold
    )
)

# ============================================================
# 20. Random Forest - Importancia Variaveis
# ============================================================

feature_importance = pd.Series(
    random_forest.feature_importances_,
    index=X.columns
)

feature_importance = feature_importance.sort_values(
    ascending=False
)

print("\nImportância das variáveis:")
print(feature_importance)

plt.figure(figsize=(12, 8))

feature_importance.head(15).sort_values().plot(
    kind="barh"
)

plt.xlabel("Importância")
plt.ylabel("Variável")
plt.title("Importância das Variáveis - Random Forest")

plt.show()

# ============================================================
# 21. XGBOOST
# ============================================================

print("\n" + "=" * 60)
print("XGBOOST")
print("=" * 60)

xgb_model = XGBClassifier(
    random_state=42,
    n_estimators=100,
    max_depth=3,
    eval_metric="logloss",
    n_jobs=-1
)

# Treinamento
xgb_model.fit(
    X_train,
    y_train
)

# Previsões
y_pred_xgb = xgb_model.predict(
    X_test
)

# Probabilidades
y_prob_xgb = xgb_model.predict_proba(
    X_test
)[:, 1]

print("\nClassification Report - XGBoost:")

print(
    classification_report(
        y_test,
        y_pred_xgb
    )
)

# ============================================================
# 22. ROC AUC - XGBOOST
# ============================================================

roc_auc_xgb = roc_auc_score(
    y_test,
    y_prob_xgb
)

print("\nROC AUC - XGBoost:")
print(round(roc_auc_xgb, 4))

# ============================================================
# 23. Comparação de modelo
# ============================================================

from sklearn.metrics import precision_score, recall_score, f1_score

resultados = pd.DataFrame({
    "Modelo": [
        "Regressão Logística",
        "Random Forest",
        "XGBoost"
    ],

    "Precision": [
        precision_score(
            y_test,
            y_pred_logistic
        ),

        precision_score(
            y_test,
            y_pred_rf
        ),

        precision_score(
            y_test,
            y_pred_xgb
        )
    ],

    "Recall": [
        recall_score(
            y_test,
            y_pred_logistic
        ),

        recall_score(
            y_test,
            y_pred_rf
        ),

        recall_score(
            y_test,
            y_pred_xgb
        )
    ],

    "F1 Score": [
        f1_score(
            y_test,
            y_pred_logistic
        ),

        f1_score(
            y_test,
            y_pred_rf
        ),

        f1_score(
            y_test,
            y_pred_xgb
        )
    ],

    "ROC AUC": [
        roc_auc_score(
            y_test,
            y_prob_logistic
        ),

        roc_auc_score(
            y_test,
            y_prob_rf
        ),

        roc_auc_score(
            y_test,
            y_prob_xgb
        )
    ]
})

print("\n")
print("=" * 70)
print("COMPARAÇÃO DOS MODELOS")
print("=" * 70)

print(
    resultados.sort_values(
        "Recall",
        ascending=False
    )
)

# ============================================================
# 24. GRID - Ajuste de Hiperparametros
# ============================================================

print("\n" + "=" * 60)
print("GRID SEARCH - RANDOM FOREST")
print("=" * 60)

param_grid = {
    "max_depth": [3, 5],
    "n_estimators": [50, 100]
}

grid_search = GridSearchCV(
    estimator=RandomForestClassifier(
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    param_grid=param_grid,

    scoring="recall",

    cv=3,

    n_jobs=-1
)

grid_search.fit(
    X_train,
    y_train
)

print("\nMelhores parâmetros:")

print(
    grid_search.best_params_
)

print("\nMelhor Recall encontrado:")

print(
    grid_search.best_score_
)

# ============================================================
# 25. GRID SEARCH - Resultado
# ============================================================

best_model = grid_search.best_estimator_

y_pred_grid = best_model.predict(
    X_test
)

y_prob_grid = best_model.predict_proba(
    X_test
)[:, 1]

print("\nClassification Report - Melhor Random Forest:")

print(
    classification_report(
        y_test,
        y_pred_grid
    )
)

# ============================================================
# 26. Importancia Variaveis: Modelo Final
# ============================================================

best_importance = pd.Series(
    best_model.feature_importances_,
    index=X.columns
).sort_values(
    ascending=False
)

print("\nImportância das variáveis no modelo final:")

print(
    best_importance
)

plt.figure(figsize=(12, 8))

best_importance.head(15).sort_values().plot(
    kind="barh"
)

plt.xlabel("Importância")
plt.ylabel("Variável")
plt.title(
    "Importância das Variáveis - Melhor Random Forest"
)

plt.show()