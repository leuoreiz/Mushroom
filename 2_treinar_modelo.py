# -*- coding: utf-8 -*-
"""
ETAPA 2 - PIPELINE DE TREINAMENTO E AVALIACAO
=============================================================================
TAREFA: CLASSIFICACAO (aprendizado supervisionado).
  Prever a classe 'mushroom_type' (p = venenoso / e = comestivel) a partir
  dos 22 atributos categoricos do cogumelo.

  Por que CLASSIFICACAO e nao clusterizacao?
    - O dataset POSSUI um rotulo conhecido ('mushroom_type'), e o objetivo
      pratico e justamente PREVER esse rotulo para um cogumelo desconhecido.
    - Clusterizacao (nao-supervisionada) serviria para DESCOBRIR grupos quando
      NAO ha rotulo; aqui o rotulo existe e e exatamente o que queremos prever.
    - Trata-se de um problema binario com gabarito -> classificacao.

Fluxo de procedimentos (pipeline), conforme visto em sala:
  1. Carregar o dataset limpo da Etapa 1.
  2. Separar atributos (X) do alvo/classe (y = 'mushroom_type').
  3. Pre-processar dentro do Pipeline:
       - 'stalk-root' (com faltantes) -> imputacao (most_frequent) + One-Hot
       - demais atributos categoricos -> One-Hot Encoding
     (a imputacao e o encoding sao APRENDIDOS so no treino -> sem vazamento)
  4. Dividir em treino e teste (holdout estratificado).
  5. Avaliar varios metaestimadores (algoritmos) por validacao cruzada.
  6. Selecionar o de melhor desempenho.
  7. Treinar o modelo escolhido com todo o conjunto de treino.
  8. Avaliar no conjunto de teste:
       a) acuracia global
       b) acuracia por classe (a partir da matriz de confusao)
       c) f1-score
     + sensibilidade/especificidade (foco em NAO classificar venenoso como
       comestivel - o erro mais perigoso).
  9. Salvar o modelo treinado (para o modulo de inferencia).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # backend sem janela (apenas salva imagens)
import matplotlib.pyplot as plt
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

BASE = Path(__file__).parent
DADOS = BASE / "mushroom-clean.csv"
MODELO_OUT = BASE / "modelo_cogumelo.joblib"
ALVO = "mushroom_type"
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# 1) Carga dos dados e separacao X / y
# ---------------------------------------------------------------------------
def carregar_dados():
    if not DADOS.exists():
        raise SystemExit("Arquivo limpo nao encontrado. Rode antes: python 1_montar_dataset.py")
    df = pd.read_csv(DADOS, sep=";")
    y = df[ALVO]                       # classe alvo (p / e)
    X = df.drop(columns=[ALVO])        # atributos preditores
    return X, y


# ---------------------------------------------------------------------------
# 3) Pre-processamento (ColumnTransformer)
#    - 'stalk-root' tem faltantes: imputa (most_frequent) e depois One-Hot.
#    - demais colunas: apenas One-Hot.
# ---------------------------------------------------------------------------
def construir_preprocessador(X: pd.DataFrame) -> ColumnTransformer:
    col_faltante = ["stalk-root"]
    col_faltante = [c for c in col_faltante if c in X.columns]
    col_demais = [c for c in X.columns if c not in col_faltante]

    # sparse_output=False -> matriz densa (exigido pelo HistGradientBoosting)
    pipe_faltante = Pipeline([
        ("imputa", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("faltante", pipe_faltante, col_faltante),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), col_demais),
        ]
    )


# ---------------------------------------------------------------------------
# 5) Conjunto de algoritmos candidatos (metaestimadores)
# ---------------------------------------------------------------------------
def candidatos():
    return {
        "Regressao Logistica": LogisticRegression(max_iter=2000),
        "KNN (k-vizinhos)": KNeighborsClassifier(n_neighbors=5),
        "Arvore de Decisao": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting (HistGB)": HistGradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),
    }


def main():
    print("=" * 75)
    print("PIPELINE DE TREINAMENTO - CLASSIFICACAO DE COGUMELOS (venenoso x comestivel)")
    print("=" * 75)

    # 1-2) carga e separacao
    X, y = carregar_dados()
    print(f"\nAmostras: {len(X)} | Atributos: {X.shape[1]} | "
          f"Classes: {sorted(y.unique())} (p=venenoso, e=comestivel)")

    # 4) holdout estratificado (mantem a proporcao das classes)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Treino: {len(X_train)} amostras | Teste: {len(X_test)} amostras")

    pre = construir_preprocessador(X)

    # 5) avaliacao dos candidatos por validacao cruzada (no conjunto de treino)
    print("\n" + "-" * 75)
    print("COMPARACAO DOS METAESTIMADORES (validacao cruzada, acuracia media)")
    print("-" * 75)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    resultados = {}
    for nome, estimador in candidatos().items():
        pipe = Pipeline([("pre", pre), ("clf", estimador)])
        scores = cross_val_score(pipe, X_train, y_train, cv=skf,
                                 scoring="accuracy", n_jobs=-1)
        resultados[nome] = scores.mean()
        print(f"  {nome:<28}: {scores.mean():.4f}  (+/- {scores.std():.4f})")

    melhor_nome = max(resultados, key=resultados.get)
    print(f"\n>>> Melhor metaestimador: {melhor_nome} "
          f"(acuracia CV = {resultados[melhor_nome]:.4f})")

    # grafico de comparacao
    _grafico_comparacao(resultados, melhor_nome)

    # 6-7) treina o melhor modelo com TODO o conjunto de treino
    modelo = Pipeline([("pre", pre),
                       ("clf", candidatos()[melhor_nome])])
    modelo.fit(X_train, y_train)

    # 8) avaliacao no conjunto de teste (dados nunca vistos)
    y_pred = modelo.predict(X_test)
    avaliar(y_test, y_pred, sorted(y.unique()), melhor_nome)

    # 9) persiste o modelo treinado
    joblib.dump(modelo, MODELO_OUT)
    print(f"\nModelo treinado salvo em: {MODELO_OUT}")
    print("Use '3_inferencia.py' para demonstrar o modelo em funcionamento.")


# ---------------------------------------------------------------------------
# Avaliacao: acuracia global, acuracia por classe, f1-score e
#            sensibilidade/especificidade (matriz de confusao)
# ---------------------------------------------------------------------------
def avaliar(y_test, y_pred, classes, nome_modelo):
    nomes = {"p": "VENENOSO", "e": "COMESTIVEL"}
    print("\n" + "=" * 75)
    print(f"AVALIACAO NO CONJUNTO DE TESTE - {nome_modelo}")
    print("=" * 75)

    # a) acuracia global
    acc = accuracy_score(y_test, y_pred)
    print(f"\n(a) ACURACIA GLOBAL: {acc:.4f}  ({acc*100:.2f}%)")

    # matriz de confusao
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    print("\n    MATRIZ DE CONFUSAO (linhas = real, colunas = previsto)")
    print("    real\\prev " + " ".join(f"{c:>6}" for c in classes))
    for i, c in enumerate(classes):
        linha = " ".join(f"{v:>6}" for v in cm[i])
        print(f"    {c:>8}  {linha}")

    # b) acuracia por classe = diagonal / total da linha (recall por classe)
    print("\n(b) ACURACIA POR CLASSE (a partir da matriz de confusao):")
    soma_linha = cm.sum(axis=1)
    for i, c in enumerate(classes):
        acertos = cm[i, i]
        total = soma_linha[i]
        taxa = acertos / total if total else 0.0
        print(f"      {c} ({nomes.get(c, c)}): {acertos:>4}/{total:<4} = "
              f"{taxa:.4f}  ({taxa*100:5.1f}%)")

    # c) f1-score
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    print(f"\n(c) F1-SCORE:")
    print(f"      F1 macro    (media simples entre classes): {f1_macro:.4f}")
    print(f"      F1 ponderado (pelo n. de amostras)        : {f1_weighted:.4f}")

    # sensibilidade e especificidade por classe (foco em seguranca)
    print("\n    SENSIBILIDADE / ESPECIFICIDADE por classe:")
    for i, c in enumerate(classes):
        TP = cm[i, i]
        FP = cm[:, i].sum() - TP
        FN = cm[i, :].sum() - TP
        TN = cm.sum() - (TP + FP + FN)
        sens = TP / (TP + FN) if (TP + FN) else 0.0
        espec = TN / (TN + FP) if (TN + FP) else 0.0
        print(f"      {c} ({nomes.get(c, c)}): sensibilidade={sens:.4f}  "
              f"especificidade={espec:.4f}")

    # alerta de seguranca: venenoso previsto como comestivel (falso negativo perigoso)
    if "p" in classes and "e" in classes:
        ip, ie = classes.index("p"), classes.index("e")
        perigosos = cm[ip, ie]  # real=venenoso, previsto=comestivel
        print(f"\n    [SEGURANCA] Cogumelos VENENOSOS classificados como COMESTIVEIS: "
              f"{perigosos}  (este e o erro mais grave)")

    print("\n    RELATORIO COMPLETO (precision / recall / f1 por classe):")
    print(classification_report(y_test, y_pred, zero_division=0))

    # figura da matriz de confusao
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title(f"Matriz de Confusao - {nome_modelo}\nAcuracia global = {acc:.3f}")
    fig.tight_layout()
    fig.savefig(BASE / "matriz_confusao.png", dpi=120)
    plt.close(fig)
    print("    Figura salva em: matriz_confusao.png")


def _grafico_comparacao(resultados: dict, melhor: str):
    nomes = list(resultados.keys())
    valores = [resultados[n] for n in nomes]
    cores = ["#2e7d32" if n == melhor else "#90a4ae" for n in nomes]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    barras = ax.barh(nomes, valores, color=cores)
    ax.set_xlabel("Acuracia media (validacao cruzada)")
    ax.set_title("Comparacao dos metaestimadores")
    ax.set_xlim(0, 1)
    for b, v in zip(barras, valores):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2,
                f"{v:.3f}", va="center")
    fig.tight_layout()
    fig.savefig(BASE / "comparacao_modelos.png", dpi=120)
    plt.close(fig)
    print("\nGrafico de comparacao salvo em: comparacao_modelos.png")


if __name__ == "__main__":
    main()
