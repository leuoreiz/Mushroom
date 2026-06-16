# -*- coding: utf-8 -*-
"""
ETAPA 3 - MODULO DE INFERENCIA
=============================================================================
Demonstra o modelo treinado (Etapa 2) em funcionamento: dado um cogumelo
DESCONHECIDO (com seus 22 atributos), responde se ele e VENENOSO ou
COMESTIVEL e mostra o GRAU DE CERTEZA (score de probabilidade).

Como o objeto salvo e um Pipeline completo, todo o pre-processamento usado
no treino (imputacao do 'stalk-root' + One-Hot Encoding) e aplicado
automaticamente a cada nova amostra - basta passar os valores brutos.

Uso:
  python 3_inferencia.py            -> roda exemplos de demonstracao
  python 3_inferencia.py --amostra  -> sorteia cogumelos reais do dataset
"""

from pathlib import Path
import sys
import pandas as pd
import joblib

BASE = Path(__file__).parent
MODELO = BASE / "modelo_cogumelo.joblib"
DADOS = BASE / "mushroom-clean.csv"
ALVO = "mushroom_type"

NOMES = {"p": "VENENOSO (poisonous)", "e": "COMESTIVEL (edible)"}

# Ordem/nomes das colunas esperadas pelo modelo (sem a coluna alvo)
COLUNAS = [
    "cap-shape", "cap-surface", "cap-color", "bruises", "odor",
    "gill-attachment", "gill-spacing", "gill-size", "gill-color",
    "stalk-shape", "stalk-root", "stalk-surface-above-ring",
    "stalk-surface-below-ring", "stalk-color-above-ring",
    "stalk-color-below-ring", "veil-type", "veil-color", "ring-number",
    "ring-type", "spore-print-color", "population", "habitat",
]


def carregar_modelo():
    if not MODELO.exists():
        sys.exit("Modelo nao encontrado. Rode antes: python 2_treinar_modelo.py")
    return joblib.load(MODELO)


def prever(modelo, amostras: pd.DataFrame, reais=None):
    preds = modelo.predict(amostras)
    probs = modelo.predict_proba(amostras) if hasattr(modelo, "predict_proba") else None
    classes = list(modelo.classes_)

    for i in range(len(amostras)):
        print("-" * 60)
        linha = amostras.iloc[i]
        print(f"Cogumelo {i+1}: odor={linha['odor']}, "
              f"spore-print-color={linha['spore-print-color']}, "
              f"gill-color={linha['gill-color']}, "
              f"stalk-root={linha['stalk-root']!r}, habitat={linha['habitat']}")

        pred = preds[i]
        print(f"  >>> DIAGNOSTICO: {NOMES.get(pred, pred)}", end="")
        if reais is not None:
            real = reais.iloc[i]
            ok = "OK" if pred == real else "ERRO"
            print(f"   (real: {NOMES.get(real, real)}  [{ok}])")
        else:
            print()

        if probs is not None:
            par = {c: p for c, p in zip(classes, probs[i])}
            grau = max(par.values())
            print(f"      GRAU DE CERTEZA: {grau*100:5.1f}%   "
                  + " | ".join(f"{NOMES.get(c, c).split()[0]}={par[c]*100:5.1f}%"
                               for c in classes))
            if pred == "p" and grau < 0.90:
                print("      [ATENCAO] certeza baixa para venenoso - nao consumir!")


def exemplos_demo() -> pd.DataFrame:
    """Cogumelos de demonstracao (valores brutos, como viriam de um exame)."""
    dados = [
        # cogumelo com odor forte (foul) -> tende a venenoso
        ["x", "s", "n", "t", "f", "f", "c", "n", "b", "t", "?", "s", "s",
         "w", "w", "p", "w", "o", "p", "h", "v", "d"],
        # cogumelo sem odor (none), esporos marrons -> tende a comestivel
        ["x", "s", "g", "f", "n", "f", "c", "b", "w", "t", "b", "s", "s",
         "w", "w", "p", "w", "o", "p", "n", "a", "g"],
        # cogumelo com odor de amendoa (almond) -> tende a comestivel
        ["b", "y", "y", "t", "a", "f", "c", "b", "k", "e", "c", "s", "s",
         "w", "w", "p", "w", "o", "p", "n", "n", "m"],
    ]
    return pd.DataFrame(dados, columns=COLUNAS)


def main():
    modelo = carregar_modelo()
    print("=" * 60)
    print("INFERENCIA - O COGUMELO E VENENOSO OU COMESTIVEL?")
    print("=" * 60)

    if "--amostra" in sys.argv:
        df = pd.read_csv(DADOS, sep=";").sample(5, random_state=7)
        reais = df[ALVO].reset_index(drop=True)
        amostras = df[COLUNAS].reset_index(drop=True)
        print("Modo: cogumelos reais do dataset (com gabarito)\n")
        prever(modelo, amostras, reais)
    else:
        print("Modo: exemplos de demonstracao\n")
        prever(modelo, exemplos_demo())

    print("-" * 60)


if __name__ == "__main__":
    main()
