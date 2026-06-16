# -*- coding: utf-8 -*-
"""
ETAPA 1 - MONTAGEM E LIMPEZA DO DATASET
=============================================================================
Dataset: Mushroom (UCI) - https://archive.ics.uci.edu/dataset/73
Arquivo: mushroom.csv  (separador ';')

Objetivo do sistema inteligente: determinar se um cogumelo desconhecido e
VENENOSO (poisonous = 'p') ou COMESTIVEL (edible = 'e').

A coluna alvo (classe) e 'mushroom_type'.

O que esta etapa faz:
  1) carrega o CSV bruto,
  2) ANALISA os dados faltantes -> a coluna 'stalk-root' usa o caractere '?'
     para representar valores ausentes. Aqui esses '?' sao convertidos em
     NaN (valor ausente "de verdade") para que a Etapa 2 possa trata-los
     corretamente dentro do pipeline (imputacao), evitando vazamento de dados.
  3) sinaliza colunas de variancia zero (ex.: 'veil-type' tem um unico valor),
  4) grava um arquivo limpo 'mushroom-clean.csv' para a etapa de treino.

OBS sobre os dados faltantes (criterio de avaliacao):
  - NAO removemos as 2480 linhas com '?' em stalk-root, pois isso descartaria
    ~30% da base. Em vez disso marcamos como ausente e deixamos a imputacao
    (estrategia 'most_frequent') ser APRENDIDA apenas no conjunto de treino,
    dentro do Pipeline da Etapa 2.
"""

from pathlib import Path
import pandas as pd

BASE = Path(__file__).parent
ENTRADA = BASE / "mushroom.csv"
SAIDA = BASE / "mushroom-clean.csv"
ALVO = "mushroom_type"


def main() -> None:
    print("=" * 75)
    print("ETAPA 1 - MONTAGEM E LIMPEZA DO DATASET (MUSHROOM)")
    print("=" * 75)

    df = pd.read_csv(ENTRADA, sep=";")
    # normaliza nomes das colunas (tira espacos das pontas, deixa minusculo)
    df.columns = [c.strip().lower() for c in df.columns]

    print(f"\nAmostras: {len(df)} | Colunas: {df.shape[1]}")
    print(f"Coluna alvo: '{ALVO}'")

    # ---- distribuicao da classe alvo ----
    print("\nDistribuicao da classe alvo (p=venenoso, e=comestivel):")
    cont = df[ALVO].value_counts()
    for cls, qtd in cont.items():
        nome = "VENENOSO " if cls == "p" else "COMESTIVEL"
        print(f"  {cls} ({nome}): {qtd:>5}  ({qtd/len(df)*100:5.1f}%)")

    # ---- ANALISE DOS DADOS FALTANTES ----
    print("\n" + "-" * 75)
    print("ANALISE DE DADOS FALTANTES (valores '?')")
    print("-" * 75)
    faltantes = (df == "?").sum()
    faltantes = faltantes[faltantes > 0]
    if faltantes.empty:
        print("  Nenhum valor '?' encontrado.")
    else:
        for col, qtd in faltantes.items():
            print(f"  '{col}': {qtd} valores '?'  ({qtd/len(df)*100:.1f}% da coluna)")
        # converte '?' -> NaN apenas nas colunas afetadas
        for col in faltantes.index:
            df[col] = df[col].replace("?", pd.NA)
        print("\n  -> '?' convertidos em NaN (serao imputados na Etapa 2).")

    # ---- colunas de variancia zero (um unico valor) ----
    print("\n" + "-" * 75)
    print("COLUNAS DE VARIANCIA ZERO (um unico valor distinto)")
    print("-" * 75)
    zero_var = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if zero_var:
        for c in zero_var:
            print(f"  '{c}': valor unico = {df[c].dropna().unique().tolist()}")
        print("  (sao inofensivas para o OneHotEncoder, mas nao agregam informacao)")
    else:
        print("  Nenhuma.")

    df.to_csv(SAIDA, sep=";", index=False)
    print("\n" + "=" * 75)
    print(f"Dataset limpo gravado em: {SAIDA}")
    print("Prossiga para: python 2_treinar_modelo.py")


if __name__ == "__main__":
    main()
