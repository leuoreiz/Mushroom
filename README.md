# Prova 16/06 - Sistema Inteligente: Cogumelo Venenoso ou Comestível?

Sistema de **classificação supervisionada** que, dado um cogumelo desconhecido
(22 atributos categóricos), determina se ele é **venenoso (`p`, poisonous)** ou
**comestível (`e`, edible)**.

Base: `mushroom.csv` (UCI Mushroom, separador `;`, 8124 amostras, alvo
`mushroom_type`).

## 1. Tarefa escolhida: CLASSIFICAÇÃO (e não clusterização)

- O dataset **possui rótulo** (`mushroom_type`) e o objetivo prático é
  **prever esse rótulo** para um cogumelo novo → problema **supervisionado**.
- É um problema **binário com gabarito** (p / e).
- **Clusterização** (não-supervisionada) serviria apenas para *descobrir*
  agrupamentos quando **não há rótulo**; aqui o rótulo existe e é exatamente o
  que queremos prever — logo, clusterização seria a escolha errada.

> O arquivo `mushroom_ml_task.txt` (liberado às 21h50) traz a tarefa oficial
> com justificativa e pesos. Este projeto assume **classificação**, conforme o
> enunciado ("determinar se é venenoso ou comestível").

## 2. Tratamento da coluna `stalk-root` (dados incompletos)

A coluna `stalk-root` tem **2480 valores `?`** (~30,5% da coluna) — dados
faltantes. Decisões tomadas (critério de avaliação):

1. **Não descartamos** as 2480 linhas (perderíamos ~30% da base).
2. Na Etapa 1, os `?` viram `NaN` (ausente "de verdade").
3. Na Etapa 2, a **imputação** (`SimpleImputer(strategy="most_frequent")`)
   acontece **dentro do Pipeline**, sendo aprendida **só no treino** e aplicada
   ao teste/inferência → **sem vazamento de dados (data leakage)**.

Também sinalizamos `veil-type`, que tem **variância zero** (um único valor `p`):
é inofensiva ao One-Hot Encoder, mas não agrega informação.

## 3. Fluxo (pipeline)

| Etapa | Arquivo | O que faz |
|-------|---------|-----------|
| 1 | `1_montar_dataset.py` | carrega, analisa faltantes, converte `?`→`NaN`, grava `mushroom-clean.csv` |
| 2 | `2_treinar_modelo.py` | pré-processa (imputação + One-Hot), compara 5 algoritmos por validação cruzada, treina o melhor, avalia e salva `modelo_cogumelo.joblib` |
| 3 | `3_inferencia.py` | carrega o modelo e diagnostica cogumelos novos com grau de certeza |

Metaestimadores comparados: Regressão Logística, KNN, Árvore de Decisão,
Random Forest e Gradient Boosting (HistGB).

## 4. Métricas computadas (Etapa 2)

- (a) Acurácia global
- (b) Acurácia por classe (a partir da matriz de confusão)
- (c) F1-score (macro e ponderado) + `classification_report`
- Sensibilidade / especificidade por classe
- **Alerta de segurança**: nº de cogumelos **venenosos classificados como
  comestíveis** (o erro mais grave)
- Figuras: `matriz_confusao.png` e `comparacao_modelos.png`

## 5. Como executar

```bash
pip install -r requirements.txt
python rodar.py          # roda as 3 etapas em sequência
```

Ou etapa a etapa:

```bash
python 1_montar_dataset.py
python 2_treinar_modelo.py
python 3_inferencia.py            # exemplos de demonstração
python 3_inferencia.py --amostra  # cogumelos reais do dataset (com gabarito)
```
