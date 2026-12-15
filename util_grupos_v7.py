"""
Utilitário: divisões (treino/teste e validação cruzada) POR GRUPO de sequência.

Por que existe
  A amostra nova tem muitas estruturas da mesma proteína (ex.: dezenas de entradas do
  lisozima). Se uma delas cai no treino e outra no teste, o modelo "reconhece" a proteína e o
  erro fica artificialmente baixo. Aqui, todas as entradas de um mesmo grupo (30% de
  identidade, etapa 4b) ficam SEMPRE do mesmo lado de qualquer divisão.

Usado por: 05_montar_dataset_v7.py, 06_modelos_v7.py, 06b_features_elasticnet_v7.py,
           06c_dependencia_parcial_v7.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def faixas(y, n=4):
    """Quartis do alvo (para estratificar). Retorna inteiros 0..n-1."""
    return pd.qcut(np.asarray(y), n, labels=False, duplicates="drop")


def dobras(y, grupos, n_splits, semente):
    """Lista de (idx_treino, idx_validacao) com n_splits partições, estratificadas pelos
    quartis de y e sem separar entradas do mesmo grupo. Embaralhada pela semente."""
    y, grupos = np.asarray(y), np.asarray(grupos)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=semente)
    return list(sgkf.split(np.zeros(len(y)), faixas(y), grupos))


def dobras_repetidas(y, grupos, n_splits, repeticoes, semente):
    """Como RepeatedKFold, mas por grupo: devolve (repeticao, particao, idx_tr, idx_te)
    com repeticao e particao começando em 1. Cada repetição usa uma semente diferente."""
    saida = []
    for r in range(repeticoes):
        for k, (tr, te) in enumerate(dobras(y, grupos, n_splits, semente + r), 1):
            saida.append((r + 1, k, tr, te))
    return saida


def conferir_sem_vazamento(grupos, idx_a, idx_b):
    """Levanta erro se algum grupo aparece nos dois conjuntos."""
    g = np.asarray(grupos)
    comum = set(g[idx_a]) & set(g[idx_b])
    assert not comum, f"{len(comum)} grupos aparecem nos dois lados (ex.: {sorted(comum)[:3]})"
