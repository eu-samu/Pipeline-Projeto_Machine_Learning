"""
Etapa 6b: quais features o Elastic Net mantém?

O Elastic Net (Burkov 5.5; Géron cap. 4, p.140) mistura a penalidade L1 (lasso), que pode
zerar coeficientes, com a L2 (ridge). Coeficiente zero = a feature foi descartada.

O que este script faz (usa SÓ o treino; o teste não é aberto):
  1. Ajusta o Elastic Net em todo o treino, escolhendo alpha e l1_ratio por validação
     cruzada (a mesma grade do 06_modelos_v7.py) e lista os coeficientes.
  2. Mede a ESTABILIDADE da escolha: repete o ajuste em 5 partições x 3 repetições
     e conta, para cada feature, em quantos dos 15 ajustes ela ficou diferente de zero
     e se o sinal do coeficiente se manteve.

Como ler os coeficientes
  - Features e alvo estão padronizados: o coeficiente diz quantos desvios-padrão o dipolo
    muda (em média) quando a feature sobe 1 desvio-padrão, com as outras fixas.
  - CUIDADO: n_residuos, massa_Da, n_D, n_E, ... são muito correlacionadas entre si.
    Entre features correlacionadas o Elastic Net escolhe de forma instável.
    Um coeficiente NÃO é prova de causa nem de que a feature seja "a" importante.
  - Por isso a coluna de estabilidade importa mais que o valor de um único ajuste.

O que aparece na tela: cada um dos 16 ajustes (1 com todo o treino + 15 de estabilidade),
com o tempo gasto, o tempo restante estimado e o horário previsto de término.

Como usar:
  python3 06b_features_elasticnet_v7.py                    # pergunta se tira os divergentes
  python3 06b_features_elasticnet_v7.py --pasta .          # sem perguntas
  python3 06b_features_elasticnet_v7.py --sem-divergentes

Registro: cada execução grava logs/registro_<script>_<data_hora>.txt com tudo o que apareceu
na tela (perguntas, respostas, progresso, avisos e erros), com data e hora em cada linha.
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from util_execucao_v7 import (Etapa, Progresso, confirmar, exigir_arquivos, exigir_config, fmt_tempo,
                              gravar_config, hora_prevista, iniciar_registro, ler_config,
                              ler_resposta, modo_interativo, pasta_pdb_padrao, perguntar_numero,
                              perguntar_opcao, perguntar_pasta, perguntar_sim_nao, perguntar_texto,
                              rodar_com_relogio, sair)
from util_grupos_v7 import dobras, dobras_repetidas

SEMENTE = 42
GRADE = {"regressor__m__alpha": np.logspace(-3, 1, 9),
         "regressor__m__l1_ratio": [0.1, 0.5, 0.9]}


def novo_modelo():
    pipe = Pipeline([("escala", StandardScaler()), ("m", ElasticNet(max_iter=20000))])
    return TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())


def ajustar(X, y, grupos, cv_interno):
    """Partições internas POR GRUPO de sequência (util_grupos_v7.py)."""
    gs = GridSearchCV(novo_modelo(), GRADE, cv=dobras(y, grupos, cv_interno, SEMENTE),
                      scoring="neg_root_mean_squared_error", n_jobs=-1)
    gs.fit(X, y)
    coef = gs.best_estimator_.regressor_.named_steps["m"].coef_
    return coef, gs.best_params_


def main(pasta, sem_divergentes):
    pasta = Path(pasta)
    exigir_arquivos(pasta, ["dataset.csv", "grupos_features.json"], "Rode antes a etapa 5 (05_montar_dataset_v7.py).")
    ds = pd.read_csv(pasta / "dataset.csv")
    feats = json.loads((pasta / "grupos_features.json").read_text())["todas"]
    treino = ds[ds["particao"] == "treino"]
    if sem_divergentes:
        treino = treino[treino["divergente"] == 0]
    treino = treino.reset_index(drop=True)
    X, y = treino[feats], treino["dipolo_D"].to_numpy()
    g = treino["grupo"].to_numpy()
    print(f"Treino: {len(treino)} proteínas | {len(feats)} features (teste não usado)")

    divisoes = dobras_repetidas(y, g, 5, 3, SEMENTE)
    etapa = Etapa(f"Elastic Net: 1 ajuste com todo o treino + {len(divisoes)} de estabilidade", "06b", pasta)
    etapa.__enter__()
    prog = Progresso(1 + len(divisoes), "Elastic Net", a_cada=1, intervalo=0)
    # 1) ajuste em todo o treino
    coef, bp = ajustar(X, y, g, cv_interno=5)
    prog.passo(extra="ajuste com todo o treino")
    alpha, l1 = bp["regressor__m__alpha"], bp["regressor__m__l1_ratio"]
    print(f"\nHiperparâmetros escolhidos: alpha = {alpha:.4g}, l1_ratio = {l1}")
    nao_zero = int((np.abs(coef) > 1e-12).sum())
    print(f"Features mantidas (coeficiente diferente de zero): {nao_zero} de {len(feats)}")

    # 2) estabilidade em 15 ajustes
    coefs = []
    for rep, part, tr, _ in divisoes:
        c, _ = ajustar(X.iloc[tr], y[tr], g[tr], cv_interno=3)
        coefs.append(c)
        prog.passo(extra=f"estabilidade: repetição {rep}, partição {part}")
    etapa.__exit__(None, None, None)
    coefs = np.array(coefs)                       # (15, n_features)
    freq = (np.abs(coefs) > 1e-12).mean(axis=0)
    pos = (coefs > 1e-12).sum(axis=0)
    neg = (coefs < -1e-12).sum(axis=0)
    consist = np.where(pos + neg == 0, np.nan, np.maximum(pos, neg) / np.maximum(pos + neg, 1))

    tab = pd.DataFrame({"feature": feats, "coef_padronizado": coef,
                        "mantida_em_15": (freq * 15).round().astype(int),
                        "sinal_mais_comum": np.where(pos + neg == 0, "", np.where(pos >= neg, "+", "-")),
                        "consistencia_do_sinal": consist})
    tab = tab.reindex(tab["coef_padronizado"].abs().sort_values(ascending=False).index)
    sufixo = "_sem_divergentes" if sem_divergentes else ""
    saida = pasta / "resultados"
    saida.mkdir(exist_ok=True)
    tab.to_csv(saida / f"elasticnet_features{sufixo}.csv", index=False)

    mant = tab[tab["coef_padronizado"].abs() > 1e-12]
    print("\nFeatures mantidas no ajuste com todo o treino (ordenadas por |coeficiente|):")
    print(mant.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    est = tab[tab["mantida_em_15"] >= 13]
    print(f"\nFeatures mantidas em pelo menos 13 dos 15 ajustes (estáveis): {len(est)}")
    print(est[["feature", "mantida_em_15", "sinal_mais_comum"]].to_string(index=False))
    inst = tab[(tab["mantida_em_15"] > 0) & (tab["mantida_em_15"] < 13)]
    print(f"\nFeatures que aparecem só às vezes (1 a 12 dos 15): {len(inst)}")
    print(f"Features nunca mantidas: {int((tab['mantida_em_15'] == 0).sum())}")
    print(f"\nSalvo em {saida / f'elasticnet_features{sufixo}.csv'}")
    print("Lembrete: o teste NÃO foi usado.")


if __name__ == "__main__":
    iniciar_registro(__file__)
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", default=".")
    ap.add_argument("--sem-divergentes", action="store_true")
    args = ap.parse_args()
    if modo_interativo():
        print("Etapa 6b: quais features o Elastic Net mantém (só o treino).")
        args.pasta = perguntar_pasta("Pasta do projeto (onde estão dipolos.csv, dataset.csv etc.)", args.pasta)
        args.sem_divergentes = perguntar_sim_nao("Tirar do treino as proteínas divergentes?", False)
    main(args.pasta, args.sem_divergentes)
