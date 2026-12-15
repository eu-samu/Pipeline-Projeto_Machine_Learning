"""
Etapa 6: baselines e modelos, com validação cruzada no treino e avaliação final no teste.

O que este script faz
  Modelos (todos pedidos pelo professor):
    B0  média do treino                      (o "modelo que sempre chuta a média")
    B1  só n_residuos                        (regressão linear)
    B2  n_residuos + carga_pH7               (regressão linear)
    Ridge e Elastic Net  (regularização L2 e L1+L2, Burkov 5.5; Géron cap. 4)
    Random Forest        (Burkov 7.5; Géron cap. 7)
    Gradient Boosting    (Burkov 7.5; Géron cap. 7)
  Métricas: RMSE, MAE, R², Spearman e, para a triagem de "dipolo elevado",
  precisão e recall no top 25% das previsões.

  Critério do professor: "os modelos mais complexos só se justificam se superarem os baselines".
  Por isso cada modelo é comparado com OS TRÊS baselines (B0, B1 e B2), não só com o B1:
    - na CV: diferença média de RMSE (modelo - baseline) com IC 95% e valor-p do TESTE t
      CORRIGIDO para validação cruzada repetida (Nadeau e Bengio, 2003). As partições da CV
      repetida se sobrepõem (os treinos compartilham ~75% das proteínas), então tratá-las como
      independentes (ou contar vitórias) subestima a variância. A correção multiplica a variância
      por (1/(k*r) + n_validacao/n_treino). (resultados/cv_comparacao_baselines.csv);
    - no teste (--final): diferença PAREADA de RMSE e MAE com IC de 95% por bootstrap
      (as mesmas proteínas reamostradas para os dois modelos, 5000 vezes)
      (resultados/teste_comparacao_baselines.csv).
  Um modelo "supera os baselines" quando o IC 95% da diferença de RMSE fica inteiro abaixo de
  zero contra B0, B1 e B2 (na CV: IC do teste t corrigido; no teste: IC do bootstrap pareado).

Alvo (--alvo)
  D   (padrão) os modelos aprendem o dipolo em Debye.
  log (análise de sensibilidade) os modelos aprendem log(dipolo) e a previsão volta para Debye
      com exp() ANTES das métricas: RMSE, MAE etc. continuam em Debye e comparáveis.
      Motivo: o dipolo tem cauda longa à direita; no log, as proteínas de dipolo muito alto pesam
      menos no ajuste. Atenção: exp(previsão do log) estima a MEDIANA condicional, não a média,
      então tende a subestimar e pode piorar o RMSE; o Spearman e o top 25% (ordem) são as
      métricas mais informativas nesta análise. Arquivos com sufixo _log.

Dois modos
  1) MODO CV (padrão): usa SÓ as linhas com particao == "treino".
     Validação cruzada ANINHADA e repetida (Burkov 5.7; Géron p.73 e p.76):
       - laço de fora: 5 partições x N repetições. Estima o erro em dados "novos".
       - laço de dentro: GridSearchCV de 3 partições. Escolhe os hiperparâmetros
         usando apenas os dados de treino da partição de fora.
     NOVA AMOSTRA: todas as partições (de fora e de dentro) são feitas POR GRUPO de sequência
     (coluna "grupo" do dataset.csv) e estratificadas pelos quartis do dipolo: entradas do
     mesmo grupo nunca ficam em lados opostos. Veja util_grupos_v7.py.
     Atenção ao tempo: com ~10 mil entradas de treino, Random Forest e Gradient Boosting levam
     bem mais que antes. Teste primeiro com --repeticoes 1: o tempo de cada modelo em cada
     partição aparece na tela e fica em resultados/tempos_modelos_cv.csv; o modo --final usa
     esses tempos para estimar quanto vai demorar.
     Escalonamento (StandardScaler) fica DENTRO do pipeline, então é ajustado só
     com os dados de treino de cada partição (sem vazamento; Géron p.70).
     Não toca no teste.
  2) MODO FINAL (--final): usa o teste UMA vez. Reajusta cada modelo em todo o
     treino, prevê o teste e calcula as métricas com intervalo de confiança
     (bootstrap). Rode uma única vez, depois de decidir tudo no modo CV.

"Dipolo elevado" = dipolo_D >= Q3 dos rótulos de TREINO. O limiar vem só do treino.

O que aparece na tela
  Antes de começar: quantos ajustes cada modelo faz por partição.
  Durante: cada modelo em cada partição, com o tempo gasto e o RMSE; depois de cada partição,
  tempo decorrido, tempo restante estimado e horário previsto de término.

Como usar
  python3 06_modelos_v7.py                      # menu: CV, autoteste ou final
  python3 06_modelos_v7.py --autoteste          # confere métricas e fluxo com dados sintéticos
  python3 06_modelos_v7.py --repeticoes 3       # modo CV sem perguntas
  python3 06_modelos_v7.py --repeticoes 5       # CV mais estável, mais lenta
  python3 06_modelos_v7.py --sem-divergentes    # sensibilidade: tira do treino as proteínas divergentes
  python3 06_modelos_v7.py --alvo log           # sensibilidade: modelos aprendem log(dipolo)
  python3 06_modelos_v7.py --final              # avaliação final no teste (uma vez só!)

Registro: cada execução grava logs/registro_<script>_<data_hora>.txt com tudo o que apareceu
na tela (perguntas, respostas, progresso, avisos e erros), com data e hora em cada linha.
"""
import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.stats import t as dist_t
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from util_execucao_v7 import (Etapa, Progresso, confirmar, exigir_arquivos, exigir_config, fmt_tempo,
                              gravar_config, hora_prevista, iniciar_registro, ler_config,
                              ler_resposta, modo_interativo, pasta_pdb_padrao, perguntar_numero,
                              perguntar_opcao, perguntar_pasta, perguntar_sim_nao, perguntar_texto,
                              rodar_com_relogio, sair)
from util_grupos_v7 import conferir_sem_vazamento, dobras, dobras_repetidas

SEMENTE = 42
FRACAO_TOP = 0.25          # "top 25%" para a triagem
METRICAS = ["RMSE", "MAE", "R2", "Spearman", "Precisao_top25", "Recall_top25"]
BASELINES = ["B0_media", "B1_tamanho", "B2_tamanho_carga"]
N_BOOT_PAREADO = 5000


# --------------------------------------------------------------------------
# Métricas
# --------------------------------------------------------------------------
def metricas(y, p, limiar):
    """Devolve um dicionário com as 6 métricas. y e p são arrays do mesmo tamanho."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    constante = np.ptp(p) < 1e-12          # previsão constante (ex.: B0): sem ordem
    out = {
        "RMSE": float(math.sqrt(mean_squared_error(y, p))),
        "MAE": float(mean_absolute_error(y, p)),
        "R2": float(r2_score(y, p)),
        "Spearman": float("nan") if constante else float(spearmanr(y, p)[0]),
    }
    reais = y >= limiar                       # quem é "elevado" de verdade
    k = max(1, math.ceil(FRACAO_TOP * len(y)))
    if constante or reais.sum() == 0:
        out["Precisao_top25"] = out["Recall_top25"] = float("nan")
    else:
        escolhidos = np.argsort(-p, kind="stable")[:k]     # os k maiores previstos
        acertos = reais[escolhidos].sum()
        out["Precisao_top25"] = float(acertos / k)
        out["Recall_top25"] = float(acertos / reais.sum())
    return out


# --------------------------------------------------------------------------
# Modelos: nome -> (colunas, estimador, grade de hiperparâmetros ou None)
# --------------------------------------------------------------------------
def escalonado(modelo):
    """Pipeline: escala as features e (via TransformedTargetRegressor) o alvo.
    Escalar o alvo faz o 'alpha' ter a mesma escala em qualquer unidade (Debye)."""
    pipe = Pipeline([("escala", StandardScaler()), ("m", modelo)])
    return TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())


def montar_modelos(grupos, alvo="D"):
    """alvo="log": cada modelo vira TransformedTargetRegressor(log/exp). O ajuste é no log;
    predict() já devolve Debye. A grade ganha o prefixo "regressor__"."""
    mods = _modelos_base(grupos)
    if alvo != "log":
        return mods
    return {n: (c, TransformedTargetRegressor(regressor=e, func=np.log, inverse_func=np.exp,
                                              check_inverse=False),
                None if g is None else {f"regressor__{k}": v for k, v in g.items()})
            for n, (c, e, g) in mods.items()}


def _modelos_base(grupos):
    todas = grupos["todas"]
    return {
        "B0_media": ([grupos["B1_tamanho"][0]], DummyRegressor(strategy="mean"), None),
        "B1_tamanho": (grupos["B1_tamanho"], LinearRegression(), None),
        "B2_tamanho_carga": (grupos["B2_tamanho_carga"], LinearRegression(), None),
        "Ridge": (todas, escalonado(Ridge()),
                  {"regressor__m__alpha": np.logspace(-2, 3, 11)}),
        "ElasticNet": (todas, escalonado(ElasticNet(max_iter=20000)),
                       {"regressor__m__alpha": np.logspace(-3, 1, 9),
                        "regressor__m__l1_ratio": [0.1, 0.5, 0.9]}),
        "RandomForest": (todas,
                         RandomForestRegressor(n_estimators=300, random_state=SEMENTE, n_jobs=-1),
                         {"max_depth": [None, 5, 10],
                          "min_samples_leaf": [1, 3, 5],
                          "max_features": [0.33, 1.0]}),
        "GradientBoosting": (todas,
                             GradientBoostingRegressor(subsample=0.8, random_state=SEMENTE),
                             {"n_estimators": [100, 300],
                              "learning_rate": [0.03, 0.1],
                              "max_depth": [2, 3]}),
    }


def ajustar(estimador, grade, X, y, grupos, cv_interno=3):
    """Se há grade, escolhe hiperparâmetros por validação cruzada INTERNA (só em X, y),
    com partições por grupo (nenhum grupo dividido entre ajuste e validação interna)."""
    if grade is None:
        return estimador.fit(X, y), {}
    cv = dobras(y, grupos, cv_interno, SEMENTE)
    gs = GridSearchCV(estimador, grade, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
    gs.fit(X, y)
    return gs.best_estimator_, gs.best_params_


def n_ajustes(grade, cv_interno):
    """Quantos ajustes um modelo faz: combinações x partições internas + 1 reajuste final."""
    return 1 if grade is None else len(ParameterGrid(grade)) * cv_interno + 1


def limpar_params(p):
    return {k.split("__")[-1]: (None if v is None else (float(v) if isinstance(v, (float, np.floating)) else v))
            for k, v in p.items()}


# --------------------------------------------------------------------------
# Modo CV
# --------------------------------------------------------------------------
def rodar_cv(treino, modelos, limiar, repeticoes):
    y = treino["dipolo_D"].to_numpy()
    ids = treino["pdb_id"].to_numpy()
    g = treino["grupo"].to_numpy()
    linhas, params, oof = [], [], {m: np.zeros(len(y)) for m in modelos}
    tempos = []
    cont = np.zeros(len(y))
    divisoes = dobras_repetidas(y, g, 5, repeticoes, SEMENTE)
    print("  Ajustes por partição externa (combinações de hiperparâmetros x 3 partições internas + 1):")
    print("   " + " | ".join(f"{n} {n_ajustes(gr, 3)}" for n, (_, _, gr) in modelos.items()))
    prog = Progresso(len(divisoes), "CV", a_cada=1, intervalo=0)
    for rep, dobra, tr, te in divisoes:
        conferir_sem_vazamento(g, tr, te)
        cont[te] += 1
        print(f"\n  repetição {rep}/{repeticoes}, partição {dobra}/5 "
              f"(treino {len(tr)}, validação {len(te)})", flush=True)
        for nome, (cols, est, grade) in modelos.items():
            print(f"    {nome:<18}", end="", flush=True)
            t0 = time.time()
            Xtr, Xte = treino.iloc[tr][cols], treino.iloc[te][cols]
            m, bp = ajustar(_clone(est), grade, Xtr, y[tr], g[tr])
            p = m.predict(Xte)
            dt = time.time() - t0
            oof[nome][te] += p
            met = metricas(y[te], p, limiar)
            print(f"{fmt_tempo(dt):>12}   RMSE {met['RMSE']:.0f} D", flush=True)
            tempos.append({"modelo": nome, "repeticao": rep, "particao": dobra, "segundos": round(dt, 2),
                           "n_treino": len(tr)})
            linhas.append({"modelo": nome, "repeticao": rep, "particao": dobra,
                           "n_treino": len(tr), "n_validacao": len(te), **met})
            if bp:
                params.append({"modelo": nome, "repeticao": rep, "particao": dobra,
                               **limpar_params(bp)})
        prog.passo()
    previsoes = pd.DataFrame({"pdb_id": ids, "dipolo_D": y})
    for nome in modelos:
        previsoes[nome] = oof[nome] / cont
    return pd.DataFrame(linhas), pd.DataFrame(params), previsoes, pd.DataFrame(tempos)


def _clone(est):
    from sklearn.base import clone
    return clone(est)


def resumo_cv(df):
    g = df.groupby("modelo", sort=False)[METRICAS]
    media, dp = g.mean(), g.std()
    out = pd.DataFrame(index=media.index)
    for m in METRICAS:
        out[m] = media[m]
        out[m + "_dp"] = dp[m]
    return out


def comparar_com_b1(df):
    """Para cada modelo: diferença média de RMSE em relação ao B1 e em quantas partições ganhou."""
    piv = df.pivot_table(index=["repeticao", "particao"], columns="modelo", values="RMSE")
    linhas = []
    for nome in piv.columns:
        if nome in ("B0_media", "B1_tamanho"):
            continue
        d = piv[nome] - piv["B1_tamanho"]       # negativo = melhor que B1
        linhas.append({"modelo": nome, "dif_RMSE_vs_B1": d.mean(),
                       "ganhou_de_B1_em": f"{int((d < 0).sum())}/{len(d)} partições"})
    return pd.DataFrame(linhas)


def t_corrigido(d, razao):
    """Teste t corrigido para CV repetida (Nadeau e Bengio, 2003; Bouckaert e Frank, 2004).
    d: diferenças por partição (k*r valores); razao: n_validacao / n_treino.
    Devolve (média, IC95 inferior, IC95 superior, valor-p bilateral)."""
    d = np.asarray(d, float)
    n = len(d)
    media = float(d.mean())
    var = float(d.var(ddof=1)) if n > 1 else 0.0
    ep = np.sqrt((1.0 / n + razao) * var)
    if ep == 0:
        return media, media, media, (0.0 if media != 0 else 1.0)
    tc = dist_t.ppf(0.975, n - 1)
    p = float(2 * dist_t.sf(abs(media / ep), n - 1))
    return media, media - tc * ep, media + tc * ep, p


def comparar_com_baselines(df):
    """CV: cada modelo contra cada baseline MAIS SIMPLES que ele (B2 contra B0 e B1, etc.).
    Diferença = modelo - baseline (negativo = modelo melhor), por partição, com IC 95% e valor-p
    do teste t corrigido para CV repetida."""
    rmse = df.pivot_table(index=["repeticao", "particao"], columns="modelo", values="RMSE")
    mae = df.pivot_table(index=["repeticao", "particao"], columns="modelo", values="MAE")
    razao = float(df["n_validacao"].mean() / df["n_treino"].mean()) if "n_validacao" in df else 0.25
    linhas = []
    for nome in rmse.columns:
        for base in BASELINES:
            if base not in rmse.columns or nome == base:
                continue
            if nome in BASELINES and BASELINES.index(nome) < BASELINES.index(base):
                continue                      # só compara um baseline com os mais simples que ele
            d, dm = rmse[nome] - rmse[base], mae[nome] - mae[base]
            med, lo, hi, p = t_corrigido(d, razao)
            medm, lom, him, pm = t_corrigido(dm, razao)
            linhas.append({"modelo": nome, "baseline": base,
                           "dif_RMSE_D": med, "ic95_inf": lo, "ic95_sup": hi, "p_valor": p,
                           "dif_MAE_D": medm, "dif_MAE_ic95_inf": lom, "dif_MAE_ic95_sup": him,
                           "p_valor_MAE": pm, "supera": bool(hi < 0),
                           "particoes_vencidas_RMSE": int((d < 0).sum()), "n_particoes": len(d)})
    return pd.DataFrame(linhas)


def quadro_baselines(comp, chave_dif="dif_RMSE_D", texto=None):
    """Tabela modelo x baseline para imprimir."""
    q = {}
    for _, r in comp.iterrows():
        q.setdefault(r["modelo"], {})[r["baseline"]] = texto(r) if texto else f"{r[chave_dif]:+.1f}"
    return pd.DataFrame(q).T.reindex(columns=[b for b in BASELINES if b in set(comp["baseline"])]).fillna("")


def importancias(treino, modelos, grupos):
    """Ajusta RF e Ridge em TODO o treino (sem tocar no teste) e lista o que mais pesa."""
    y = treino["dipolo_D"]
    g = treino["grupo"].to_numpy()
    saida = []
    cols, est, grade = modelos["RandomForest"]
    print("  Random Forest em todo o treino...", flush=True)
    rf, _ = ajustar(_clone(est), grade, treino[cols], y, g)
    for c, v in zip(cols, rf.feature_importances_):
        saida.append({"modelo": "RandomForest", "feature": c, "valor": float(v)})
    cols, est, grade = modelos["Ridge"]
    rd, _ = ajustar(_clone(est), grade, treino[cols], y, g)
    coef = rd.regressor_.named_steps["m"].coef_
    for c, v in zip(cols, coef):
        saida.append({"modelo": "Ridge_coef_padronizado", "feature": c, "valor": float(v)})
    return pd.DataFrame(saida)


# --------------------------------------------------------------------------
# Modo final (usa o teste UMA vez)
# --------------------------------------------------------------------------
def bootstrap_ic(y, p, limiar, n=1000):
    rng = np.random.default_rng(SEMENTE)
    ac = {m: [] for m in METRICAS}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        r = metricas(y[i], p[i], limiar)
        for m in METRICAS:
            ac[m].append(r[m])
    return {m: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
            if not np.all(np.isnan(v)) else (float("nan"), float("nan"))
            for m, v in ac.items()}


def comparar_pareado(y, preds, nomes, n=N_BOOT_PAREADO):
    """Teste: diferença PAREADA de RMSE e MAE (modelo - baseline) com IC 95% por bootstrap.
    Em cada reamostragem as MESMAS proteínas entram para os dois modelos; assim a variação
    entre proteínas (algumas são difíceis para todos) se cancela e a comparação fica justa."""
    y = np.asarray(y, float)
    rng = np.random.default_rng(SEMENTE)
    e2 = {m: (np.asarray(preds[m], float) - y) ** 2 for m in nomes}
    ea = {m: np.abs(np.asarray(preds[m], float) - y) for m in nomes}
    boot_rmse = {m: [] for m in nomes}
    boot_mae = {m: [] for m in nomes}
    feitos = 0
    while feitos < n:                              # em blocos, para não estourar a memória
        b = min(500, n - feitos)
        idx = rng.integers(0, len(y), (b, len(y)))
        for m in nomes:
            boot_rmse[m].append(np.sqrt(e2[m][idx].mean(axis=1)))
            boot_mae[m].append(ea[m][idx].mean(axis=1))
        feitos += b
    boot_rmse = {m: np.concatenate(v) for m, v in boot_rmse.items()}
    boot_mae = {m: np.concatenate(v) for m, v in boot_mae.items()}
    rmse = {m: float(np.sqrt(e2[m].mean())) for m in nomes}
    mae = {m: float(ea[m].mean()) for m in nomes}
    linhas = []
    for nome in nomes:
        for base in BASELINES:
            if base not in nomes or nome == base:
                continue
            if nome in BASELINES and BASELINES.index(nome) < BASELINES.index(base):
                continue
            d = boot_rmse[nome] - boot_rmse[base]
            dm = boot_mae[nome] - boot_mae[base]
            lo, hi = np.percentile(d, [2.5, 97.5])
            lom, him = np.percentile(dm, [2.5, 97.5])
            linhas.append({"modelo_a": nome, "modelo_b": base,
                           "dif_RMSE_D": rmse[nome] - rmse[base], "ic95_inf": lo, "ic95_sup": hi,
                           "dif_MAE_D": mae[nome] - mae[base], "dif_MAE_ic95_inf": lom, "dif_MAE_ic95_sup": him,
                           "frac_boot_nao_melhor": float((d >= 0).mean()),
                           "supera": bool(hi < 0), "n_boot": n})
    return pd.DataFrame(linhas)


def estimar_final(modelos, pasta_res, n_treino, sufixo=""):
    """Estimativa grosseira do tempo do --final a partir dos tempos medidos na CV:
    mais ajustes (5 partições internas em vez de 3) e ~25% mais dados que cada partição da CV."""
    arq = pasta_res / f"tempos_modelos_cv{sufixo}.csv"
    if not arq.exists():
        return {}
    t = pd.read_csv(arq)
    est = {}
    for nome, (_, _, grade) in modelos.items():
        tm = t[t.modelo == nome]
        if len(tm):
            fator_aj = n_ajustes(grade, 5) / n_ajustes(grade, 3)
            fator_n = n_treino / tm["n_treino"].mean()
            est[nome] = tm["segundos"].mean() * fator_aj * fator_n
    return est


def rodar_final(treino, teste, modelos, limiar, estimativas=None):
    y_tr, y_te = treino["dipolo_D"].to_numpy(), teste["dipolo_D"].to_numpy()
    g_tr = treino["grupo"].to_numpy()
    conferir_sem_vazamento(np.concatenate([g_tr, teste["grupo"].to_numpy()]),
                           np.arange(len(g_tr)), np.arange(len(g_tr), len(g_tr) + len(y_te)))
    linhas, preds, params = [], pd.DataFrame({"pdb_id": teste["pdb_id"].to_numpy(),
                                              "dipolo_D": y_te}), []
    estimativas = estimativas or {}
    if estimativas:
        tot = sum(estimativas.values())
        print(f"  Estimativa grosseira (a partir dos tempos da CV): ~{fmt_tempo(tot)}, "
              f"término ~{hora_prevista(tot)}")
    t_ini = time.time()
    for i, (nome, (cols, est, grade)) in enumerate(modelos.items(), 1):
        prev = f" (estimado ~{fmt_tempo(estimativas[nome])})" if nome in estimativas else ""
        print(f"  [{i}/{len(modelos)}] {nome:<18}{n_ajustes(grade, 5)} ajustes{prev} ...", end="", flush=True)
        t0 = time.time()
        m, bp = ajustar(_clone(est), grade, treino[cols], y_tr, g_tr, cv_interno=5)
        p = m.predict(teste[cols])
        print(f" {fmt_tempo(time.time() - t0)} | total decorrido {fmt_tempo(time.time() - t_ini)}", flush=True)
        preds[nome] = p
        met, ic = metricas(y_te, p, limiar), bootstrap_ic(y_te, p, limiar)
        linha = {"modelo": nome}
        for k in METRICAS:
            linha[k] = met[k]
            linha[k + "_ic_inf"], linha[k + "_ic_sup"] = ic[k]
        linhas.append(linha)
        if bp:
            params.append({"modelo": nome, **limpar_params(bp)})
    return pd.DataFrame(linhas), preds, pd.DataFrame(params)


# --------------------------------------------------------------------------
# Impressão e arquivos
# --------------------------------------------------------------------------
def mostrar(df, cols, titulo):
    print(f"\n{titulo}")
    with pd.option_context("display.width", 200, "display.max_columns", 30,
                           "display.float_format", "{:.3f}".format):
        print(df[cols].to_string())


def carregar(pasta, sem_divergentes):
    exigir_arquivos(pasta, ["dataset.csv", "grupos_features.json"], "Rode antes a etapa 5 (05_montar_dataset_v7.py).")
    ds = pd.read_csv(pasta / "dataset.csv")
    grupos = json.loads((pasta / "grupos_features.json").read_text())
    treino = ds[ds["particao"] == "treino"].reset_index(drop=True)
    teste = ds[ds["particao"] == "teste"].reset_index(drop=True)
    if sem_divergentes:
        n0 = len(treino)
        treino = treino[treino["divergente"] == 0].reset_index(drop=True)
        print(f"Sensibilidade: removidas {n0 - len(treino)} proteínas divergentes do treino.")
    limiar = float(treino["dipolo_D"].quantile(0.75))
    return treino, teste, grupos, limiar


def imprimir_veredito_cv(comp_b):
    print("\nComparação com os baselines na CV: diferença média de RMSE em Debye [IC 95% do teste t "
          "corrigido]\n(negativo = melhor que o baseline)")
    q = quadro_baselines(comp_b, texto=lambda r: f"{r['dif_RMSE_D']:+.1f} [{r['ic95_inf']:+.1f}; {r['ic95_sup']:+.1f}]")
    sup = {m: ("sim" if g["supera"].all() else "não")
           for m, g in comp_b.groupby("modelo", sort=False) if m not in BASELINES}
    q["supera os 3 baselines?"] = pd.Series(sup)
    print(q.fillna("").to_string())
    print("('supera' = o IC 95% fica inteiro abaixo de zero contra B0, B1 e B2. Teste t corrigido para CV\n"
          " repetida (Nadeau e Bengio, 2003): as partições se sobrepõem, por isso a variância é inflada.\n"
          " Valores-p e partições vencidas em cv_comparacao_baselines.csv. A conclusão final vem do teste.)")


def imprimir_veredito_teste(cp):
    print("\nComparação PAREADA com os baselines no teste: diferença de RMSE em Debye [IC 95%]")
    q = quadro_baselines(cp.rename(columns={"modelo_a": "modelo", "modelo_b": "baseline"}),
                         texto=lambda r: f"{r['dif_RMSE_D']:+.1f} [{r['ic95_inf']:+.1f}; {r['ic95_sup']:+.1f}]")
    sup = {m: ("sim" if g["supera"].all() else "não")
           for m, g in cp.groupby("modelo_a", sort=False) if m not in BASELINES}
    q["supera os 3 baselines?"] = pd.Series(sup)
    print(q.fillna("").to_string())
    print("('supera' = o IC 95% da diferença fica inteiro abaixo de zero contra B0, B1 e B2.\n"
          " Se o IC cruza zero, o modelo NÃO é distinguível daquele baseline com estes dados.)")


def principal(args):
    pasta = Path(args.pasta)
    saida = pasta / "resultados"
    saida.mkdir(exist_ok=True)
    treino, teste, grupos, limiar = carregar(pasta, args.sem_divergentes)
    modelos = montar_modelos(grupos, args.alvo)
    sufixo = ("_sem_divergentes" if args.sem_divergentes else "") + ("_log" if args.alvo == "log" else "")
    print(f"Treino: {len(treino)} proteínas | teste: {len(teste)} (guardado) | "
          f"'dipolo elevado' = dipolo_D >= {limiar:.0f} D (Q3 do treino)")
    if args.alvo == "log":
        print("ALVO EM LOG (sensibilidade): os modelos aprendem log(dipolo); previsões e métricas em Debye.")

    if args.final:
        print("\nATENÇÃO: isto usa o conjunto de TESTE. Faça uma única vez, "
              "depois de decidir tudo no modo CV.")
        ja = saida / f"teste_resultados{sufixo}.csv"
        if ja.exists():
            from datetime import datetime
            quando = datetime.fromtimestamp(ja.stat().st_mtime).strftime("%d/%m/%Y %H:%M")
            print(f"*** O TESTE JÁ FOI USADO: existe {ja} (gravado em {quando}). Rodar de novo só faz "
                  "sentido se nada mudou; qualquer decisão tomada depois de ver o teste precisa "
                  "ser declarada no trabalho. ***")
        if not args.sim and ler_resposta("Digite SIM para continuar: ") != "SIM":
            sair("Cancelado. O teste não foi usado.", "CANCELADO: o teste NÃO foi usado")
        with Etapa("Avaliação final no teste", "06", pasta):
            res, preds, params = rodar_final(treino, teste, modelos, limiar,
                                             estimar_final(modelos, saida, len(treino), sufixo))
        res.to_csv(saida / f"teste_resultados{sufixo}.csv", index=False)
        preds.to_csv(saida / f"predicoes_teste{sufixo}.csv", index=False)
        params.to_csv(saida / f"teste_hiperparametros{sufixo}.csv", index=False)
        mostrar(res.set_index("modelo"), METRICAS, "RESULTADO NO TESTE (uma única avaliação)")
        print("\nIntervalos de confiança de 95% (bootstrap) estão em "
              f"{saida / f'teste_resultados{sufixo}.csv'}")
        with Etapa(f"Comparação pareada com os baselines ({N_BOOT_PAREADO} reamostragens)", "06", pasta):
            cp = comparar_pareado(preds["dipolo_D"], preds, list(modelos))
        cp.to_csv(saida / f"teste_comparacao_baselines{sufixo}.csv", index=False)
        imprimir_veredito_teste(cp)
        return

    print(f"\nValidação cruzada aninhada: 5 partições x {args.repeticoes} repetições")
    with Etapa(f"Validação cruzada aninhada ({5 * args.repeticoes} partições x {len(modelos)} modelos)", "06", pasta):
        df, params, previsoes, tempos = rodar_cv(treino, modelos, limiar, args.repeticoes)
    tempos.to_csv(saida / f"tempos_modelos_cv{sufixo}.csv", index=False)
    resumo = resumo_cv(df)
    comp = comparar_com_b1(df)
    comp_b = comparar_com_baselines(df)
    if args.alvo == "log":
        imp = pd.DataFrame(columns=["modelo", "feature", "valor"])   # importâncias só no alvo em Debye
    else:
        with Etapa("Importâncias (Random Forest e Ridge em todo o treino)", "06", pasta):
            imp = importancias(treino, modelos, grupos)

    df.to_csv(saida / f"cv_por_particao{sufixo}.csv", index=False)
    resumo.to_csv(saida / f"cv_resumo{sufixo}.csv")
    comp.to_csv(saida / f"cv_comparacao_com_B1{sufixo}.csv", index=False)
    comp_b.to_csv(saida / f"cv_comparacao_baselines{sufixo}.csv", index=False)
    params.to_csv(saida / f"cv_hiperparametros{sufixo}.csv", index=False)
    previsoes.to_csv(saida / f"predicoes_cv{sufixo}.csv", index=False)
    imp.to_csv(saida / f"importancias{sufixo}.csv", index=False)

    mostrar(resumo, ["RMSE", "MAE", "R2", "Spearman", "Precisao_top25", "Recall_top25"],
            "RESULTADOS DA VALIDAÇÃO CRUZADA (média das partições; só treino)")
    mostrar(resumo, ["RMSE_dp", "MAE_dp", "R2_dp", "Spearman_dp"],
            "Desvio padrão entre partições")
    imprimir_veredito_cv(comp_b)
    if len(imp):
        top = imp[imp.modelo == "RandomForest"].nlargest(8, "valor")
        print("\nFeatures mais importantes no Random Forest (treino completo; importância por impureza, "
              "enviesada: prefira o 06c):")
        print(top[["feature", "valor"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    tm = tempos.groupby("modelo", sort=False)["segundos"].mean()
    print("\nTempo médio por partição: " + " | ".join(f"{m} {fmt_tempo(v)}" for m, v in tm.items()))
    print(f"\nArquivos salvos em {saida}/")
    print("Lembrete: o teste NÃO foi usado.")


# --------------------------------------------------------------------------
# Autoteste (dados sintéticos; nunca usa o dataset real)
# --------------------------------------------------------------------------
def autoteste():
    ok = True

    # 1) metricas(): previsão perfeita. 20 proteínas, 6 elevadas (y>=15), top 25% = 5:
    #    as 5 escolhidas são todas elevadas -> precisão 5/5 = 1 ; recall 5/6 = 0.833
    y = np.arange(1.0, 21.0)
    m = metricas(y, y, limiar=15.0)
    ok1 = (m["RMSE"] < 1e-9 and abs(m["R2"] - 1) < 1e-9 and abs(m["Spearman"] - 1) < 1e-9
           and m["Precisao_top25"] == 1.0 and abs(m["Recall_top25"] - 5 / 6) < 1e-9)
    print(f"[{'OK' if ok1 else 'ERRO'}] previsão perfeita: R2={m['R2']:.2f}, "
          f"Spearman={m['Spearman']:.2f}, precisão/recall top25 = "
          f"{m['Precisao_top25']:.2f}/{m['Recall_top25']:.2f}")

    # 2) metricas(): previsão constante (modelo da média) -> R2 = 0 e sem ranking
    m0 = metricas(y, np.full_like(y, y.mean()), limiar=15.0)
    ok2 = abs(m0["R2"]) < 1e-9 and np.isnan(m0["Spearman"]) and np.isnan(m0["Precisao_top25"])
    print(f"[{'OK' if ok2 else 'ERRO'}] previsão constante (média): R2={m0['R2']:.2f}, "
          f"Spearman e precisão ficam vazios (NaN)")

    # 3) precisão/recall na mão: 20 proteínas, 6 realmente elevadas (y>=15), top 25% = 5
    #    previsão acerta 4 dessas 5  -> precisão 4/5 = 0.8 ; recall 4/6 = 0.667
    y3 = np.arange(1.0, 21.0)
    p3 = y3.copy()
    p3[[14, 15, 16, 17, 18, 19]] = [30, 31, 32, 33, 5, 4]      # 4 elevados no topo; 2 elevados caem
    p3[0] = 29                                                   # 1 não-elevado entra no top 5
    m3 = metricas(y3, p3, limiar=15.0)
    ok3 = abs(m3["Precisao_top25"] - 0.8) < 1e-9 and abs(m3["Recall_top25"] - 4 / 6) < 1e-9
    print(f"[{'OK' if ok3 else 'ERRO'}] precisão/recall à mão: {m3['Precisao_top25']:.2f} / "
          f"{m3['Recall_top25']:.3f} (esperado 0.80 / 0.667)")

    # 4) fluxo completo em dados sintéticos: dipolo cresce com n_residuos + ruído.
    #    ATENÇÃO: os números abaixo (120 proteínas, 50 a 400 resíduos, coeficientes) são
    #    INVENTADOS só para conferir que o código funciona. Não são critério de seleção nem
    #    têm relação com o corte de tamanho do projeto (esse fica em config_projeto.json).
    rng = np.random.default_rng(0)
    n = 120
    nres = rng.integers(50, 400, n)
    carga = rng.normal(0, 8, n)
    dip = 2.0 * nres + 5.0 * rng.normal(size=n) * 10 + 100
    grupos = {"B1_tamanho": ["n_residuos"], "B2_tamanho_carga": ["n_residuos", "carga_pH7"],
              "todas": ["n_residuos", "carga_pH7", "ruido1", "ruido2"]}
    ds = pd.DataFrame({"pdb_id": [f"S{i:03d}" for i in range(n)], "n_residuos": nres,
                       "carga_pH7": carga, "ruido1": rng.normal(size=n),
                       "ruido2": rng.normal(size=n), "dipolo_D": dip,
                       "divergente": 0, "grupo": [f"g{i // 2}" for i in range(n)],
                       "particao": ["teste" if (i // 2) % 5 == 0 else "treino" for i in range(n)]})
    tr, te = ds[ds.particao == "treino"].reset_index(drop=True), ds[ds.particao == "teste"].reset_index(drop=True)
    limiar = float(tr["dipolo_D"].quantile(0.75))
    mod = montar_modelos(grupos)
    # grades pequenas só para o autoteste ser rápido
    mod["Ridge"] = (mod["Ridge"][0], mod["Ridge"][1], {"regressor__m__alpha": [0.1, 10.0]})
    mod["ElasticNet"] = (mod["ElasticNet"][0], mod["ElasticNet"][1],
                         {"regressor__m__alpha": [0.01, 0.1], "regressor__m__l1_ratio": [0.5]})
    mod["RandomForest"] = (mod["RandomForest"][0], mod["RandomForest"][1],
                           {"max_depth": [3], "min_samples_leaf": [3]})
    mod["GradientBoosting"] = (mod["GradientBoosting"][0], mod["GradientBoosting"][1],
                               {"n_estimators": [50], "max_depth": [2]})
    df, params, prev, _ = rodar_cv(tr, mod, limiar, repeticoes=1)
    res = resumo_cv(df)
    r2_b0, r2_b1 = res.loc["B0_media", "R2"], res.loc["B1_tamanho", "R2"]
    ok4 = (-0.15 < r2_b0 < 0.02 and r2_b1 > 0.7 and len(df) == 5 * len(mod)
           and res.loc["B2_tamanho_carga", "R2"] > 0.6)
    print(f"[{'OK' if ok4 else 'ERRO'}] CV em dados sintéticos: R2 B0 = {r2_b0:.2f} (esperado ~0), "
          f"B1 = {r2_b1:.2f} (esperado alto)")

    # 5) o caminho --final roda e devolve uma linha por modelo (em dados sintéticos)
    rf, pf, _ = rodar_final(tr, te, mod, limiar)
    ok5 = len(rf) == len(mod) and rf.set_index("modelo").loc["B1_tamanho", "R2"] > 0.6
    print(f"[{'OK' if ok5 else 'ERRO'}] caminho --final (sintético): {len(rf)} modelos avaliados")

    # 6) comparação pareada: modelo quase perfeito deve superar os baselines; um igual ao B1 não
    rng6 = np.random.default_rng(1)
    y6 = rng6.normal(500, 200, 300)
    pr = pd.DataFrame({"B0_media": np.full(300, y6.mean()), "B1_tamanho": y6 + rng6.normal(0, 150, 300),
                       "B2_tamanho_carga": y6 + rng6.normal(0, 140, 300)})
    pr["Bom"] = y6 + rng6.normal(0, 20, 300)
    pr["IgualB1"] = pr["B1_tamanho"]
    cp6 = comparar_pareado(y6, pr, list(pr.columns), n=1000)
    bom, igual = cp6[cp6.modelo_a == "Bom"], cp6[cp6.modelo_a == "IgualB1"]
    ok6 = (len(bom) == 3 and bom["supera"].all() and not igual[igual.modelo_b == "B1_tamanho"]["supera"].any()
           and len(cp6[cp6.modelo_a == "B2_tamanho_carga"]) == 2 and len(cp6[cp6.modelo_a == "B0_media"]) == 0)
    print(f"[{'OK' if ok6 else 'ERRO'}] comparação pareada: modelo bom supera os 3 baselines; "
          f"cópia do B1 não supera o B1")

    # 7) teste t corrigido: conta feita à mão. d = [-1,-2,-3,-4] (média -2.5, variância 1.6667),
    #    razão 0.25 -> EP = sqrt((1/4 + 0.25) * 1.6667) = 0.9129 ; t(0.975; 3) = 3.1824
    #    IC = -2.5 ± 2.9052 -> [-5.405; 0.405] (cruza zero: não supera)
    med, lo, hi, pv = t_corrigido([-1, -2, -3, -4], 0.25)
    ok7 = abs(med + 2.5) < 1e-9 and abs(lo + 5.4052) < 1e-3 and abs(hi - 0.4052) < 1e-3 and pv > 0.05
    print(f"[{'OK' if ok7 else 'ERRO'}] teste t corrigido: IC [{lo:.3f}; {hi:.3f}] (esperado [-5.405; 0.405])")

    # 8) alvo em log: o fluxo roda e as previsões voltam em Debye (positivas, na escala do alvo)
    mod_log = montar_modelos(grupos, "log")
    mod_log = {k: mod_log[k] for k in ("B0_media", "B1_tamanho", "Ridge")}
    mod_log["Ridge"] = (mod_log["Ridge"][0], mod_log["Ridge"][1], {"regressor__regressor__m__alpha": [0.1, 10.0]})
    tr_pos = tr.assign(dipolo_D=np.abs(tr["dipolo_D"]) + 1)
    df8, _, prev8, _ = rodar_cv(tr_pos, mod_log, limiar, repeticoes=1)
    ok8 = (prev8["Ridge"] > 0).all() and abs(np.log(prev8["B0_media"].mean()) - np.log(tr_pos["dipolo_D"]).mean()) < 0.5
    print(f"[{'OK' if ok8 else 'ERRO'}] alvo em log: {len(df8)} ajustes, previsões positivas e em Debye")

    print("\nAutoteste passou." if all([ok1, ok2, ok3, ok4, ok5, ok6, ok7, ok8]) else "\nAutoteste FALHOU.")


if __name__ == "__main__":
    iniciar_registro(__file__)
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--autoteste", action="store_true")
    ap.add_argument("--final", action="store_true", help="usa o TESTE (uma vez só)")
    ap.add_argument("--sim", action="store_true", help="pula a confirmação do --final")
    ap.add_argument("--sem-divergentes", action="store_true",
                    help="sensibilidade: remove do treino as proteínas divergentes")
    ap.add_argument("--repeticoes", type=int, default=3, help="repetições da CV de fora")
    ap.add_argument("--alvo", choices=["D", "log"], default="D",
                    help="D = dipolo em Debye (padrão); log = sensibilidade com log(dipolo)")
    ap.add_argument("--pasta", default=".", help="pasta com dataset.csv e grupos_features.json")
    args = ap.parse_args()
    if modo_interativo():
        print("Etapa 6: baselines e modelos.")
        args.pasta = perguntar_pasta("Pasta do projeto (onde estão dipolos.csv, dataset.csv etc.)", args.pasta)
        modo = perguntar_opcao("O que fazer?", [
            ("cv", "validação cruzada no TREINO (o teste não é usado)  [faça primeiro]"),
            ("autoteste", "autoteste com dados sintéticos (rápido; confere o código)"),
            ("final", "avaliação FINAL no TESTE (uma única vez, no fim de tudo)")], "cv")
        args.autoteste, args.final = modo == "autoteste", modo == "final"
        if modo == "cv":
            args.repeticoes = perguntar_numero(
                "Quantas repetições da CV? (1 = rápido, para medir o tempo; 3 = padrão; 5 = mais estável)",
                3, int, 1, 20)
        if modo != "autoteste":
            args.sem_divergentes = perguntar_sim_nao(
                "Tirar do treino as proteínas divergentes (análise de sensibilidade)?", False)
            args.alvo = perguntar_opcao("Alvo dos modelos?", [
                ("D", "dipolo em Debye  [principal]"),
                ("log", "log(dipolo), previsões voltam para Debye  [análise de sensibilidade]")], "D")
    autoteste() if args.autoteste else principal(args)
