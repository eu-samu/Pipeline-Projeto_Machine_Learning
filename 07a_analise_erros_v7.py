"""
Etapa 7a: análise dos erros no conjunto de TESTE (o teste já foi usado no --final; aqui só se
mede ONDE os modelos erram, sem treinar nem escolher nada).

Para que serve: gera, de forma reproduzível, os números da seção "Onde os modelos erram" do
mini-artigo (RMSE e viés por faixa de dipolo real, peso dos maiores erros e grupos de proteínas
que concentram os erros).

Lê (na pasta do projeto):
  resultados/predicoes_teste.csv   (etapa 6, --final): dipolo real e previsto por modelo
  dataset.csv                      (etapa 5): grupo de sequência (MMseqs2) e partição de cada proteína

Grava em resultados/ :
  erros_resumo.csv          por modelo: RMSE, MAE, viés médio (previsto - real), fração da soma dos
                            erros quadráticos (SEQ) devida ao 1% de maiores erros
  erros_por_faixa.csv       por faixa de dipolo real e modelo: n, RMSE, MAE e viés
  erros_por_grupo.csv       por grupo de sequência do teste e modelo: n, dipolo real mediano,
                            previsão mediana, fração da SEQ do modelo devida ao grupo
  erros_sem_grupo.csv       RMSE e MAE de cada modelo retirando o grupo que mais concentra erros
                            (só para entender os erros; NÃO é usado para escolher modelo)

Por que nada disso muda o resultado principal: esta análise é feita DEPOIS do teste e serve para
interpretar os erros. Os modelos, os hiperparâmetros e o critério de "supera os baselines" já
foram fixados antes (etapa 6). Os arquivos acima têm nomes próprios e o 07c não os lê, então
rodar o 07a não altera nenhuma figura.

Faixas de dipolo real: <= 300, 300-500, 500-Q3, Q3-1000, 1000-1500, > 1500 D, onde Q3 é o
3º quartil do dipolo no TREINO (o mesmo limiar de "dipolo elevado" da etapa 6; ~741 D).

Como usar:
  python3 07a_analise_erros_v7.py --autoteste   # confere as contas com dados inventados
  python3 07a_analise_erros_v7.py               # pergunta a pasta do projeto
  python3 07a_analise_erros_v7.py --pasta .     # sem perguntas

Registro: cada execução grava logs/registro_<script>_<data_hora>.txt com tudo o que apareceu
na tela (perguntas, respostas, avisos e erros), com data e hora em cada linha.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from util_execucao_v7 import (Etapa, confirmar, exigir_arquivos, iniciar_registro, modo_interativo,
                              perguntar_pasta, sair)

MODELOS = ["B0_media", "B1_tamanho", "B2_tamanho_carga", "Ridge", "ElasticNet",
           "RandomForest", "GradientBoosting"]
NOMES = {"B0_media": "B0", "B1_tamanho": "B1", "B2_tamanho_carga": "B2", "Ridge": "Ridge",
         "ElasticNet": "ElasticNet", "RandomForest": "RF", "GradientBoosting": "GB"}
FRACAO_MAIORES = 0.01      # "1% de maiores erros"
N_GRUPOS_MOSTRAR = 5       # grupos com maior concentração de erros mostrados na tela


# --------------------------------------------------------------------------
# Contas (separadas da leitura de arquivos para poderem ser testadas)
# --------------------------------------------------------------------------
def rmse(e):
    return float(np.sqrt(np.mean(np.square(e)))) if len(e) else float("nan")


def mae(e):
    return float(np.mean(np.abs(e))) if len(e) else float("nan")


def fracao_seq_maiores(e, fracao=FRACAO_MAIORES):
    """Fração da soma dos erros quadráticos devida aos maiores |erros| (pelo menos 1 proteína)."""
    q = np.sort(np.square(np.asarray(e, float)))[::-1]
    k = max(1, int(round(fracao * len(q))))
    return float(q[:k].sum() / q.sum()) if q.sum() > 0 else float("nan")


def faixas(q3):
    """Limites e rótulos das faixas de dipolo real (D)."""
    lim = [-np.inf, 300, 500, q3, 1000, 1500, np.inf]
    rot = ["<= 300", "300-500", f"500-{q3:.0f}", f"{q3:.0f}-1000", "1000-1500", "> 1500"]
    return lim, rot


def resumo(df, modelos):
    linhas = []
    for m in modelos:
        e = df[m].to_numpy() - df["dipolo_D"].to_numpy()
        linhas.append({"modelo": m, "n": len(e), "RMSE_D": rmse(e), "MAE_D": mae(e),
                       "vies_medio_D": float(e.mean()),
                       "fracao_SEQ_1pct_maiores": fracao_seq_maiores(e)})
    return pd.DataFrame(linhas)


def por_faixa(df, modelos, q3):
    lim, rot = faixas(q3)
    fx = pd.cut(df["dipolo_D"], lim, labels=rot, right=True)
    linhas = []
    for r in rot:
        sub = df[fx == r]
        for m in modelos:
            e = sub[m].to_numpy() - sub["dipolo_D"].to_numpy()
            linhas.append({"faixa_D": r, "modelo": m, "n": len(sub), "RMSE_D": rmse(e),
                           "MAE_D": mae(e), "vies_medio_D": float(e.mean()) if len(e) else np.nan})
    return pd.DataFrame(linhas)


def por_grupo(df, modelos):
    """Fração da SEQ de cada modelo devida a cada grupo de sequência."""
    linhas = []
    seq_total = {m: float(np.square(df[m] - df["dipolo_D"]).sum()) for m in modelos}
    for g, sub in df.groupby("grupo"):
        d = {"grupo": g, "n": len(sub), "dipolo_real_mediano_D": float(sub["dipolo_D"].median()),
             "dipolo_real_max_D": float(sub["dipolo_D"].max()),
             "pdb_ids": " ".join(sorted(sub["pdb_id"]))}
        for m in modelos:
            seq = float(np.square(sub[m] - sub["dipolo_D"]).sum())
            d[f"prev_mediana_{m}"] = float(sub[m].median())
            d[f"fracao_SEQ_{m}"] = seq / seq_total[m] if seq_total[m] > 0 else np.nan
        linhas.append(d)
    t = pd.DataFrame(linhas)
    cols = [f"fracao_SEQ_{m}" for m in modelos]
    t["fracao_SEQ_maxima"] = t[cols].max(axis=1)
    return t.sort_values("fracao_SEQ_maxima", ascending=False).reset_index(drop=True)


def sem_grupo(df, modelos, grupo):
    sub = df[df["grupo"] != grupo]
    linhas = []
    for m in modelos:
        e = sub[m].to_numpy() - sub["dipolo_D"].to_numpy()
        linhas.append({"modelo": m, "grupo_retirado": grupo, "n": len(sub),
                       "RMSE_D": rmse(e), "MAE_D": mae(e)})
    return pd.DataFrame(linhas)


# --------------------------------------------------------------------------
# Autoteste
# --------------------------------------------------------------------------
def autoteste():
    ok_geral = True

    def conf(cond, txt):
        nonlocal ok_geral
        ok_geral &= bool(cond)
        print(f"[{'OK' if cond else 'ERRO'}] {txt}")

    # 1) RMSE e MAE à mão: erros 3 e -4 -> RMSE = sqrt(12.5) = 3.5355 ; MAE = 3.5
    e = np.array([3.0, -4.0])
    conf(abs(rmse(e) - np.sqrt(12.5)) < 1e-12 and abs(mae(e) - 3.5) < 1e-12,
         f"RMSE = {rmse(e):.4f} (esperado 3.5355) e MAE = {mae(e):.2f} (esperado 3.50)")

    # 2) 1% de maiores erros em 100 proteínas: 1 erro de 10 e 99 de 1 -> 100 / (100 + 99)
    e = np.array([10.0] + [1.0] * 99)
    f = fracao_seq_maiores(e)
    conf(abs(f - 100 / 199) < 1e-12, f"fração da SEQ do 1% maior = {f:.4f} (esperado 0.5025)")

    # 3) Faixas: 300 fica em "<= 300"; 301 em "300-500"; 741 em "500-741"; 1600 em "> 1500"
    df = pd.DataFrame({"pdb_id": list("abcd"), "grupo": [1, 1, 2, 2],
                       "dipolo_D": [300.0, 301.0, 741.0, 1600.0], "M": [310.0, 301.0, 741.0, 1000.0]})
    t = por_faixa(df, ["M"], 741.0)
    n = dict(zip(t["faixa_D"], t["n"]))
    conf(n["<= 300"] == 1 and n["300-500"] == 1 and n["500-741"] == 1 and n["> 1500"] == 1,
         f"faixas: {n}")
    v = t.set_index("faixa_D").loc["> 1500", "vies_medio_D"]
    conf(abs(v + 600) < 1e-12, f"viés na faixa > 1500 = {v:.0f} (esperado -600)")

    # 4) Grupos: erros só no grupo 2 (0 e -600) -> grupo 2 tem fração 1 da SEQ (o grupo 1 tem
    #    erro 10 e 0 -> SEQ 100; total 100 + 360000)
    g = por_grupo(df, ["M"])
    conf(g.loc[0, "grupo"] == 2 and abs(g.loc[0, "fracao_SEQ_M"] - 360000 / 360100) < 1e-12,
         f"grupo que mais concentra erros = {g.loc[0, 'grupo']} (esperado 2), "
         f"fração = {g.loc[0, 'fracao_SEQ_M']:.4f} (esperado 0.9997)")

    # 5) Sem o grupo 2 sobram os erros 10 e 0 -> RMSE = sqrt(50)
    s = sem_grupo(df, ["M"], 2)
    conf(abs(s.loc[0, "RMSE_D"] - np.sqrt(50)) < 1e-12 and s.loc[0, "n"] == 2,
         f"RMSE sem o grupo 2 = {s.loc[0, 'RMSE_D']:.4f} (esperado 7.0711), n = {s.loc[0, 'n']}")

    print("\nAutoteste:", "tudo certo." if ok_geral else "HÁ ERROS (veja acima).")
    if not ok_geral:
        sair("Autoteste falhou.", "TERMINOU COM ERRO no autoteste")


# --------------------------------------------------------------------------
# Execução sobre os arquivos do projeto
# --------------------------------------------------------------------------
def principal(pasta):
    pasta = Path(pasta)
    exigir_arquivos(pasta, ["resultados/predicoes_teste.csv", "dataset.csv"],
                    "Rode antes a etapa 5 e a etapa 6 com --final (opção 3 do menu).")
    pred = pd.read_csv(pasta / "resultados/predicoes_teste.csv")
    ds = pd.read_csv(pasta / "dataset.csv", usecols=["pdb_id", "particao", "grupo", "dipolo_D"])

    modelos = [m for m in MODELOS if m in pred.columns]
    if not modelos:
        sair("predicoes_teste.csv não tem colunas de modelos conhecidas.")
    faltam = [m for m in MODELOS if m not in pred.columns]

    treino = ds[ds["particao"] == "treino"]
    q3 = float(treino["dipolo_D"].quantile(0.75))
    df = pred.merge(ds[["pdb_id", "grupo", "particao"]], on="pdb_id", how="left")

    sem_par = int(df["grupo"].isna().sum())
    fora_teste = int((df["particao"] != "teste").sum()) - sem_par
    confirmar({"pasta do projeto": str(pasta.resolve()),
               "proteínas de teste em predicoes_teste.csv": len(pred),
               "modelos encontrados": ", ".join(NOMES[m] for m in modelos),
               "modelos ausentes": ", ".join(faltam) if faltam else "nenhum",
               "Q3 do dipolo no treino (limiar das faixas)": f"{q3:.1f} D",
               "grupos de teste": df["grupo"].nunique()})
    if sem_par:
        sair(f"{sem_par} proteínas de predicoes_teste.csv não estão no dataset.csv. "
             "Os dois arquivos são da mesma execução?")
    if fora_teste:
        print(f"*** AVISO: {fora_teste} proteínas de predicoes_teste.csv estão marcadas como treino "
              "no dataset.csv. Confira se os arquivos são da mesma execução.")
    dif = (df["dipolo_D"] - pred["dipolo_D"]).abs().max()

    saida = pasta / "resultados"
    saida.mkdir(exist_ok=True)
    pd.options.display.width = 140

    with Etapa("análise de erros no teste", "07a", pasta):
        # 1) Resumo
        r = resumo(df, modelos)
        r.to_csv(saida / "erros_resumo.csv", index=False)
        print("\n1) Resumo por modelo (erro = previsto - real)")
        t = r.copy()
        t["modelo"] = t["modelo"].map(NOMES)
        t["fracao_SEQ_1pct_maiores"] = (100 * t["fracao_SEQ_1pct_maiores"]).round(1).astype(str) + "%"
        print(t.round(1).to_string(index=False))
        print("   (fracao_SEQ_1pct_maiores: parte da soma dos erros quadráticos que vem do 1% de "
              "proteínas com maior erro)")

        # 2) Por faixa
        f = por_faixa(df, modelos, q3)
        f.to_csv(saida / "erros_por_faixa.csv", index=False)
        print(f"\n2) RMSE por faixa de dipolo real (D); limiar Q3 do treino = {q3:.0f} D")
        piv = f.pivot(index="faixa_D", columns="modelo", values="RMSE_D")
        piv = piv.loc[f["faixa_D"].unique(), modelos].rename(columns=NOMES)
        piv.insert(0, "n", f.drop_duplicates("faixa_D").set_index("faixa_D")["n"])
        print(piv.round(0).astype("Int64").to_string())
        print("\n   Viés médio por faixa (previsto - real; positivo = superestima)")
        pv = f.pivot(index="faixa_D", columns="modelo", values="vies_medio_D")
        pv = pv.loc[f["faixa_D"].unique(), modelos].rename(columns=NOMES)
        print(pv.round(0).astype("Int64").to_string())

        # 3) Grupos que concentram erros
        g = por_grupo(df, modelos)
        g.to_csv(saida / "erros_por_grupo.csv", index=False)
        print(f"\n3) Grupos de sequência do teste que mais concentram erros "
              f"(os {N_GRUPOS_MOSTRAR} primeiros de {len(g)})")
        for _, lin in g.head(N_GRUPOS_MOSTRAR).iterrows():
            print(f"\n   Grupo {lin['grupo']}: {lin['n']} proteínas | dipolo real mediano "
                  f"{lin['dipolo_real_mediano_D']:.0f} D (máx. {lin['dipolo_real_max_D']:.0f} D)")
            print("   " + "  ".join(f"{NOMES[m]}: prev. mediana {lin[f'prev_mediana_{m}']:.0f} D, "
                                    f"{100 * lin[f'fracao_SEQ_{m}']:.0f}% da SEQ" for m in modelos))
            ids = lin["pdb_ids"].split()
            print("   Entradas: " + " ".join(ids[:20]) + (" ..." if len(ids) > 20 else ""))

        # 4) Sem o grupo que mais concentra erros
        g0 = g.loc[0, "grupo"]
        s = sem_grupo(df, modelos, g0)
        s.to_csv(saida / "erros_sem_grupo.csv", index=False)
        print(f"\n4) Sem o grupo {g0} ({int(g.loc[0, 'n'])} proteínas): RMSE e MAE no restante do teste")
        u = s.copy()
        u["modelo"] = u["modelo"].map(NOMES)
        print(u[["modelo", "n", "RMSE_D", "MAE_D"]].round(1).to_string(index=False))
        print("   Atenção: análise feita DEPOIS do teste, só para entender os erros. "
              "Não serve para escolher modelo.")

    if dif > 1e-6:
        print(f"\n*** AVISO: o dipolo de predicoes_teste.csv difere do dataset.csv em até {dif:.3g} D.")
    print("\nArquivos gravados em resultados/: erros_resumo.csv, erros_por_faixa.csv, "
          "erros_por_grupo.csv, erros_sem_grupo.csv")


if __name__ == "__main__":
    iniciar_registro(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", default=".")
    ap.add_argument("--autoteste", action="store_true")
    args = ap.parse_args()
    if args.autoteste:
        autoteste()
    else:
        if modo_interativo():
            print("Etapa 7a: análise dos erros no conjunto de teste (só mede; o teste já foi usado no --final).")
            args.pasta = perguntar_pasta("Pasta do projeto (onde estão dataset.csv e resultados/)", args.pasta)
        principal(args.pasta)
