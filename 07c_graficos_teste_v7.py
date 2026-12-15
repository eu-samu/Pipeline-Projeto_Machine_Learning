"""
Etapa 7c: gráficos do conjunto de TESTE (o teste já foi usado no --final; aqui só se desenha).

Lê (na pasta do projeto):
  dataset.csv
  resultados/predicoes_teste.csv, resultados/teste_resultados.csv   (etapa 6, --final)
  resultados/teste_comparacao_baselines.csv                          (etapa 6, --final)
  resultados/teste_comparacao_pareada.csv                            (etapa 7a; opcional: se não
                                                                      existir, a fig08 usa o arquivo acima)
Grava em figuras/ :
  fig07_teste_previsto_real.png   previsto x real no teste (B1 e Elastic Net)
  fig08_teste_rmse_diferencas.png RMSE no teste com IC de 95% e diferença pareada contra o B1
  fig09_teste_contra_baselines.png diferença pareada de RMSE de cada modelo contra B0, B1 e B2
                                  (o critério do professor: o modelo só se justifica se superar
                                  os três; marcador cheio = IC 95% exclui zero)

Cores: cinza = baselines | azul = lineares regularizados | laranja = árvores

Precisa de matplotlib:  pip install matplotlib

Como usar:
  python3 07c_graficos_teste_v7.py

Registro: cada execução grava logs/registro_<script>_<data_hora>.txt com tudo o que apareceu
na tela (perguntas, respostas, progresso, avisos e erros), com data e hora em cada linha.
"""
import argparse
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from util_execucao_v7 import (Etapa, Progresso, confirmar, exigir_arquivos, exigir_config, fmt_tempo,
                              gravar_config, hora_prevista, iniciar_registro, ler_config,
                              ler_resposta, modo_interativo, pasta_pdb_padrao, perguntar_numero,
                              perguntar_opcao, perguntar_pasta, perguntar_sim_nao, perguntar_texto,
                              rodar_com_relogio, sair)

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
CINZA, AZUL, LARANJA = "#8d8c86", "#2a78d6", "#d4721c"

NOMES = {"B0_media": "B0 (média)", "B1_tamanho": "B1 (tamanho)",
         "B2_tamanho_carga": "B2 (tamanho + carga)", "Ridge": "Ridge",
         "ElasticNet": "Elastic Net", "RandomForest": "Random Forest",
         "GradientBoosting": "Gradient Boosting"}
COR_MODELO = {"B0_media": CINZA, "B1_tamanho": CINZA, "B2_tamanho_carga": CINZA,
              "Ridge": AZUL, "ElasticNet": AZUL, "RandomForest": LARANJA,
              "GradientBoosting": LARANJA}
LEGENDA_GRUPOS = [("Baselines", CINZA), ("Lineares regularizados", AZUL), ("Árvores", LARANJA)]


def pt(x, casas=2):
    return f"{x:.{casas}f}".replace(".", ",").replace("-", "−")


def estilo():
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})


def eixo(ax, grade="y"):
    ax.set_facecolor(SURF)
    ax.grid(axis=grade, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)


def rodape(fig, texto, chars):
    linhas = textwrap.wrap(texto, chars)
    fig.text(0.01, 0.01, "\n".join(linhas), fontsize=8.5, color=INK2, va="bottom", linespacing=1.4)
    return 0.012 + 0.032 * len(linhas)


def salvar(fig, caminho):
    fig.savefig(caminho, facecolor=SURF, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"  salvo {caminho}")


def fig07(pred, res, q3, saida, max_treino):
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.2), facecolor=SURF, sharex=True, sharey=True)
    y = pred["dipolo_D"].to_numpy()
    lim = max(y.max(), pred[["B1_tamanho", "ElasticNet"]].max().max()) * 1.06
    i_ext = int(np.argmax(y))
    for ax, m in zip(axs, ("B1_tamanho", "ElasticNet")):
        eixo(ax, "both")
        p = pred[m].to_numpy()
        top = y >= q3
        ax.plot([0, lim], [0, lim], color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.scatter(y[~top], p[~top], s=34, color=CINZA, edgecolor=SURF, linewidth=0.8,
                   label="Demais", zorder=2)
        ax.scatter(y[top], p[top], s=34, color=AZUL, edgecolor=SURF, linewidth=0.8,
                   label="Quartil superior (real)", zorder=3)
        ax.annotate(pred["pdb_id"][i_ext], (y[i_ext], p[i_ext]), xytext=(-52, 12),
                    textcoords="offset points", fontsize=9, color=INK2,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_aspect("equal")
        ax.set_xlabel("Dipolo real (Debye)")
        r = res.set_index("modelo").loc[m]
        ax.set_title(f"{NOMES[m]}  ·  RMSE {r['RMSE']:.0f} D  ·  R² {pt(r['R2'])}",
                     loc="left", fontsize=11)
    axs[0].set_ylabel("Dipolo previsto (Debye)")
    axs[0].legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK2, handletextpad=0.3)
    acima = (f", acima do máximo do treino ({y[i_ext]:.0f} D contra {max_treino:.0f} D): o modelo "
             "precisa extrapolar" if y[i_ext] > max_treino else "")
    base = rodape(fig, f"Conjunto de teste ({len(y)} proteínas), usado uma única vez. "
                  f"Linha tracejada: previsão perfeita. Em azul, o quartil superior real (limiar Q3 do "
                  f"treino = {q3:.0f} D). A proteína rotulada é a de maior dipolo real{acima}.", 150)
    fig.tight_layout(rect=(0, base, 1, 1))
    salvar(fig, saida / "fig07_teste_previsto_real.png")


def fig08(res, comp, saida, n_teste):
    res = res.set_index("modelo")
    ordem = [m for m in NOMES if m in res.index]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.8), facecolor=SURF)

    eixo(a, "x")
    for i, m in enumerate(ordem):
        r = res.loc[m]
        a.plot([r["RMSE_ic_inf"], r["RMSE_ic_sup"]], [i, i], color=COR_MODELO[m], lw=2.2,
               solid_capstyle="round", zorder=2)
        a.scatter([r["RMSE"]], [i], s=60, color=COR_MODELO[m], edgecolor=SURF, linewidth=1.2, zorder=3)
        a.text(r["RMSE"], i - 0.33, f"{r['RMSE']:.0f}", ha="center", fontsize=8.5, color=INK2)
    a.set_yticks(range(len(ordem)))
    a.set_yticklabels([NOMES[m] for m in ordem])
    a.set_ylim(-0.75, len(ordem) - 0.4)   # folga embaixo para o rótulo da linha de baixo
    a.set_xlabel("RMSE no teste (Debye; menor é melhor)")
    a.set_title("RMSE e intervalo de 95%", loc="left", fontsize=11)

    eixo(b, "x")
    c = comp[comp["modelo_b"] == "B1_tamanho"].copy()
    c["ordem"] = c["modelo_a"].map({m: i for i, m in enumerate(NOMES)})
    c = c.sort_values("ordem")
    for i, (_, r) in enumerate(c.iterrows()):
        m = r["modelo_a"]
        distingue = (r["ic95_sup"] < 0) or (r["ic95_inf"] > 0)
        b.plot([r["ic95_inf"], r["ic95_sup"]], [i, i], color=COR_MODELO[m], lw=2.2,
               solid_capstyle="round", zorder=2)
        b.scatter([r["dif_RMSE_D"]], [i], s=60, zorder=3, linewidth=1.6,
                  facecolor=COR_MODELO[m] if distingue else SURF, edgecolor=COR_MODELO[m])
        v = r["dif_RMSE_D"]
        b.text(v, i - 0.33, ("+" if round(v) > 0 else "") + pt(v, 0), ha="center", fontsize=8.5,
               color=INK2, zorder=4, bbox=dict(facecolor=SURF, edgecolor="none", pad=1))
    b.axvline(0, color=INK2, lw=1)
    b.set_ylim(-0.75, len(c) - 0.4)
    b.set_yticks(range(len(c)))
    b.set_yticklabels([NOMES[m] for m in c["modelo_a"]])
    b.set_xlabel("Diferença de RMSE contra o B1 (Debye)\n← melhor que o B1  |  pior que o B1 →")
    b.set_title("Diferença pareada contra o B1 e IC de 95%", loc="left", fontsize=11)

    h = [Line2D([0], [0], marker="o", ls="", color=c_, markersize=7, label=n)
         for n, c_ in LEGENDA_GRUPOS]
    h += [Line2D([0], [0], marker="o", ls="", markerfacecolor=INK2, markeredgecolor=INK2,
                 color=INK2, markersize=7, label="IC exclui zero"),
          Line2D([0], [0], marker="o", ls="", markerfacecolor=SURF, markeredgecolor=INK2,
                 color=INK2, markersize=7, label="IC inclui zero (não distinguível)")]
    base = rodape(fig, f"Teste com {n_teste} entradas. A diferença pareada reamostra as mesmas proteínas para os dois "
                  "modelos (bootstrap pareado da etapa 7a). Marcador cheio: o intervalo da diferença exclui zero.", 150)
    fig.tight_layout(rect=(0, base, 1, 0.9))
    fig.legend(handles=h, loc="upper right", ncol=5, frameon=False, fontsize=8.5, labelcolor=INK2,
               handletextpad=0.3, columnspacing=1.2, bbox_to_anchor=(0.99, 1.0))
    salvar(fig, saida / "fig08_teste_rmse_diferencas.png")


def fig09(cp, saida, n_teste):
    """Um painel por baseline; em cada um, a diferença pareada (modelo - baseline) e o IC 95%."""
    bases = [b for b in ("B0_media", "B1_tamanho", "B2_tamanho_carga") if b in set(cp["modelo_b"])]
    complexos = [m for m in ("Ridge", "ElasticNet", "RandomForest", "GradientBoosting")
                 if m in set(cp["modelo_a"])]
    fig, axs = plt.subplots(1, len(bases), figsize=(4.2 * len(bases), 3.9), facecolor=SURF, sharey=True)
    axs = np.atleast_1d(axs)
    for ax, base in zip(axs, bases):
        eixo(ax, "x")
        c = cp[cp["modelo_b"] == base].set_index("modelo_a")
        for i, m in enumerate(complexos):
            r = c.loc[m]
            distingue = (r["ic95_sup"] < 0) or (r["ic95_inf"] > 0)
            ax.plot([r["ic95_inf"], r["ic95_sup"]], [i, i], color=COR_MODELO[m], lw=2.2,
                    solid_capstyle="round", zorder=2)
            ax.scatter([r["dif_RMSE_D"]], [i], s=60, zorder=3, linewidth=1.6,
                       facecolor=COR_MODELO[m] if distingue else SURF, edgecolor=COR_MODELO[m])
            v = r["dif_RMSE_D"]
            ax.text(v, i - 0.33, ("+" if round(v) > 0 else "") + pt(v, 0), ha="center", fontsize=8.5,
                    color=INK2, zorder=4, bbox=dict(facecolor=SURF, edgecolor="none", pad=1))
        ax.axvline(0, color=INK2, lw=1)
        ax.set_ylim(-0.75, len(complexos) - 0.4)
        ax.set_yticks(range(len(complexos)))
        ax.set_yticklabels([NOMES[m] for m in complexos])
        ax.set_xlabel("Diferença de RMSE (Debye)\n← melhor  |  pior →")
        ax.set_title(f"Contra {NOMES[base]}", loc="left", fontsize=11)
    sup = [NOMES[m] for m in complexos
           if all(cp[(cp.modelo_a == m) & (cp.modelo_b == b)]["ic95_sup"].iloc[0] < 0 for b in bases)]
    frase = ("Superam os três baselines: " + ", ".join(sup) + ".") if sup else \
        "Nenhum modelo supera os três baselines com IC 95% excluindo zero."
    n_boot = int(cp["n_boot"].iloc[0]) if "n_boot" in cp.columns else None
    base_y = rodape(fig, f"Teste com {n_teste} entradas. Diferença pareada (modelo − baseline), bootstrap com "
                    f"{n_boot} reamostragens das mesmas proteínas. Marcador cheio: o IC 95% exclui zero. "
                    + frase, 140)
    fig.tight_layout(rect=(0, base_y, 1, 1))
    salvar(fig, saida / "fig09_teste_contra_baselines.png")


def principal(pasta):
    pasta = Path(pasta)
    res_dir, saida = pasta / "resultados", pasta / "figuras"
    saida.mkdir(exist_ok=True)
    exigir_arquivos(pasta, ["dataset.csv", "resultados/predicoes_teste.csv", "resultados/teste_resultados.csv"],
                    "Rode antes: python3 06_modelos_v7.py --final")
    ds = pd.read_csv(pasta / "dataset.csv")
    q3 = float(ds.loc[ds.particao == "treino", "dipolo_D"].quantile(0.75))   # limiar vem do TREINO
    max_treino = float(ds.loc[ds.particao == "treino", "dipolo_D"].max())
    pred = pd.read_csv(res_dir / "predicoes_teste.csv")
    res = pd.read_csv(res_dir / "teste_resultados.csv")
    arq_b = res_dir / "teste_comparacao_baselines.csv"
    if not arq_b.exists():
        sair("Falta resultados/teste_comparacao_baselines.csv. Rode antes a versão nova de: "
                         "python3 06_modelos_v7.py --final")
    cp = pd.read_csv(arq_b)
    arq = res_dir / "teste_comparacao_pareada.csv"
    comp = pd.read_csv(arq) if arq.exists() else cp   # fig08: usa o 07a se existir
    estilo()
    with Etapa("Desenhando as figuras do teste", "07c", pasta):
        fig07(pred, res, q3, saida, max_treino)
        fig08(res, comp, saida, len(pred))
        fig09(cp, saida, len(pred))
    print(f"Figuras em {saida}/")


if __name__ == "__main__":
    iniciar_registro(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", default=".")
    args = ap.parse_args()
    if modo_interativo():
        print("Etapa 7c: figuras do conjunto de teste (só desenha; o teste já foi usado no --final).")
        args.pasta = perguntar_pasta("Pasta do projeto (onde estão dipolos.csv, dataset.csv etc.)", args.pasta)
    principal(args.pasta)
