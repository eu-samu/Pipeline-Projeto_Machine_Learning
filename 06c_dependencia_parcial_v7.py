"""
Etapa 6c: PARA QUE LADO cada feature empurra o dipolo? (só o TREINO; o teste não é aberto)

Por que existe
  A proposta quer "identificar características associadas a valores mais elevados ou reduzidos
  de momento de dipolo". O sinal dos coeficientes do Elastic Net (06b) dá a direção, mas só
  para um modelo LINEAR. A importância do Random Forest (06) diz QUANTO uma feature pesa,
  não PARA QUE LADO. Este script responde as duas coisas para os modelos de árvore:

  1. Importância por PERMUTAÇÃO (Breiman, 2001; Fisher et al., 2019), em partições por grupo:
     embaralha uma feature nas proteínas de VALIDAÇÃO e mede quanto o RMSE piora (em Debye).
     É calculada fora da amostra de ajuste e não tem o viés da importância por impureza a favor
     de features contínuas (Strobl et al., 2007).
  2. DEPENDÊNCIA PARCIAL (Friedman, 2001) das features mais importantes: a previsão média do
     modelo quando a feature varia do percentil 5 ao 95, com as outras como estão nos dados.
     A curva subindo = valores maiores da feature estão associados a dipolo maior.

Como ler (CUIDADO)
  - Associação no MODELO, não causa física.
  - A dependência parcial supõe que a feature pode variar sozinha. Com features muito
    correlacionadas (n_residuos e massa_Da, por exemplo), parte da curva vem de combinações
    que não existem em proteínas reais. Por isso: (a) a faixa vai só do P5 ao P95; (b) o
    resultado é comparado com o sinal do Elastic Net; (c) direções que discordam entre
    modelos devem ser relatadas como incertas.

Saídas
  resultados/importancia_permutacao.csv   aumento do RMSE (D) ao embaralhar cada feature
  resultados/dependencia_parcial.csv      as curvas (modelo, feature, valor, previsão média)
  resultados/direcao_features.csv         direção resumida e concordância com o Elastic Net
  figuras/fig06c_dependencia_parcial.png  curvas das features mais importantes

Como usar
  python3 06c_dependencia_parcial_v7.py                     # pergunta as opções
  python3 06c_dependencia_parcial_v7.py --top 6 --pasta .   # sem perguntas
  python3 06c_dependencia_parcial_v7.py --sem-divergentes
Rode depois do 06b, se quiser a comparação com o sinal do Elastic Net.

Registro: cada execução grava logs/registro_<script>_<data_hora>.txt com tudo o que apareceu
na tela (perguntas, respostas, progresso, avisos e erros), com data e hora em cada linha.
"""
import argparse
import importlib.util
import json
import textwrap
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.inspection import partial_dependence, permutation_importance

from util_execucao_v7 import (Etapa, Progresso, confirmar, exigir_arquivos, exigir_config, fmt_tempo,
                              gravar_config, hora_prevista, iniciar_registro, ler_config,
                              ler_resposta, modo_interativo, pasta_pdb_padrao, perguntar_numero,
                              perguntar_opcao, perguntar_pasta, perguntar_sim_nao, perguntar_texto,
                              rodar_com_relogio, sair)
from util_grupos_v7 import dobras

SEMENTE = 42
MODELOS = ["RandomForest", "GradientBoosting"]
SURF, INK2, GRID = "#fcfcfb", "#52514e", "#e6e5e1"
COR = {"RandomForest": "#d4721c", "GradientBoosting": "#8a3f00"}
NOME = {"RandomForest": "Random Forest", "GradientBoosting": "Gradient Boosting"}


def carregar_06():
    """Reaproveita montar_modelos e ajustar do 06_modelos_v7.py (mesmas grades e mesmas partições)."""
    spec = importlib.util.spec_from_file_location("modelos06", Path(__file__).with_name("06_modelos_v7.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def curva_pd(modelo, X, feat):
    """method="brute": média das previsões de verdade. (O atalho "recursion" do sklearn, usado por
    padrão no Gradient Boosting, devolve a curva SEM a constante inicial do modelo, deslocada
    para perto de zero, o que impediria comparar as curvas dos dois modelos.)
    Para economizar tempo, usa no máximo 2000 proteínas do treino (sorteio fixo)."""
    if len(X) > 2000:
        X = X.sample(2000, random_state=SEMENTE)
    r = partial_dependence(modelo, X, [feat], percentiles=(0.05, 0.95), grid_resolution=30,
                           kind="average", method="brute")
    grade = r["grid_values"][0] if "grid_values" in r else r["values"][0]
    return np.asarray(grade, float), np.asarray(r["average"][0], float)


def direcao(x, y):
    """Resumo da curva: sobe, desce ou não monotônica (correlação de Spearman entre x e y)."""
    if len(x) < 3 or np.ptp(y) < 1e-9:
        return "plana", 0.0, 0.0
    rho = float(spearmanr(x, y)[0])
    var = float(y[-1] - y[0])
    if rho >= 0.5:
        return "aumenta o dipolo", rho, var
    if rho <= -0.5:
        return "diminui o dipolo", rho, var
    return "não monotônica", rho, var


def main(pasta, sem_divergentes, n_top):
    pasta = Path(pasta)
    exigir_arquivos(pasta, ["dataset.csv", "grupos_features.json"], "Rode antes a etapa 5 (05_montar_dataset_v7.py).")
    m06 = carregar_06()
    ds = pd.read_csv(pasta / "dataset.csv")
    grupos = json.loads((pasta / "grupos_features.json").read_text())
    treino = ds[ds["particao"] == "treino"]
    if sem_divergentes:
        treino = treino[treino["divergente"] == 0]
    treino = treino.reset_index(drop=True)
    feats = grupos["todas"]
    X = treino[feats].astype(float)   # dependência parcial exige colunas float
    y, g = treino["dipolo_D"].to_numpy(), treino["grupo"].to_numpy()
    modelos = m06.montar_modelos(grupos)
    sufixo = "_sem_divergentes" if sem_divergentes else ""
    confirmar({"treino": f"{len(treino)} proteínas (o teste NÃO é usado)",
               "modelos": ", ".join(MODELOS),
               "importância": "permutação em 5 partições por grupo (5 embaralhamentos cada)",
               "dependência parcial": f"as {n_top} features mais importantes, faixa P5–P95"})
    res_dir, fig_dir = pasta / "resultados", pasta / "figuras"
    res_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    # 1) hiperparâmetros em todo o treino (mesma grade e mesmas partições por grupo do 06)
    ajustados, melhores = {}, {}
    with Etapa("Escolhendo hiperparâmetros e ajustando em todo o treino", "06c", pasta):
        for nome in MODELOS:
            cols, est, grade = modelos[nome]
            print(f"  {nome} ({m06.n_ajustes(grade, 3)} ajustes)...", flush=True)
            ajustados[nome], melhores[nome] = m06.ajustar(clone(est), grade, X, y, g)
            print(f"    hiperparâmetros: {m06.limpar_params(melhores[nome])}")

    # 2) importância por permutação, fora da amostra, em partições por grupo
    divisoes = dobras(y, g, 5, SEMENTE)
    linhas = []
    with Etapa("Importância por permutação (5 partições por grupo)", "06c", pasta):
        prog = Progresso(len(MODELOS) * len(divisoes), "permutação", a_cada=1, intervalo=0)
        for nome in MODELOS:
            est = clone(modelos[nome][1]).set_params(**melhores[nome])
            for k, (tr, te) in enumerate(divisoes, 1):
                m = clone(est).fit(X.iloc[tr], y[tr])
                pi = permutation_importance(m, X.iloc[te], y[te], scoring="neg_root_mean_squared_error",
                                            n_repeats=5, random_state=SEMENTE, n_jobs=-1)
                for f, v in zip(feats, pi.importances_mean):
                    linhas.append({"modelo": nome, "particao": k, "feature": f, "aumento_RMSE_D": float(v)})
                prog.passo(extra=f"{nome}, partição {k}/5")
    imp = (pd.DataFrame(linhas).groupby(["modelo", "feature"])["aumento_RMSE_D"]
           .agg(["mean", "std"]).reset_index()
           .rename(columns={"mean": "aumento_RMSE_D", "std": "dp_entre_particoes"}))
    imp.to_csv(res_dir / f"importancia_permutacao{sufixo}.csv", index=False)
    ordem = (imp.groupby("feature")["aumento_RMSE_D"].mean().sort_values(ascending=False))
    top = list(ordem.index[:n_top])

    # 3) dependência parcial das mais importantes
    curvas, dirs = [], []
    en = None
    arq_en = res_dir / f"elasticnet_features{sufixo}.csv"
    if arq_en.exists():
        en = pd.read_csv(arq_en).set_index("feature")
    with Etapa(f"Dependência parcial de {len(top)} features", "06c", pasta):
        for f in top:
            for nome in MODELOS:
                xg, yg = curva_pd(ajustados[nome], X, f)
                for a, b in zip(xg, yg):
                    curvas.append({"modelo": nome, "feature": f, "valor": a, "previsao_media_D": b})
                d, rho, var = direcao(xg, yg)
                linha = {"feature": f, "modelo": nome, "direcao": d, "spearman_curva": round(rho, 3),
                         "variacao_P5_P95_D": round(var, 1),
                         "aumento_RMSE_permutacao_D": round(float(ordem[f]), 2)}
                if en is not None and f in en.index:
                    sinal = str(en.loc[f, "sinal_mais_comum"]) if pd.notna(en.loc[f, "sinal_mais_comum"]) else ""
                    linha["sinal_elastic_net"] = sinal or "(zerada)"
                    linha["mantida_EN_em_15"] = int(en.loc[f, "mantida_em_15"])
                    linha["concorda_com_EN"] = ("" if not sinal or d in ("não monotônica", "plana")
                                                else str((sinal == "+") == (d == "aumenta o dipolo")))
                dirs.append(linha)
    pd.DataFrame(curvas).to_csv(res_dir / f"dependencia_parcial{sufixo}.csv", index=False)
    dirs = pd.DataFrame(dirs)
    dirs.to_csv(res_dir / f"direcao_features{sufixo}.csv", index=False)

    # 4) figura
    with Etapa("Desenhando a figura", "06c", pasta):
        n = len(top)
        ncol = min(3, n)
        nlin = int(np.ceil(n / ncol))
        fig, axs = plt.subplots(nlin, ncol, figsize=(4.2 * ncol, 3.3 * nlin), facecolor=SURF, squeeze=False)
        cv = pd.DataFrame(curvas)
        for ax, f in zip(axs.flat, top):
            ax.set_facecolor(SURF)
            ax.grid(color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for nome in MODELOS:
                c = cv[(cv.modelo == nome) & (cv.feature == f)]
                ax.plot(c["valor"], c["previsao_media_D"], color=COR[nome], lw=2, label=NOME[nome])
            dec = np.percentile(X[f], np.arange(10, 100, 10))
            ax.plot(dec, np.full_like(dec, ax.get_ylim()[0]), "|", color=INK2, ms=8)
            ax.set_title(f"{f}  (+{ordem[f]:.0f} D)", loc="left", fontsize=10)
            ax.set_xlabel(f, color=INK2)
        for ax in axs.flat[n:]:
            ax.axis("off")
        for ax in axs[:, 0]:
            ax.set_ylabel("Dipolo previsto médio (D)", color=INK2)
        axs.flat[0].legend(frameon=False, fontsize=8.5)
        texto = (f"Treino ({len(treino)} proteínas). Dependência parcial do P5 ao P95 de cada feature; tracinhos no "
                 "eixo = decis. No título, o aumento do RMSE quando a feature é embaralhada (importância por "
                 "permutação, média de RF e GB). Associação no modelo, não causa; features correlacionadas "
                 "(ex.: n_residuos e massa_Da) tornam as curvas menos confiáveis.")
        linhas_r = textwrap.wrap(texto, 150)
        fig.text(0.01, 0.01, "\n".join(linhas_r), fontsize=8, color=INK2, va="bottom")
        fig.tight_layout(rect=(0, 0.02 + 0.03 * len(linhas_r), 1, 1))
        arq_fig = fig_dir / f"fig06c_dependencia_parcial{sufixo}.png"
        fig.savefig(arq_fig, facecolor=SURF, dpi=200, bbox_inches="tight")
        plt.close(fig)

    print(f"\nImportância por permutação (aumento do RMSE em Debye ao embaralhar; média de RF e GB), top {n_top}:")
    print(ordem.head(n_top).round(1).to_string())
    print("\nDireção das features mais importantes:")
    cols = [c for c in ["feature", "modelo", "direcao", "variacao_P5_P95_D", "sinal_elastic_net",
                        "concorda_com_EN"] if c in dirs.columns]
    print(dirs[cols].to_string(index=False))
    if en is None:
        print(f"\n(Sem {arq_en.name}: rode o 06b para comparar com o sinal do Elastic Net.)")
    print(f"\nSalvo em {res_dir}/ e {arq_fig}")
    print("Lembrete: o teste NÃO foi usado.")


if __name__ == "__main__":
    iniciar_registro(__file__)
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", default=".")
    ap.add_argument("--sem-divergentes", action="store_true")
    ap.add_argument("--top", type=int, default=6, help="quantas features na dependência parcial")
    a = ap.parse_args()
    if modo_interativo():
        print("Etapa 6c: para que lado cada feature empurra o dipolo (só o treino).")
        a.pasta = perguntar_pasta("Pasta do projeto (onde estão dipolos.csv, dataset.csv etc.)", a.pasta)
        a.top = perguntar_numero("Quantas features mostrar na dependência parcial?", 6, int, 1, 35)
        a.sem_divergentes = perguntar_sim_nao("Tirar do treino as proteínas divergentes?", False)
    main(a.pasta, a.sem_divergentes, a.top)
