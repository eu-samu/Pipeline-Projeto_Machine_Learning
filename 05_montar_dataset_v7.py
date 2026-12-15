"""
Etapa 5: juntar rótulos e features, marcar casos especiais e separar treino/teste.

O que este script faz:
  1. Lê dipolos.csv (rótulos, etapa 3), features.csv (entradas, etapa 4) e grupos.csv (4b).
  2. Confere se os IDs batem, se não há valores vazios e se dipolos.csv foi gerado com a
     MESMA configuração gravada em config_projeto.json (origem do dipolo, rótulo e corte).
     Se não bater, para: misturar rótulos de configurações diferentes estragaria o dataset.
  3. Marca como 'divergente' as proteínas em que o número de resíduos da sequência
     (etapa 4) difere do do PQR (etapa 3).
  4. SEPARA o teste ANTES de qualquer exploração: ~80% treino / ~20% teste, sorteio
     fixo (semente 42), estratificado pelos quartis do dipolo e POR GRUPO de sequência
     (grupos.csv, etapa 4b): todas as entradas de um grupo ficam do mesmo lado. Sem isso,
     a mesma proteína apareceria no treino e no teste e o erro ficaria otimista.
  5. Salva dataset.csv. Entradas com rótulo mas sem features ou sem grupo (no máximo 2%) saem
     e ficam listadas em excluidas_dataset.txt; se forem mais, o script para.

Regra para as etapas seguintes:
  - Explorar e ajustar modelos usando SÓ as linhas com particao == "treino".
  - O teste (particao == "teste") só é usado uma vez, no fim, para a avaliação final.

Colunas de dataset.csv:
  alvo            dipolo_D (Debye) e log_dipolo_D (para análise de sensibilidade)
  features        as 35 colunas de grupos_features.json (grupo "todas")
  auxiliares      NÃO usar como feature (vêm da estrutura ou são o próprio rótulo):
                  n_atomos, n_residuos_pqr, carga_liquida, dipolo_geom, dipolo_cm,
                  dipolo_por_residuo, cadeia
  marcas          divergente, particao, grupo

Como usar:
  python3 05_montar_dataset_v7.py            # mostra a configuração e pede confirmação
  python3 05_montar_dataset_v7.py --pasta .  # sem perguntas

Registro: cada execução grava logs/registro_<script>_<data_hora>.txt com tudo o que apareceu
na tela (perguntas, respostas, progresso, avisos e erros), com data e hora em cada linha.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from util_execucao_v7 import (Etapa, Progresso, confirmar, exigir_arquivos, exigir_config, fmt_tempo,
                              gravar_config, hora_prevista, iniciar_registro, ler_config,
                              ler_resposta, modo_interativo, pasta_pdb_padrao, perguntar_numero,
                              perguntar_opcao, perguntar_pasta, perguntar_sim_nao, perguntar_texto,
                              rodar_com_relogio, sair)
from util_grupos_v7 import conferir_sem_vazamento, dobras

SEMENTE = 42
TAM_TESTE = 0.2


def main(pasta):
    pasta = Path(pasta)
    exigir_arquivos(pasta, ["dipolos.csv", "features.csv", "grupos.csv", "grupos_features.json"],
                    "Rode antes as etapas 3, 4 e 4b.")
    cfg = exigir_config(pasta)
    dip = pd.read_csv(pasta / "dipolos.csv", dtype={"cadeia": str}).fillna({"cadeia": ""})
    fea = pd.read_csv(pasta / "features.csv")
    gr = pd.read_csv(pasta / "grupos.csv")[["pdb_id", "grupo"]]
    grupos = json.loads((pasta / "grupos_features.json").read_text())
    nomes_feat = grupos["todas"]

    # ---- a configuração da etapa 3 bate com dipolos.csv? ----
    if "origem" not in dip.columns:
        sair("dipolos.csv é de uma versão antiga da etapa 3 (sem a coluna 'origem'). "
                         "Rode de novo: 03, 04, 04b e depois esta etapa.")
    origens = set(dip["origem"])
    if origens != {cfg["origem"]}:
        sair(f"dipolos.csv tem origem {origens}, mas config_projeto.json diz "
                         f"'{cfg['origem']}'. Rode de novo a etapa 3 (e 4, 4b).")
    modo_csv = "cadeia" if (dip["cadeia"] != "").all() else "entrada" if (dip["cadeia"] == "").all() else "misto"
    if modo_csv != cfg["rotulo"]:
        sair(f"dipolos.csv está no modo '{modo_csv}', mas config_projeto.json diz "
                         f"'{cfg['rotulo']}'. Rode de novo a etapa 3 (e 4, 4b).")
    n_res = dip["n_residuos"]
    if ((n_res < cfg["corte_min"]) | (n_res > cfg["corte_max"])).any():
        sair("dipolos.csv tem entradas fora do corte gravado em config_projeto.json. "
                         "Rode de novo a etapa 3.")
    # features.csv e grupos.csv precisam ter sido gerados DEPOIS do dipolos.csv atual
    t_dip = (pasta / "dipolos.csv").stat().st_mtime
    velhos = [n for n in ("features.csv", "grupos.csv") if (pasta / n).stat().st_mtime < t_dip]
    if velhos:
        sair(f"{' e '.join(velhos)} são mais antigos que dipolos.csv (a etapa 3 foi refeita). "
                         "Rode de novo: 04_features_v7.py e 04b_agrupar_v7.py.")
    confirmar({"origem do dipolo (rótulo)": cfg["origem"], "rótulo": cfg["rotulo"],
               "corte": f"{cfg['corte_min']}-{cfg['corte_max']} resíduos",
               "config definida em": cfg.get("definido_em", "?"),
               "entradas": len(dip), "teste": f"{TAM_TESTE:.0%}, semente {SEMENTE}, por grupo e estratificado"})

    # ---- conferências ----
    assert dip["pdb_id"].is_unique and fea["pdb_id"].is_unique, "IDs repetidos"
    assert gr["pdb_id"].is_unique, "IDs repetidos em grupos.csv"
    so_fea = set(fea["pdb_id"]) - set(dip["pdb_id"])
    if so_fea:
        sair(f"{len(so_fea)} entradas estão em features.csv mas não em dipolos.csv "
                         f"(ex.: {sorted(so_fea)[:5]}): features.csv é de outra execução. Refaça 04 e 04b.")
    sem_feat = set(dip["pdb_id"]) - set(fea["pdb_id"])
    sem_grupo = (set(dip["pdb_id"]) - set(gr["pdb_id"])) - sem_feat
    perdidas = sem_feat | sem_grupo
    if perdidas:
        # entradas com rótulo mas sem features (falhas_features.txt) ou sem grupo (falhas_agrupar.txt):
        # não podem entrar no modelo. Poucas -> saem e ficam registradas; muitas -> algo está errado.
        linhas = ([f"{p}\tsem features (ver falhas_features.txt)" for p in sorted(sem_feat)]
                  + [f"{p}\tsem grupo (ver falhas_agrupar.txt)" for p in sorted(sem_grupo)])
        (pasta / "excluidas_dataset.txt").write_text("\n".join(linhas) + "\n")
        print(f"\n{len(sem_feat)} entradas sem features e {len(sem_grupo)} sem grupo saem do dataset "
              f"({100 * len(perdidas) / len(dip):.1f}%). Lista em excluidas_dataset.txt.")
        if len(perdidas) > 0.02 * len(dip):
            sair("Mais de 2% das entradas sem features ou sem grupo: confira falhas_features.txt "
                             "e falhas_agrupar.txt (pasta dos .pdb?) antes de montar o dataset.")
        dip = dip[~dip["pdb_id"].isin(perdidas)].reset_index(drop=True)
        fea = fea[fea["pdb_id"].isin(dip["pdb_id"])].reset_index(drop=True)
    faltam = [c for c in nomes_feat if c not in fea.columns]
    assert not faltam, f"features ausentes: {faltam}"
    assert not fea[nomes_feat].isna().any().any(), "há valores vazios nas features"
    assert not dip[["dipolo_D"]].isna().any().any(), "há valores vazios no rótulo"
    assert (dip["dipolo_D"] > 0).all(), "dipolo não positivo"

    etapa = Etapa("Juntando, conferindo e separando treino/teste", "05", pasta)
    etapa.__enter__()
    # ---- junção ----
    dip = dip.rename(columns={"n_residuos": "n_residuos_pqr"})
    df = fea[["pdb_id"] + nomes_feat].merge(
        dip[["pdb_id", "dipolo_D", "n_atomos", "n_residuos_pqr", "carga_liquida",
             "dipolo_geom", "dipolo_cm", "dipolo_por_residuo", "cadeia"]], on="pdb_id", how="inner")
    assert len(df) == len(fea) == len(dip)
    df = df.merge(gr, on="pdb_id", how="left")
    assert len(df) == len(dip) and not df["grupo"].isna().any()

    df["log_dipolo_D"] = np.log(df["dipolo_D"])
    df["divergente"] = (df["n_residuos"] != df["n_residuos_pqr"]).astype(int)
    if df["divergente"].mean() > 0.10:
        print(f"\n*** AVISO: {df['divergente'].mean():.0%} das entradas têm nº de resíduos diferente entre "
              "features.csv e dipolos.csv. Provavelmente features.csv é de outra execução da etapa 3. "
              "Rode de novo a etapa 4. ***")

    # ---- partição treino/teste (antes de explorar) ----
    # 5 partições por grupo e estratificadas: a primeira vira o teste (~20%), as outras o treino
    n_part = round(1 / TAM_TESTE)
    idx_tr, idx_te = dobras(df["dipolo_D"], df["grupo"], n_part, SEMENTE)[0]
    conferir_sem_vazamento(df["grupo"], idx_tr, idx_te)
    df["particao"] = "treino"
    df.loc[df.index[idx_te], "particao"] = "teste"

    colunas = (["pdb_id", "particao", "grupo", "divergente", "dipolo_D", "log_dipolo_D"]
               + nomes_feat
               + ["n_atomos", "n_residuos_pqr", "carga_liquida", "dipolo_geom", "dipolo_cm",
                  "dipolo_por_residuo", "cadeia"])
    df = df[colunas]
    df.to_csv(pasta / "dataset.csv", index=False)
    etapa.__exit__(None, None, None)

    if len(df) < 200:
        print(f"\n*** AVISO: só {len(df)} proteínas. Com teste de {int((df.particao == 'teste').sum())} proteínas "
              "os intervalos de confiança são enormes e a precisão/recall do top 25% não são "
              "interpretáveis. Trate como exploratório. ***")

    # ---- resumo ----
    print(f"Proteínas: {len(df)} | features: {len(nomes_feat)}")
    print(df.groupby("particao")["dipolo_D"].agg(
        n="count", mediana="median", media="mean", minimo="min", maximo="max").round(0))
    n_gr = df.groupby("particao")["grupo"].nunique()
    print(f"\nGrupos: treino {n_gr['treino']} | teste {n_gr['teste']} | nenhum grupo nos dois lados (conferido)")
    print(f"Fração no teste: {(df.particao == 'teste').mean():.3f} (alvo {TAM_TESTE})")
    print(f"\nDivergentes: {int(df['divergente'].sum())} "
          f"(treino: {int(df[df.particao == 'treino']['divergente'].sum())}, "
          f"teste: {int(df[df.particao == 'teste']['divergente'].sum())})")
    print(f"Salvo em {pasta / 'dataset.csv'}")
    print("Próximo passo: python3 06_modelos_v7.py   (modo CV; o teste continua guardado)")


if __name__ == "__main__":
    iniciar_registro(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", default=".", help="pasta com dipolos.csv, features.csv e grupos.csv")
    args = ap.parse_args()
    if modo_interativo():
        print("Etapa 5: juntar rótulo, features e grupos; separar treino e teste.")
        args.pasta = perguntar_pasta("Pasta do projeto (onde estão dipolos.csv, dataset.csv etc.)", args.pasta)
    main(args.pasta)
