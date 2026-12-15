"""
Etapa 4: calcular as features (entradas do modelo) a partir da SEQUÊNCIA de cada proteína.

De onde vem a sequência?
  Lemos o .pdb original (pasta definida no 01, ou --pasta-pdb) e pegamos o resíduo de cada átomo CA das linhas ATOM.
  Ou seja: a sequência dos resíduos que aparecem na estrutura, os mesmos que entraram
  no cálculo do dipolo (etapa 3). Resíduos que não foram modelados ficam de fora dos dois.
  Modo "cadeia" (padrão, definido na etapa 3): dipolos.csv tem a coluna "cadeia" preenchida e
  a sequência é SÓ a dessa cadeia, a mesma cujo dipolo é o rótulo (35 features).
  Modo "entrada inteira": há entradas com várias cadeias. A "sequência" da entrada é a das cadeias
  concatenadas na ordem do arquivo. momento_linear_carga e assimetria_carga_metades são
  calculados sobre essa sequência concatenada; nos complexos, são só uma pista grosseira.
  IMPORTANTE: nenhuma coordenada e nenhuma carga do .pqr é usada aqui. As features
  vêm só da sequência. Usar cargas do PQR tornaria o problema trivial (vazamento).

Features calculadas (todas a partir da sequência):
  tamanho      n_residuos, massa_Da, n_cadeias (nº de cadeias com resíduos modelados;
               pode ser desligado com INCLUIR_N_CADEIAS = False)
  carga        carga_pH7 (Biopython), carga_composicao (K+R-D-E), pI,
               n_D, n_E, n_K, n_R, frac_carregados
  composição   f_A ... f_Y (fração de cada um dos 20 aminoácidos)
  outras       aromaticidade, gravy (hidrofobicidade), indice_instabilidade
  padrão       momento_linear_carga, assimetria_carga_metades
               (como as cargas se distribuem AO LONGO da sequência; é só uma pista,
               porque a sequência não mostra a posição no espaço 3D)

Saídas:
  features.csv          uma linha por proteína
  grupos_features.json  os grupos de features (baselines e modelos usam estes grupos)

Como usar:
  python3 04_features_v7.py --autoteste   # confere o cálculo com casos simples
  python3 04_features_v7.py               # pergunta a pasta dos .pdb e calcula para todas as entradas de dipolos.csv
  python3 04_features_v7.py --pasta-pdb pdbs_para_avaliar   # sem perguntas; os .pdb estão em outra pasta

Registro: cada execução grava logs/registro_<script>_<data_hora>.txt com tudo o que apareceu
na tela (perguntas, respostas, progresso, avisos e erros), com data e hora em cada linha.
"""
import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
from Bio.SeqUtils.ProtParam import ProteinAnalysis

from util_execucao_v7 import (Etapa, Progresso, confirmar, exigir_arquivos, exigir_config, fmt_tempo,
                              gravar_config, hora_prevista, iniciar_registro, ler_config,
                              ler_resposta, modo_interativo, pasta_pdb_padrao, perguntar_numero,
                              perguntar_opcao, perguntar_pasta, perguntar_sim_nao, perguntar_texto,
                              rodar_com_relogio, sair)

PASTA_PDB = Path("pdb")
ENTRADA = Path("dipolos.csv")
SAIDA = Path("features.csv")
SAIDA_GRUPOS = Path("grupos_features.json")

AA = "ACDEFGHIKLMNPQRSTVWY"
TRES_PARA_UM = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}
CARGA_RESIDUO = {"K": 1, "R": 1, "D": -1, "E": -1}  # His fica neutra (como no Felder)
INCLUIR_N_CADEIAS = False  # só no modo "entrada inteira": True acrescenta n_cadeias (36 features).

# Grupos usados nos baselines e modelos (etapa 6)
GRUPOS = {
    "B1_tamanho": ["n_residuos"],
    "B2_tamanho_carga": ["n_residuos", "carga_pH7"],
    "carga": ["n_residuos", "carga_pH7", "carga_composicao", "pI",
              "n_D", "n_E", "n_K", "n_R", "frac_carregados"],
    "composicao": [f"f_{a}" for a in AA],
    "padrao_carga": ["momento_linear_carga", "assimetria_carga_metades"],
}
NOMES_FEATURES = (["n_residuos", "massa_Da"] + (["n_cadeias"] if INCLUIR_N_CADEIAS else [])
                  + ["carga_pH7", "carga_composicao", "pI",
                   "n_D", "n_E", "n_K", "n_R", "frac_carregados",
                   "aromaticidade", "gravy", "indice_instabilidade",
                   "momento_linear_carga", "assimetria_carga_metades"]
                  + [f"f_{a}" for a in AA])
GRUPOS["todas"] = NOMES_FEATURES


def ler_cadeias(pdb):
    """Sequências (1 letra) por cadeia: dict {cadeia: sequência}, dos resíduos com átomo CA
    em linhas ATOM. Devolve também quantos resíduos fora dos 20 padrão foram ignorados.
    Cadeia sem identificador vira "_" (mesma convenção da etapa 3). Em arquivos de RMN
    com vários modelos, só o primeiro modelo é lido."""
    vistos, cadeias, nao_padrao = set(), {}, 0
    with open(pdb) as f:
        for linha in f:
            if linha.startswith("ENDMDL"):
                break
            if not linha.startswith("ATOM"):
                continue
            if linha[12:16].strip() != "CA":
                continue
            if linha[16] not in (" ", "A", "1"):
                continue  # conformação alternativa: fica só a primeira
            cad = linha[21].strip() or "_"
            chave = (cad, linha[22:26], linha[26])  # cadeia, número, código de inserção
            if chave in vistos:
                continue
            vistos.add(chave)
            aa = TRES_PARA_UM.get(linha[17:20].strip())
            if aa is None:
                nao_padrao += 1  # resíduo fora dos 20 padrão: não entra na sequência
                continue
            cadeias.setdefault(cad, []).append(aa)
    return {c: "".join(v) for c, v in cadeias.items()}, nao_padrao


def ler_sequencia(pdb):
    """Sequência (1 letra) de todas as cadeias concatenadas, na ordem do arquivo."""
    cadeias, nao_padrao = ler_cadeias(pdb)
    return "".join(cadeias.values()), nao_padrao


def calcular(seq, n_cadeias=1):
    """Features de uma sequência (string de letras dos 20 aminoácidos)."""
    L = len(seq)
    pa = ProteinAnalysis(seq)
    cont = pa.count_amino_acids()

    q = np.array([CARGA_RESIDUO.get(a, 0) for a in seq], dtype=float)
    pos = np.arange(L)
    momento = abs((q * (pos - pos.mean())).sum()) / L   # |soma q·(posição - posição média)| / L
    meio = L // 2

    f = {
        "n_residuos": L,
        "massa_Da": pa.molecular_weight(),
        "carga_pH7": pa.charge_at_pH(7.0),
        "carga_composicao": float(q.sum()),
        "pI": pa.isoelectric_point(),
        "n_D": cont["D"], "n_E": cont["E"], "n_K": cont["K"], "n_R": cont["R"],
        "frac_carregados": (cont["D"] + cont["E"] + cont["K"] + cont["R"]) / L,
        "aromaticidade": pa.aromaticity(),
        "gravy": pa.gravy(),
        "indice_instabilidade": pa.instability_index(),
        "momento_linear_carga": float(momento),
        "assimetria_carga_metades": float(abs(q[:meio].sum() - q[meio:].sum())),
    }
    if INCLUIR_N_CADEIAS:
        f["n_cadeias"] = int(n_cadeias)
    for a in AA:
        f[f"f_{a}"] = cont[a] / L
    return f


def autoteste():
    ok = True

    # 1) Composição: as 20 frações somam 1
    f = calcular("MKDEHRAGLKDEKVFRW")
    soma = sum(f[f"f_{a}"] for a in AA)
    ok1 = abs(soma - 1) < 1e-9 and f["n_residuos"] == 17
    print(f"[{'OK' if ok1 else 'ERRO'}] frações somam {soma:.3f} e n_residuos = {f['n_residuos']} (esperado 1 e 17)")

    # 2) Carga por composição: K,R = +1 ; D,E = -1  ->  KRDEAA = 0 ;  MKDEHRAGLKDEKVFRW = +1
    c1 = calcular("KRDEAA")["carga_composicao"]
    c2 = f["carga_composicao"]
    ok2 = c1 == 0 and c2 == 1
    print(f"[{'OK' if ok2 else 'ERRO'}] carga_composicao: KRDEAA = {c1:.0f} (esperado 0); MKDE... = {c2:.0f} (esperado 1)")

    # 3) Momento linear: cargas +,+,-,- no começo de AAAAAA..., conta feita à mão = 4/6
    m = calcular("KRDEAA")["momento_linear_carga"]
    ok3 = abs(m - 4 / 6) < 1e-9
    print(f"[{'OK' if ok3 else 'ERRO'}] momento_linear_carga de KRDEAA = {m:.4f} (esperado 0.6667)")

    # 4) Leitor de .pdb: conformação alternativa B ignorada, HETATM ignorado,
    #    resíduo fora do padrão (UNK) contado à parte, mesma posição repetida só 1 vez
    pdb = (
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA AGLY A   2       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  CA BSER A   2       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      4  CA  LYS A   3       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      5  CA  UNK A   4       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      6  CA  ASP A   4A      0.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    7  CA  HOH A   5       0.000   0.000   0.000  1.00  0.00           O\n"
        "ATOM      8  N   GLU A   5       0.000   0.000   0.000  1.00  0.00           N\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as t:
        t.write(pdb)
    seq, np_ = ler_sequencia(t.name)
    ok4 = seq == "AGKD" and np_ == 1
    print(f"[{'OK' if ok4 else 'ERRO'}] leitor de .pdb: sequência '{seq}' (esperado 'AGKD'), "
          f"fora do padrão = {np_} (esperado 1)")

    # 5) duas cadeias: A = "AG", B = "KD"; n_cadeias = 2 e sequência concatenada "AGKD"
    pdb2 = (
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  GLY A   2       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  CA  LYS B   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      4  CA  ASP B   2       0.000   0.000   0.000  1.00  0.00           C\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as t:
        t.write(pdb2)
    cad, _ = ler_cadeias(t.name)
    ok5 = cad == {"A": "AG", "B": "KD"} and ler_sequencia(t.name)[0] == "AGKD"
    print(f"[{'OK' if ok5 else 'ERRO'}] duas cadeias: {cad} (esperado A=AG, B=KD)")

    print("\nAutoteste passou." if all([ok1, ok2, ok3, ok4, ok5]) else "\nAutoteste FALHOU.")


def calcular_tudo():
    if not ENTRADA.exists():
        sair(f"{ENTRADA} não encontrado. Rode antes a etapa 3.")
    if not PASTA_PDB.is_dir() or not any(PASTA_PDB.glob("*.pdb")):
        sair(f"Pasta '{PASTA_PDB}' não existe ou não tem .pdb. Use --pasta-pdb <pasta usada no 02>.")
    with open(ENTRADA, newline="") as f:
        dip = {r["pdb_id"]: r for r in csv.DictReader(f)}
    cfg = ler_config()
    modo = "cadeia (sequência só da cadeia do rótulo)" if any(r.get("cadeia") for r in dip.values()) \
        else "entrada inteira (cadeias concatenadas)"
    confirmar({"entradas em dipolos.csv": len(dip),
               "pasta dos .pdb": str(PASTA_PDB),
               "modo": modo,
               "config da etapa 3": (f"origem {cfg.get('origem')}, rótulo {cfg.get('rotulo')}, "
                                     f"corte {cfg.get('corte_min')}-{cfg.get('corte_max')}") if cfg else "(não encontrada)"})

    linhas, problemas, divergentes, com_nao_padrao, div_cad = [], [], 0, 0, 0
    etapa = Etapa(f"Calculando features de {len(dip)} entradas", "04")
    etapa.__enter__()
    prog = Progresso(len(dip), "features", a_cada=max(1, min(1000, len(dip) // 20)))
    for i, (pid, r) in enumerate(dip.items(), 1):
        prog.passo()
        pdb = PASTA_PDB / f"{pid}.pdb"
        try:
            cadeias, nao_padrao = ler_cadeias(pdb)
            alvo = str(r.get("cadeia", "") or "").strip()
            if alvo:                       # modo primeira cadeia: só a sequência dessa cadeia
                if alvo not in cadeias:
                    raise ValueError(f"cadeia {alvo} sem resíduos no .pdb")
                cadeias = {alvo: cadeias[alvo]}
            seq = "".join(cadeias.values())
            if len(seq) < 10:
                raise ValueError(f"sequência muito curta ({len(seq)})")
            feats = calcular(seq, n_cadeias=len(cadeias))
        except Exception as e:
            problemas.append(f"{pid}\t{e}")
            continue
        com_nao_padrao += nao_padrao > 0
        # conferência: o nº de resíduos da sequência deve bater com o da etapa 3
        if abs(feats["n_residuos"] - int(float(r["n_residuos"]))) > 0:
            divergentes += 1
        if not alvo and "n_cadeias_entrada" in r and int(r["n_cadeias_entrada"]) != len(cadeias):
            div_cad += 1
        linha = {"pdb_id": pid}
        linha.update({k: (int(v) if isinstance(v, (int, np.integer)) else round(float(v), 6))
                      for k, v in feats.items()})
        linha["n_nao_padrao"] = nao_padrao
        linhas.append(linha)

    etapa.__exit__(None, None, None)
    if problemas:
        Path("falhas_features.txt").write_text("\n".join(problemas) + "\n")
        print(f"\n{len(problemas)} entradas com problema. Exemplos:")
        for l in problemas[:5]:
            print("   ", l.replace("\t", ": "))
        if len(problemas) > 0.05 * len(dip):
            sair("Mais de 5% das entradas falharam: features.csv NÃO foi gravado. "
                             "Confira a pasta dos .pdb e falhas_features.txt.")
    campos = ["pdb_id"] + NOMES_FEATURES + ["n_nao_padrao"]
    with open(SAIDA, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(linhas)
    SAIDA_GRUPOS.write_text(json.dumps(GRUPOS, indent=2))
    Path("falhas_features.txt").write_text("\n".join(problemas) + ("\n" if problemas else ""))

    n = np.array([l["n_residuos"] for l in linhas], dtype=float)
    print(f"Calculadas: {len(linhas)} | problemas: {len(problemas)}")
    print(f"n_residuos: mínimo {n.min():.0f} | mediana {np.median(n):.0f} | máximo {n.max():.0f}")
    print(f"Proteínas com resíduo fora dos 20 padrão: {com_nao_padrao}")
    print(f"Divergência de n_residuos em relação ao dipolos.csv: {divergentes}")
    print(f"Divergência de n_cadeias em relação ao dipolos.csv: {div_cad}")
    if problemas:
        print(f"Problemas: ver falhas_features.txt (essas entradas ficam fora; a etapa 5 as lista em excluidas_dataset.txt)")
    print(f"Salvo em {SAIDA} e {SAIDA_GRUPOS}")
    print("Próximo passo: python3 04b_agrupar_v7.py")


if __name__ == "__main__":
    iniciar_registro(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--autoteste", action="store_true")
    ap.add_argument("--pasta-pdb", default=pasta_pdb_padrao(),
                    help="pasta com os .pdb (padrão: a definida no 01, ou pdb)")
    args = ap.parse_args()
    if modo_interativo():
        print("Etapa 4: features calculadas SÓ da sequência (nenhuma carga ou coordenada do .pqr).")
        args.pasta_pdb = perguntar_pasta("Pasta com os .pdb originais (a mesma do 02 e do 03)",
                                         args.pasta_pdb, exigir_pdb=True)
    PASTA_PDB = Path(args.pasta_pdb)
    autoteste() if args.autoteste else calcular_tudo()
