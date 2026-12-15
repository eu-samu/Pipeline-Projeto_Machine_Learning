"""
Etapa 3: calcular o momento de dipolo (em Debye) a partir dos .pqr e definir o RÓTULO do projeto.

A fórmula:
    mu = soma_i  q_i * (r_i - r0)          (um vetor, em unidades e·Å)
    dipolo = |mu| * 4.803                  (módulo do vetor, convertido para Debye)
onde q_i é a carga parcial do átomo i (coluna do .pqr), r_i é a posição do átomo
e r0 é a ORIGEM (ponto de referência).

Por que a origem importa?  Se o sistema tem carga líquida Q diferente de zero, trocar a
origem de r0 para r0' muda mu em Q*(r0 - r0'). Se Q = 0, a origem não importa.
Uma cadeia isolada quase sempre tem Q != 0, então a origem precisa ser fixada e declarada.
O script pergunta qual origem vira o rótulo, mas CALCULA SEMPRE AS DUAS:
  geometrico  centro geométrico dos átomos PESADOS (C, N, O, S) da cadeia/entrada.
              Convenção do servidor de Felder et al. (2007). Recomendado.
  massa       centro de massa de todos os átomos (incluindo H). Análise de sensibilidade.

O que vira o rótulo (ver LEIA-ME.md para as justificativas)
  rotulo = "cadeia" (recomendado): o dipolo de UMA cadeia polipeptídica, a PRIMEIRA cadeia do
           arquivo .pdb ORIGINAL cujo número de resíduos está dentro do corte [corte_min, corte_max].
           (A ordem vem do .pdb, não do .pqr: o PDB2PQR reordena as cadeias em ordem alfabética.)
           O dipolo dessa cadeia usa só os átomos dela e a origem no centro DELA.
           As features (etapa 4) serão calculadas da sequência dessa mesma cadeia.
  rotulo = "entrada" (sensibilidade): o dipolo da entrada inteira (todas as cadeias juntas);
           o corte vale para o total de resíduos da entrada.
Corte de tamanho padrão: 50 a 1000 resíduos (na cadeia do rótulo).

As escolhas (origem, rótulo, corte) ficam gravadas em config_projeto.json. A etapa 5 confere
essa configuração e se recusa a montar o dataset se algo não bater.

Atenção: as cargas aqui são AMBER + PROPKA (pH 7), todos os átomos incluindo hidrogênios.
O servidor de Felder usa outro conjunto de cargas. Os NOSSOS valores não vão coincidir
exatamente com os do servidor; o importante é a consistência entre as proteínas.

Saídas
  dipolos.csv            uma linha por entrada INCLUÍDA; dipolo_D é o rótulo
  tabela_proteinas.csv   todas as entradas (incluídas e excluídas), com o motivo da exclusão
  tabela_proteinas.txt   a mesma tabela, alinhada para leitura
  resumo_selecao.txt     fluxo de seleção (quantas entraram/saíram e por quê) e
                         distribuição do tamanho das cadeias

Como usar:
  python3 03_calcular_dipolo_v7.py                      # pergunta origem, rótulo e corte
  python3 03_calcular_dipolo_v7.py --autoteste          # confere a fórmula com casos simples
  python3 03_calcular_dipolo_v7.py --origem geometrico  # sem perguntas (o que faltar vem de
                                                     # config_projeto.json ou do padrão)
  python3 03_calcular_dipolo_v7.py --origem massa --rotulo entrada --corte-min 50 --corte-max 800

Registro: cada execução grava logs/registro_<script>_<data_hora>.txt com tudo o que apareceu
na tela (perguntas, respostas, progresso, avisos e erros), com data e hora em cada linha.
"""
import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np

from util_execucao_v7 import (Etapa, Progresso, confirmar, exigir_arquivos, exigir_config, fmt_tempo,
                              gravar_config, hora_prevista, iniciar_registro, ler_config,
                              ler_resposta, modo_interativo, pasta_pdb_padrao, perguntar_numero,
                              perguntar_opcao, perguntar_pasta, perguntar_sim_nao, perguntar_texto,
                              rodar_com_relogio, sair)

PASTA_PQR = Path("pqr")
PASTA_PDB = Path("pdb")   # só para ler a ORDEM das cadeias no arquivo original
SAIDA = Path("dipolos.csv")
TABELA_CSV = Path("tabela_proteinas.csv")
TABELA_TXT = Path("tabela_proteinas.txt")
RESUMO = Path("resumo_selecao.txt")
E_ANGSTROM_PARA_DEBYE = 4.803  # mesmo fator usado por Felder et al. (2007)

MASSAS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "S": 32.06}
PESADOS = {"C", "N", "O", "S"}

PADRAO = {"origem": "geometrico", "rotulo": "cadeia", "corte_min": 50, "corte_max": 1000}
ORIGENS = {"geometrico": "centro geométrico dos átomos pesados (Felder et al., 2007)",
           "massa": "centro de massa (todos os átomos)"}
ROTULOS = {"cadeia": "dipolo da primeira cadeia dentro do corte (só os átomos dela)",
           "entrada": "dipolo da entrada inteira (todas as cadeias)"}

COLUNAS_TABELA = ["Código", "Arquivo PDB", "Nº resíduos", "Nº cadeias", "Cadeias",
                  "Resíduos por cadeia", "Carga líquida (e)", "Momento de dipolo (D)",
                  "Momento de dipolo por cadeia (D)", "Cadeia do rótulo", "Rótulo (D)", "Situação"]


# --------------------------------------------------------------------------
# Leitura e cálculo
# --------------------------------------------------------------------------
def elemento(nome_atomo):
    """Elemento = primeira LETRA do nome do átomo (ex.: '1HB' -> H, 'CA' -> C)."""
    for c in nome_atomo:
        if c.isalpha():
            return c.upper()
    return "?"


def ler_linha(linha):
    """(x, y, z, q) de uma linha ATOM de .pqr.
    O PDB2PQR separa os campos por espaço, mas coordenadas muito grandes podem 'grudar'
    (ex.: -100.123-200.456). Primeiro tenta separar por espaço; se não der 5 campos,
    usa as colunas fixas do formato PDB (x=31-38, y=39-46, z=47-54)."""
    campos = linha[30:].split()
    if len(campos) >= 5:
        return float(campos[0]), float(campos[1]), float(campos[2]), float(campos[3])
    x, y, z = float(linha[30:38]), float(linha[38:46]), float(linha[46:54])
    return x, y, z, float(linha[54:].split()[0])


def ler_pqr(caminho):
    """Só linhas ATOM (proteína; HETATM = ligantes e íons ficam de fora).
    Devolve cadeia de cada átomo, elementos, posições (N,3), cargas (N,),
    resíduos por cadeia {cadeia: set} e a ordem das cadeias no arquivo."""
    cad, elems, pos, cargas = [], [], [], []
    residuos, ordem = {}, []
    with open(caminho) as f:
        for linha in f:
            if not linha.startswith("ATOM"):
                continue
            c = linha[21].strip() or "_"          # cadeia sem identificador vira "_"
            x, y, z, q = ler_linha(linha)
            if c not in residuos:
                residuos[c] = set()
                ordem.append(c)
            residuos[c].add((linha[22:26], linha[26]))  # número do resíduo + código de inserção
            cad.append(c)
            elems.append(elemento(linha[12:16]))
            pos.append((x, y, z))
            cargas.append(q)
    return np.array(cad), elems, np.array(pos, float).reshape(-1, 3), np.array(cargas, float), residuos, ordem


def origens(elems, pos):
    """As duas origens possíveis para um conjunto de átomos."""
    elems = np.asarray(elems)
    pesado = np.isin(elems, list(PESADOS))
    massa = np.array([MASSAS.get(e, 12.0) for e in elems])
    r_geo = pos[pesado].mean(axis=0) if pesado.any() else pos.mean(axis=0)
    r_cm = (pos * massa[:, None]).sum(axis=0) / massa.sum()
    return r_geo, r_cm


def modulo(pos, q, r0):
    mu = (q[:, None] * (pos - r0)).sum(axis=0)
    return float(np.linalg.norm(mu) * E_ANGSTROM_PARA_DEBYE)


def dipolo(elems, pos, q):
    """(dipolo_geometrico, dipolo_centro_de_massa, carga_liquida) em D, D e e."""
    r_geo, r_cm = origens(elems, pos)
    return modulo(pos, q, r_geo), modulo(pos, q, r_cm), float(q.sum())


def ordem_no_pdb(caminho):
    """Ordem em que as cadeias aparecem nas linhas ATOM do .pdb original (ou None)."""
    if caminho is None or not Path(caminho).exists():
        return None
    ordem = []
    with open(caminho) as f:
        for linha in f:
            if linha.startswith("ATOM"):
                c = linha[21].strip() or "_"
                if c not in ordem:
                    ordem.append(c)
            elif linha.startswith("ENDMDL"):
                break                               # RMN: basta o primeiro modelo
    return ordem


def analisar(caminho, pdb=None):
    """Dipolo da entrada inteira e de cada cadeia (cada cadeia com a SUA origem).
    Se o .pdb original for dado, as cadeias ficam na ordem dele (o PDB2PQR reordena)."""
    cad, elems, pos, q, residuos, ordem = ler_pqr(caminho)
    ordem_pdb = ordem_no_pdb(pdb)
    if ordem_pdb:
        # O PDB2PQR dá nome às cadeias SEM identificador (ex.: o "_" do .pdb vira "A" no .pqr).
        # As cadeias que só existem no .pqr recebem, na ordem, os nomes que só existem no .pdb,
        # para que o rótulo use o MESMO nome de cadeia que as etapas 4 e 4b leem do .pdb.
        so_pqr = [c for c in ordem if c not in ordem_pdb]
        so_pdb = [c for c in ordem_pdb if c not in residuos]
        if so_pqr and len(so_pqr) == len(so_pdb):
            troca = dict(zip(so_pqr, so_pdb))
            cad = np.array([troca.get(c, c) for c in cad])
            residuos = {troca.get(c, c): v for c, v in residuos.items()}
            ordem = [troca.get(c, c) for c in ordem]
        ordem = [c for c in ordem_pdb if c in residuos] + [c for c in ordem if c not in ordem_pdb]
    if len(q) == 0:
        raise ValueError("nenhum átomo ATOM")
    elems = np.array(elems)
    geo, cm, carga = dipolo(elems, pos, q)
    cadeias = []
    for c in ordem:
        m = cad == c
        g, mcm, qc = dipolo(elems[m], pos[m], q[m])
        cadeias.append({"id": c, "n_res": len(residuos[c]), "n_at": int(m.sum()),
                        "carga": qc, "geometrico": g, "massa": mcm})
    return {"n_res": sum(len(v) for v in residuos.values()), "n_at": len(q), "carga": carga,
            "geometrico": geo, "massa": cm, "cadeias": cadeias, "ordem_do_pdb": bool(ordem_pdb)}


def escolher_cadeia(cadeias, cmin, cmax):
    """Primeira cadeia (na ordem do arquivo) com cmin <= nº de resíduos <= cmax, ou None.
    O critério usa só o tamanho, nunca o dipolo: não há viés de seleção pelo rótulo."""
    for c in cadeias:
        if cmin <= c["n_res"] <= cmax:
            return c
    return None


def inteira(x):
    return abs(x - round(x)) < 0.05


# --------------------------------------------------------------------------
# Autoteste
# --------------------------------------------------------------------------
def autoteste():
    """Casos em que sabemos a resposta certa de cabeça."""
    res = []

    # 1) Duas cargas +1 e -1 a 1 Å: dipolo = 1 e·Å = 4.803 D (qualquer origem: sistema neutro)
    el = ["C", "C"]
    pos = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    q = np.array([1.0, -1.0])
    d, dcm, qt = dipolo(el, pos, q)
    res.append(abs(d - 4.803) < 1e-6 and abs(dcm - 4.803) < 1e-6 and abs(qt) < 1e-9)
    print(f"[{'OK' if res[-1] else 'ERRO'}] +1/-1 a 1 Å -> {d:.3f} D nas duas origens (esperado 4.803)")

    # 2) Translação não muda o dipolo de um sistema neutro
    d2, _, _ = dipolo(el, pos + np.array([50.0, -20, 7]), q)
    res.append(abs(d2 - d) < 1e-6)
    print(f"[{'OK' if res[-1] else 'ERRO'}] translação (sistema neutro) -> {d2:.3f} D (igual)")

    # 3) Cargas simétricas em torno do centro: dipolo zero
    el3 = ["C"] * 4
    pos3 = np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0]])
    d3, _, _ = dipolo(el3, pos3, np.array([1.0, 1.0, -1.0, -1.0]))
    res.append(d3 < 1e-6)
    print(f"[{'OK' if res[-1] else 'ERRO'}] distribuição simétrica -> {d3:.3f} D (esperado 0)")

    # 4) Sistema carregado: as duas origens dão valores diferentes, e a diferença é a prevista.
    #    Carga +1 em (0,0,0) num C e um H neutro em (2,0,0):
    #    centro geométrico (só pesados) = (0,0,0) -> mu = 0
    #    centro de massa = (2*1.008/13.019, 0, 0) -> mu = 1 * 0.15485 Å
    el4, pos4, q4 = ["C", "H"], np.array([[0.0, 0, 0], [2.0, 0, 0]]), np.array([1.0, 0.0])
    g4, m4, _ = dipolo(el4, pos4, q4)
    esperado = 2 * 1.008 / (12.011 + 1.008) * 4.803
    res.append(g4 < 1e-9 and abs(m4 - esperado) < 1e-6)
    print(f"[{'OK' if res[-1] else 'ERRO'}] sistema com carga +1: geométrico {g4:.3f} D, "
          f"centro de massa {m4:.3f} D (esperado 0 e {esperado:.3f})")

    # 5) Leitura do .pqr: coordenadas "grudadas", duas cadeias, HETATM ignorado,
    #    código de inserção conta como resíduo novo, cadeia sem identificador vira "_"
    pqr = (
        "ATOM      1  N   ALA P   1       0.000   0.000   0.000  1.0000 1.8240\n"
        "ATOM      2  CA  ALA P   1       1.000   0.000   0.000 -1.0000 1.9080\n"
        "ATOM      3  N   GLY A   1    -100.123-200.456 -10.000  0.5000 1.8240\n"
        "ATOM      4  CA  GLY A   2    -101.123-200.456 -10.000 -0.5000 1.9080\n"
        "ATOM      5  CA  GLY A   2A   -102.123-200.456 -10.000  0.0000 1.9080\n"
        "HETATM    6 ZN    ZN A 301       5.000   5.000   5.000  2.0000 1.4000\n"
        "ATOM      7  CA  SER     1       3.000   0.000   0.000  0.0000 1.9080\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".pqr", delete=False) as t:
        t.write(pqr)
    e = analisar(t.name)
    ids = [c["id"] for c in e["cadeias"]]
    a = e["cadeias"][1]
    ok5 = (ids == ["P", "A", "_"] and e["n_at"] == 6 and a["n_res"] == 3
           and abs(a["geometrico"] - 0.5 * 4.803) < 1e-6 and abs(e["carga"]) < 1e-9)
    res.append(ok5)
    print(f"[{'OK' if ok5 else 'ERRO'}] leitura do .pqr: cadeias {ids}, {e['n_at']} átomos, "
          f"cadeia A com {a['n_res']} resíduos e {a['geometrico']:.3f} D (esperado P,A,_ ; 6 ; 3 ; 2.401)")

    # 5b) Ordem das cadeias vem do .pdb original quando ele existe
    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as t2:
        t2.write("ATOM      1  CA  SER     1       3.000   0.000   0.000  1.00  0.00           C\n"
                 "ATOM      2  CA  GLY A   1       0.000   0.000   0.000  1.00  0.00           C\n"
                 "ATOM      3  CA  ALA P   1       0.000   0.000   0.000  1.00  0.00           C\n")
    ids2 = [c["id"] for c in analisar(t.name, t2.name)["cadeias"]]
    res.append(ids2 == ["_", "A", "P"])
    print(f"[{'OK' if res[-1] else 'ERRO'}] ordem das cadeias segue o .pdb original: {ids2} (esperado _, A, P)")

    # 5c) Cadeia sem identificador no .pdb que o PDB2PQR chamou de "A": volta a se chamar "_"
    with tempfile.NamedTemporaryFile("w", suffix=".pqr", delete=False) as t3:
        t3.write("ATOM      1  CA  GLY A   1       0.000   0.000   0.000  1.0000 1.9080\n"
                 "ATOM      2  CA  GLY A   2       1.000   0.000   0.000 -1.0000 1.9080\n")
    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as t4:
        t4.write("ATOM      1  CA  GLY     1       0.000   0.000   0.000  1.00  0.00           C\n"
                 "ATOM      2  CA  GLY     2       1.000   0.000   0.000  1.00  0.00           C\n")
    ids3 = [c["id"] for c in analisar(t3.name, t4.name)["cadeias"]]
    res.append(ids3 == ["_"])
    print(f"[{'OK' if res[-1] else 'ERRO'}] cadeia sem nome no .pdb (o PDB2PQR chamou de A): {ids3} (esperado _)")

    # 6) Escolha da cadeia: pula a primeira se estiver fora do corte; nenhuma -> None
    cads = [{"id": "P", "n_res": 20}, {"id": "A", "n_res": 300}, {"id": "B", "n_res": 300}]
    ok6 = (escolher_cadeia(cads, 50, 1000)["id"] == "A"
           and escolher_cadeia(cads, 400, 1000) is None
           and escolher_cadeia(cads, 10, 1000)["id"] == "P")
    res.append(ok6)
    print(f"[{'OK' if ok6 else 'ERRO'}] escolha da cadeia do rótulo (pula a curta; nenhuma no corte -> excluída)")

    print("\nAutoteste passou." if all(res) else "\nAutoteste FALHOU.")


# --------------------------------------------------------------------------
# Escolhas
# --------------------------------------------------------------------------
def resolver_escolhas(args):
    """Argumentos > config_projeto.json > padrão. No modo interativo, pergunta."""
    anterior = ler_config()
    base = {k: anterior.get(k, v) for k, v in PADRAO.items()}
    if modo_interativo():
        print("Etapa 3: calcular o dipolo e definir o rótulo.")
        if anterior:
            print(f"(Já existe config_projeto.json de {anterior.get('definido_em', '?')}; "
                  "as respostas padrão abaixo vêm dele.)")
        cfg = {}
        cfg["origem"] = perguntar_opcao(
            "Ponto de referência (origem) do dipolo que vira o RÓTULO? (as duas são calculadas)",
            [("geometrico", ORIGENS["geometrico"] + "  [recomendado]"),
             ("massa", ORIGENS["massa"])], base["origem"])
        cfg["rotulo"] = perguntar_opcao(
            "O que é o rótulo?",
            [("cadeia", ROTULOS["cadeia"] + "  [recomendado]"),
             ("entrada", ROTULOS["entrada"] + "  [análise de sensibilidade]")], base["rotulo"])
        alvo = "da cadeia do rótulo" if cfg["rotulo"] == "cadeia" else "da entrada"
        cfg["corte_min"] = perguntar_numero(f"Corte: nº MÍNIMO de resíduos {alvo}", base["corte_min"], int, 1)
        cfg["corte_max"] = perguntar_numero(f"Corte: nº MÁXIMO de resíduos {alvo}", base["corte_max"], int,
                                            cfg["corte_min"])
    else:
        cfg = {"origem": args.origem or base["origem"], "rotulo": args.rotulo or base["rotulo"],
               "corte_min": args.corte_min if args.corte_min is not None else base["corte_min"],
               "corte_max": args.corte_max if args.corte_max is not None else base["corte_max"]}
    if cfg["corte_min"] > cfg["corte_max"]:
        sair("corte_min maior que corte_max.")

    mudou = [k for k in PADRAO if anterior and anterior.get(k) != cfg[k]]
    if mudou:
        print("\n*** ATENÇÃO: estas escolhas DIFEREM do config_projeto.json anterior: "
              + ", ".join(f"{k} ({anterior.get(k)} -> {cfg[k]})" for k in mudou))
        print("    O rótulo vai mudar. Refaça depois as etapas 4, 4b, 5 e 6 (nessa ordem).")
        print("    Se o teste já tiver sido usado (06 --final), declare a mudança no trabalho. ***")
        if modo_interativo() and not perguntar_sim_nao("Continuar mesmo assim?", False):
            sair("Cancelado. Nada foi alterado.")
    return cfg


# --------------------------------------------------------------------------
# Saídas
# --------------------------------------------------------------------------
def gravar_txt(linhas, cfg, caminho):
    """Tabela alinhada em colunas (números à direita, texto à esquerda)."""
    numericas = {"Nº resíduos", "Nº cadeias", "Carga líquida (e)", "Momento de dipolo (D)", "Rótulo (D)"}
    larg = {c: max(len(c), *(len(str(l[c])) for l in linhas)) if linhas else len(c) for c in COLUNAS_TABELA}

    def fmt(c, v):
        v = str(v)
        return v.rjust(larg[c]) if c in numericas else v.ljust(larg[c])

    with open(caminho, "w", encoding="utf-8") as f:
        f.write(f"# Origem do dipolo: {ORIGENS[cfg['origem']]}\n")
        f.write(f"# Rótulo: {ROTULOS[cfg['rotulo']]}; corte {cfg['corte_min']}-{cfg['corte_max']} resíduos\n")
        f.write("# 'Momento de dipolo (D)' = entrada inteira; 'por cadeia' = cada cadeia com a sua própria origem\n")
        f.write("  ".join(fmt(c, c) for c in COLUNAS_TABELA).rstrip() + "\n")
        f.write("  ".join("-" * larg[c] for c in COLUNAS_TABELA) + "\n")
        for l in linhas:
            f.write("  ".join(fmt(c, l[c]) for c in COLUNAS_TABELA).rstrip() + "\n")


def calcular_tudo(cfg):
    o, cmin, cmax = cfg["origem"], cfg["corte_min"], cfg["corte_max"]
    arquivos = sorted(PASTA_PQR.glob("*.pqr"))
    if not arquivos:
        sair(f"Nenhum .pqr em {PASTA_PQR}/. Rode antes a etapa 2.")
    if not PASTA_PDB.is_dir() or not any(PASTA_PDB.glob("*.pdb")):
        sair(f"Pasta dos .pdb originais '{PASTA_PDB}' não existe ou não tem .pdb. Ela é necessária "
                         "para a ordem e os nomes das cadeias. Use --pasta-pdb <pasta usada no 02>.")
    falhas_pqr = {}
    if Path("falhas_pqr.txt").exists():
        for l in Path("falhas_pqr.txt").read_text().splitlines():
            if "\t" in l:
                pid, msg = l.split("\t", 1)
                falhas_pqr[pid] = msg

    confirmar({"arquivos .pqr": len(arquivos),
               "falhas do PDB2PQR (entram na tabela como excluídas)": len(falhas_pqr),
               "pasta dos .pdb originais (ordem das cadeias)": str(PASTA_PDB),
               "origem do rótulo": ORIGENS[o],
               "rótulo": ROTULOS[cfg["rotulo"]],
               "corte de tamanho": f"{cmin} a {cmax} resíduos"})

    linhas, tabela, problemas = [], [], []
    tam_cadeias, primeira_fora, resgatadas, sem_ordem = [], 0, 0, 0
    motivos = {}
    with Etapa(f"Calculando dipolos de {len(arquivos)} entradas", "03"):
        prog = Progresso(len(arquivos), "dipolo", a_cada=max(1, min(500, len(arquivos) // 20)))
        for arq in arquivos:
            pid = arq.stem
            prog.passo()
            try:
                e = analisar(arq, PASTA_PDB / f"{pid}.pdb")
                sem_ordem += not e["ordem_do_pdb"]
                if not np.isfinite(e["geometrico"]):
                    raise ValueError("dipolo não finito")
            except Exception as ex:
                problemas.append(f"{pid}\t{ex}")
                tabela.append({c: "" for c in COLUNAS_TABELA} | {
                    "Código": pid, "Arquivo PDB": f"{pid}.pdb", "Situação": f"excluída: erro ao ler o PQR ({ex})"})
                motivos["erro ao ler o PQR"] = motivos.get("erro ao ler o PQR", 0) + 1
                continue
            cads = e["cadeias"]
            tam_cadeias += [c["n_res"] for c in cads]

            if cfg["rotulo"] == "cadeia":
                esc = escolher_cadeia(cads, cmin, cmax)
                if not (cmin <= cads[0]["n_res"] <= cmax):
                    primeira_fora += 1
                    resgatadas += esc is not None
                if esc is None:
                    if all(c["n_res"] < cmin for c in cads):
                        motivo = f"todas as cadeias com menos de {cmin} resíduos"
                    elif all(c["n_res"] > cmax for c in cads):
                        motivo = f"todas as cadeias com mais de {cmax} resíduos"
                    else:
                        motivo = f"nenhuma cadeia entre {cmin} e {cmax} resíduos"
                else:
                    motivo = ""
                alvo = esc
            else:
                motivo = "" if cmin <= e["n_res"] <= cmax else \
                    (f"entrada com menos de {cmin} resíduos" if e["n_res"] < cmin
                     else f"entrada com mais de {cmax} resíduos")
                alvo = None if motivo else {"id": "", "n_res": e["n_res"], "n_at": e["n_at"],
                                            "carga": e["carga"], "geometrico": e["geometrico"],
                                            "massa": e["massa"]}
            if motivo:
                motivos[motivo] = motivos.get(motivo, 0) + 1

            tabela.append({
                "Código": pid, "Arquivo PDB": f"{pid}.pdb", "Nº resíduos": e["n_res"],
                "Nº cadeias": len(cads), "Cadeias": ", ".join(c["id"] for c in cads),
                "Resíduos por cadeia": "; ".join(f"{c['id']}={c['n_res']}" for c in cads),
                "Carga líquida (e)": f"{e['carga']:.3f}", "Momento de dipolo (D)": f"{e[o]:.2f}",
                "Momento de dipolo por cadeia (D)": "; ".join(f"{c['id']}={c[o]:.1f}" for c in cads),
                "Cadeia do rótulo": (alvo["id"] or "(entrada)") if alvo else "",
                "Rótulo (D)": f"{alvo[o]:.2f}" if alvo else "",
                "Situação": "incluída" if alvo else f"excluída: {motivo}"})
            if alvo is None:
                continue
            linhas.append({
                "pdb_id": pid, "cadeia": alvo["id"], "n_atomos": alvo["n_at"],
                "n_residuos": alvo["n_res"], "carga_liquida": round(alvo["carga"], 4),
                "carga_inteira": inteira(alvo["carga"]),
                "dipolo_D": round(alvo[o], 3),
                "dipolo_geom": round(alvo["geometrico"], 3), "dipolo_cm": round(alvo["massa"], 3),
                "dipolo_por_residuo": round(alvo[o] / alvo["n_res"], 4), "origem": o,
                "n_cadeias_entrada": len(cads), "n_residuos_entrada": e["n_res"],
                "carga_liquida_entrada": round(e["carga"], 4), "dipolo_entrada_D": round(e[o], 3)})

    for pid, msg in sorted(falhas_pqr.items()):
        if not (PASTA_PQR / f"{pid}.pqr").exists():
            tabela.append({c: "" for c in COLUNAS_TABELA} | {
                "Código": pid, "Arquivo PDB": f"{pid}.pdb", "Situação": f"excluída: falha no PDB2PQR ({msg})"})
            motivos["falha no PDB2PQR"] = motivos.get("falha no PDB2PQR", 0) + 1

    with Etapa("Gravando dipolos.csv e a tabela de proteínas", "03"):
        campos = ["pdb_id", "cadeia", "n_atomos", "n_residuos", "carga_liquida", "carga_inteira",
                  "dipolo_D", "dipolo_geom", "dipolo_cm", "dipolo_por_residuo", "origem",
                  "n_cadeias_entrada", "n_residuos_entrada", "carga_liquida_entrada", "dipolo_entrada_D"]
        with open(SAIDA, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=campos)
            w.writeheader()
            w.writerows(linhas)
        tabela.sort(key=lambda l: l["Código"])
        with open(TABELA_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUNAS_TABELA)
            w.writeheader()
            w.writerows(tabela)
        gravar_txt(tabela, cfg, TABELA_TXT)
        Path("falhas_dipolo.txt").write_text("\n".join(problemas) + ("\n" if problemas else ""))
        gravar_config(cfg)   # só grava depois que o rótulo foi escrito com sucesso

    # ---- resumo da seleção (vai para a tela e para resumo_selecao.txt) ----
    r = []
    n_total = len(arquivos) + sum(1 for p in falhas_pqr if not (PASTA_PQR / f"{p}.pqr").exists())
    r.append(f"Configuração: origem = {o} | rótulo = {cfg['rotulo']} | corte = {cmin}-{cmax} resíduos")
    r.append("")
    r.append("FLUXO DE SELEÇÃO")
    r.append(f"  Entradas no início (com .pqr ou com falha registrada no PDB2PQR): {n_total}")
    for m, n in sorted(motivos.items(), key=lambda x: -x[1]):
        r.append(f"  - excluídas: {m}: {n}")
    r.append(f"  = Incluídas no dataset: {len(linhas)}")
    if cfg["rotulo"] == "cadeia":
        r.append(f"  Entradas em que a 1ª cadeia estava fora do corte: {primeira_fora} "
                 f"(destas, {resgatadas} usaram a cadeia seguinte dentro do corte)")
    if tam_cadeias:
        t = np.array(tam_cadeias)
        p = np.percentile(t, [1, 5, 25, 50, 75, 95, 99])
        r.append("")
        r.append(f"TAMANHO DE TODAS AS CADEIAS ({len(t)} cadeias, nº de resíduos)")
        r.append(f"  mínimo {t.min()} | P1 {p[0]:.0f} | P5 {p[1]:.0f} | P25 {p[2]:.0f} | mediana {p[3]:.0f} | "
                 f"P75 {p[4]:.0f} | P95 {p[5]:.0f} | P99 {p[6]:.0f} | máximo {t.max()}")
        r.append(f"  abaixo de {cmin}: {(t < cmin).sum()} ({100 * (t < cmin).mean():.1f}%) | "
                 f"acima de {cmax}: {(t > cmax).sum()} ({100 * (t > cmax).mean():.1f}%)")
    if linhas:
        v = np.array([l["dipolo_D"] for l in linhas])
        nao_int = sum(not l["carga_inteira"] for l in linhas)
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        r.append("")
        r.append(f"RÓTULO (dipolo_D, origem {o}) nas {len(linhas)} entradas incluídas")
        r.append(f"  mínimo {v.min():.0f} | Q1 {q1:.0f} | mediana {q2:.0f} | Q3 {q3:.0f} | "
                 f"máximo {v.max():.0f} | média {v.mean():.0f} D")
        r.append(f"  carga líquida não inteira (desconfie do PQR): {nao_int}")
        g, m = np.array([l["dipolo_geom"] for l in linhas]), np.array([l["dipolo_cm"] for l in linhas])
        dif = np.abs(g - m) / np.maximum(g, 1e-9)
        r.append(f"  diferença relativa entre as origens (geométrico x massa): mediana "
                 f"{100 * np.median(dif):.1f}%, P95 {100 * np.percentile(dif, 95):.1f}%")
    if sem_ordem:
        r.append("")
        r.append(f"AVISO: {sem_ordem} entradas sem o .pdb original em {PASTA_PDB}/: a ordem das cadeias "
                 "veio do .pqr (alfabética). Use --pasta-pdb para apontar a pasta certa.")
    texto = "\n".join(r)
    print("\n" + texto)
    RESUMO.write_text(texto + "\n", encoding="utf-8")
    print(f"\nSalvo: {SAIDA} ({len(linhas)} entradas), {TABELA_CSV}, {TABELA_TXT}, {RESUMO}")
    if problemas:
        print(f"Erros de leitura: {len(problemas)} (ver falhas_dipolo.txt)")
    print("Próximo passo: python3 04_features_v7.py")


if __name__ == "__main__":
    iniciar_registro(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--autoteste", action="store_true")
    ap.add_argument("--origem", choices=list(ORIGENS), help="origem do dipolo do rótulo")
    ap.add_argument("--rotulo", choices=list(ROTULOS), help="cadeia (recomendado) ou entrada")
    ap.add_argument("--corte-min", type=int, help="nº mínimo de resíduos (padrão 50)")
    ap.add_argument("--corte-max", type=int, help="nº máximo de resíduos (padrão 1000)")
    ap.add_argument("--pasta-pdb", default=pasta_pdb_padrao(),
                    help="pasta dos .pdb originais (ordem e nomes das cadeias; padrão: a definida no 01)")
    args = ap.parse_args()
    if args.autoteste:
        autoteste()
    else:
        PASTA_PDB = Path(args.pasta_pdb)
        cfg = resolver_escolhas(args)
        if modo_interativo():
            PASTA_PDB = Path(perguntar_pasta("Pasta dos .pdb originais (a mesma do 02; usada para a ordem "
                                             "e os nomes das cadeias)", args.pasta_pdb, exigir_pdb=True))
        calcular_tudo(cfg)
