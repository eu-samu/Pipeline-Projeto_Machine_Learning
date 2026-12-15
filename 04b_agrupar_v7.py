"""
Etapa 4b: agrupar as entradas por identidade de sequência (para dividir treino/teste por grupo).

Por quê
  A amostra nova NÃO tem um representante por grupo de 30%: há muitas entradas da mesma
  proteína (e de proteínas quase iguais). Para o teste ser honesto, todas as entradas de
  um mesmo grupo precisam ficar do mesmo lado da divisão (etapas 5, 6 e 6b usam grupos.csv).

Como funciona
  1. Lê a sequência de cada CADEIA de cada .pdb (mesma leitura do 04_features_v7.py). No modo
     "cadeia" (padrão; coluna "cadeia" de dipolos.csv preenchida) só a cadeia do rótulo entra:
     o objeto de cada exemplo é essa cadeia, então é ela que define a redundância.
  2. Agrupa as cadeias por identidade de sequência de 30% com o MMseqs2:
        mmseqs easy-cluster cadeias.fasta mmseqs_saida/clu tmp --min-seq-id 0.3 -c 0.8 --cov-mode 0 -s 7.5
     (identidade mínima 30%, cobertura mínima 80% das duas sequências, sensibilidade 7.5.
      Esses parâmetros são ESCOLHAS deste script: declare-os no texto do trabalho.)
  3. Junta entradas por componente conexo: duas entradas ficam no mesmo grupo se tiverem
     alguma cadeia no mesmo agrupamento. Assim um complexo vai junto com todas as proteínas
     parecidas com qualquer uma das suas cadeias.
     CUIDADO: cadeias muito comuns (lisozima, anticorpos, ubiquitina, ...) podem juntar muitas
     entradas em UM grupo gigante. O script mostra o tamanho do maior grupo.

Três jeitos de rodar (sem argumentos, o script pergunta qual)
  A) mmseqs instalado (conda install -c bioconda mmseqs2  ou  apt install mmseqs2):
        python3 04b_agrupar_v7.py --mmseqs
  B) rodar o mmseqs por fora: o script grava cadeias.fasta e mostra o comando; depois:
        python3 04b_agrupar_v7.py --tsv mmseqs_saida/clu_cluster.tsv
     (primeiro:  python3 04b_agrupar_v7.py --so-fasta)
  C) TESTE apenas, sem mmseqs: --fallback-exato agrupa só sequências IDÊNTICAS. Isso NÃO é
     30% de identidade e NÃO deve ser usado nos resultados do trabalho.

Entrada: dipolos.csv e os .pdb (pasta definida no 01; --pasta-pdb)   Saídas: cadeias.fasta, grupos.csv

Registro: cada execução grava logs/registro_<script>_<data_hora>.txt com tudo o que apareceu
na tela (perguntas, respostas, progresso, avisos e erros), com data e hora em cada linha.
"""
import argparse
import importlib.util
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from util_execucao_v7 import (Etapa, Progresso, confirmar, exigir_arquivos, exigir_config, fmt_tempo,
                              gravar_config, hora_prevista, iniciar_registro, ler_config,
                              ler_resposta, modo_interativo, pasta_pdb_padrao, perguntar_numero,
                              perguntar_opcao, perguntar_pasta, perguntar_sim_nao, perguntar_texto,
                              rodar_com_relogio, sair)

MIN_RES_CADEIA = 10        # cadeias menores (peptídeos) ficam de fora do agrupamento
ID_MIN, COB_MIN, SENS = "0.3", "0.8", "7.5"


def carregar_leitor():
    """Reaproveita ler_cadeias de 04_features_v7.py (o nome começa com número: importlib)."""
    caminho = Path(__file__).with_name("04_features_v7.py")
    spec = importlib.util.spec_from_file_location("features04", caminho)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ler_cadeias


def gravar_fasta(ids, pasta_pdb, fasta, cadeia_de=None):
    ler_cadeias = carregar_leitor()
    cad_de, seq_de, falhas, sem_cadeia = {}, {}, [], []
    prog = Progresso(len(ids), "lendo .pdb", a_cada=max(1, min(1000, len(ids) // 20)))
    with open(fasta, "w") as f:
        for i, pid in enumerate(ids, 1):
            prog.passo()
            try:
                cadeias, _ = ler_cadeias(Path(pasta_pdb) / f"{pid}.pdb")
            except Exception as e:
                falhas.append(f"{pid}\t{e}")
                continue
            nomes = []
            alvo = (cadeia_de or {}).get(pid, "")
            if alvo:                       # modo primeira cadeia: só ela entra no agrupamento
                cadeias = {alvo: cadeias[alvo]} if alvo in cadeias else {}
            for k, (c, seq) in enumerate(cadeias.items()):
                if len(seq) < MIN_RES_CADEIA:
                    continue
                nome = f"{pid}__{k}"
                f.write(f">{nome}\n{seq}\n")
                nomes.append(nome)
                seq_de[nome] = seq
            if nomes:
                cad_de[pid] = nomes
            else:
                sem_cadeia.append(pid)
    return cad_de, seq_de, falhas, sem_cadeia


def ler_tsv(tsv):
    """clu_cluster.tsv do mmseqs: 'representante<TAB>membro' -> {membro: representante}."""
    rep = {}
    with open(tsv) as f:
        for linha in f:
            a, b = linha.rstrip("\n").split("\t")[:2]
            rep[b] = a
    return rep


def agrupar_entradas(cad_de, rep_de):
    """Componentes conexos: entradas que compartilham algum agrupamento de cadeia."""
    pai = {}

    def achar(x):
        while pai.setdefault(x, x) != x:
            pai[x] = pai[pai[x]]
            x = pai[x]
        return x

    def unir(a, b):
        ra, rb = achar(a), achar(b)
        if ra != rb:
            pai[ra] = rb

    for pid, nomes in cad_de.items():
        achar(("e", pid))
        for n in nomes:
            unir(("e", pid), ("c", rep_de[n]))
    comp = defaultdict(list)
    for pid in cad_de:
        comp[achar(("e", pid))].append(pid)
    return list(comp.values())


def main(a):
    pasta = Path(a.pasta)
    exigir_arquivos(pasta, ["dipolos.csv"], "Rode antes a etapa 3 (03_calcular_dipolo_v7.py).")
    dip = pd.read_csv(pasta / "dipolos.csv", dtype={"cadeia": str}).fillna({"cadeia": ""})
    ids = dip["pdb_id"].tolist()
    cadeia_de = dict(zip(dip["pdb_id"], dip["cadeia"])) if "cadeia" in dip.columns else {}
    fasta = pasta / "cadeias.fasta"
    pasta_pdb = Path(a.pasta_pdb)
    modo = ("só gravar o FASTA" if a.so_fasta else "TESTE: sequências idênticas" if a.fallback_exato
            else f"ler {a.tsv}" if a.tsv else "rodar o MMseqs2 aqui")
    confirmar({"entradas em dipolos.csv": len(ids), "pasta dos .pdb": str(pasta_pdb),
               "cadeias que entram": "só a cadeia do rótulo" if any(cadeia_de.values()) else "todas",
               "agrupamento": modo,
               "parâmetros MMseqs2": f"identidade >= {ID_MIN}, cobertura >= {COB_MIN} (cov-mode 0), -s {SENS}"})
    if not pasta_pdb.is_dir() or not any(pasta_pdb.glob("*.pdb")):
        sair(f"Pasta '{pasta_pdb}' não existe ou não tem .pdb. Use --pasta-pdb <pasta usada no 02>.")
    with Etapa("Lendo as sequências e gravando cadeias.fasta", "04b"):
        cad_de, seq_de, falhas, sem_cadeia = gravar_fasta(ids, pasta_pdb, fasta, cadeia_de)
    if len(falhas) + len(sem_cadeia) > 0.05 * len(ids):
        print("Exemplos:", *(falhas + sem_cadeia)[:5], sep="\n   ")
        sair(f"{len(falhas)} falhas de leitura e {len(sem_cadeia)} entradas sem cadeia (mais de 5%). "
                         "Confira a pasta dos .pdb e falhas_agrupar.txt antes de agrupar.")
    print(f"Cadeias gravadas: {len(seq_de)} em {fasta} | entradas sem cadeia utilizável: "
          f"{len(sem_cadeia)} | falhas de leitura: {len(falhas)}")
    (pasta / "falhas_agrupar.txt").write_text("\n".join(falhas + sem_cadeia) + "\n")

    if a.so_fasta:
        print("\nRode o MMseqs2 por fora com:\n"
              f"  mmseqs easy-cluster {fasta} mmseqs_saida/clu mmseqs_tmp --min-seq-id {ID_MIN} "
              f"-c {COB_MIN} --cov-mode 0 -s {SENS}\n"
              "e depois:  python3 04b_agrupar_v7.py --tsv mmseqs_saida/clu_cluster.tsv")
        return

    if a.fallback_exato:
        print("\n*** ATENÇÃO: --fallback-exato agrupa só sequências IDÊNTICAS, não 30% de "
              "identidade. Use SÓ para testar o pipeline. ***")
        por_seq = {}
        rep_de = {n: por_seq.setdefault(s, n) for n, s in seq_de.items()}
    else:
        if a.tsv:
            tsv = Path(a.tsv)
        else:
            if shutil.which("mmseqs") is None:
                sair("mmseqs não encontrado. Instale o MMseqs2, ou rode com --so-fasta "
                                 "(e depois --tsv), ou --fallback-exato (só para teste).")
            saida = pasta / "mmseqs_saida"
            saida.mkdir(exist_ok=True)
            cmd = ["mmseqs", "easy-cluster", str(fasta), str(saida / "clu"), str(pasta / "mmseqs_tmp"),
                   "--min-seq-id", ID_MIN, "-c", COB_MIN, "--cov-mode", "0", "-s", SENS, "-v", "1"]
            print("\nRodando:", " ".join(cmd))
            with Etapa("MMseqs2 easy-cluster", "04b"):
                rodar_com_relogio(cmd, "mmseqs")
            tsv = saida / "clu_cluster.tsv"
        rep_de = ler_tsv(tsv)
        faltam = set(seq_de) - set(rep_de)
        assert not faltam, f"{len(faltam)} cadeias do fasta não aparecem no .tsv (ex.: {sorted(faltam)[:3]})"

    grupos = agrupar_entradas(cad_de, rep_de)
    linhas = []
    for gi, membros in enumerate(sorted(grupos, key=len, reverse=True), 1):
        for pid in membros:
            linhas.append({"pdb_id": pid, "grupo": f"g{gi:05d}", "tamanho_grupo": len(membros)})
    df = pd.DataFrame(linhas)
    df.to_csv(pasta / "grupos.csv", index=False)

    tam = Counter(len(g) for g in grupos)
    n = len(df)
    print(f"\nEntradas agrupadas: {n} | grupos: {len(grupos)}")
    print(f"Grupos com 1 entrada: {tam[1]} | com 2 a 5: {sum(v for k, v in tam.items() if 2 <= k <= 5)} "
          f"| com mais de 5: {sum(v for k, v in tam.items() if k > 5)}")
    maiores = sorted((len(g) for g in grupos), reverse=True)[:5]
    print(f"Maiores grupos (nº de entradas): {maiores} | o maior tem {100 * maiores[0] / n:.1f}% das entradas")
    if maiores[0] / n > 0.10:
        print("AVISO: um único grupo tem mais de 10% das entradas. Ele cairá inteiro no treino "
              "ou no teste e pode desequilibrar a divisão. Veja a seção de limitações.")
    print(f"Salvo em {pasta / 'grupos.csv'}")
    print("Próximo passo: python3 05_montar_dataset_v7.py")


if __name__ == "__main__":
    iniciar_registro(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", default=".", help="pasta com dipolos.csv (e pdb/, se não usar --pasta-pdb)")
    ap.add_argument("--pasta-pdb", default=pasta_pdb_padrao(),
                    help="pasta com os .pdb (padrão: a definida no 01, ou pdb)")
    ap.add_argument("--so-fasta", action="store_true", help="só grava cadeias.fasta e mostra o comando")
    ap.add_argument("--tsv", help="clu_cluster.tsv de um mmseqs rodado por fora")
    ap.add_argument("--fallback-exato", action="store_true", help="SÓ TESTE: sequências idênticas")
    ap.add_argument("--mmseqs", action="store_true", help="rodar o MMseqs2 instalado (padrão)")
    a = ap.parse_args()
    if modo_interativo():
        print("Etapa 4b: agrupar as entradas por identidade de sequência (30%).")
        a.pasta_pdb = perguntar_pasta("Pasta com os .pdb originais (a mesma do 02, 03 e 04)",
                                      a.pasta_pdb, exigir_pdb=True)
        tem = shutil.which("mmseqs") is not None
        ops = ([("mmseqs", "rodar o MMseqs2 agora  [recomendado]")] if tem else []) + [
            ("so_fasta", "só gravar cadeias.fasta e mostrar o comando para rodar por fora"),
            ("tsv", "já rodei o MMseqs2 por fora: ler o clu_cluster.tsv"),
            ("fallback", "TESTE apenas: agrupar só sequências idênticas (NÃO usar nos resultados)")]
        if not tem:
            print("(MMseqs2 não encontrado neste computador.)")
        r = perguntar_opcao("Como agrupar?", ops, ops[0][0])
        a.so_fasta, a.fallback_exato = r == "so_fasta", r == "fallback"
        if r == "tsv":
            a.tsv = perguntar_texto("Caminho do .tsv", "mmseqs_saida/clu_cluster.tsv")
    main(a)
