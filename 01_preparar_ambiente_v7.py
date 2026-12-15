"""
Etapa 1 (v7): preparar e conferir o ambiente ANTES de rodar o pipeline (etapas 2 a 7).

O que este script faz
  1. Confere o Python (>= 3.9) e os pacotes usados pelos scripts (numpy, pandas, scipy,
     scikit-learn, biopython, matplotlib). Se faltar algum, pergunta se pode instalar com pip.
  2. Confere os programas externos: PDB2PQR (com PROPKA), usado na etapa 2, e MMseqs2, usado na
     etapa 4b. Mostra as versões (anote-as no texto do trabalho).
  3. Confere se todos os scripts da versão v7 estão na mesma pasta que este.
  4. Pergunta a pasta dos .pdb e examina os arquivos: quantos são, quantos estão vazios ou sem
     linhas ATOM, quantos têm cadeias sem identificador, quantos são de RMN com vários modelos.
     A lista dos problemas vai para ambiente_problemas_pdb.txt.
  5. Cria as pastas de trabalho (pqr, logs, logs_pdb2pqr, resultados, figuras) e confere o espaço
     livre em disco.
  6. Avisa se há arquivos de resultados de execuções anteriores (eles serão refeitos pelas etapas).
  7. Grava:
       ambiente_projeto.json   a pasta dos .pdb e as versões. As etapas 2, 3, 4 e 4b usam essa
                               pasta como resposta padrão, para você não ter que digitá-la de novo.
       versoes_ambiente.txt    as versões de tudo, prontas para a seção de Métodos.
  8. Se você quiser, roda os autotestes dos scripts 03, 04 e 06 (conferem as contas com casos de
     resposta conhecida).
  Como todos os scripts v7, grava em logs/registro_01_preparar_ambiente_v7_<data>.txt tudo o que
  apareceu na tela, com data e hora.

Como usar
  python3 01_preparar_ambiente_v7.py                     # pergunta tudo (recomendado)
  python3 01_preparar_ambiente_v7.py --pasta-pdb minha_pasta --autotestes   # sem perguntas
  python3 01_preparar_ambiente_v7.py --pasta-pdb minha_pasta --instalar     # instala o que faltar
"""
import argparse
import importlib
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from util_execucao_v7 import (VERSAO, Etapa, Progresso, confirmar, fmt_tempo, gravar_ambiente,
                              iniciar_registro, ler_ambiente, modo_interativo, perguntar_pasta,
                              perguntar_sim_nao, rodar_com_relogio, sair)

PACOTES = [  # (nome para importar, nome no pip, versão mínima recomendada)
    ("numpy", "numpy", "1.21"),
    ("pandas", "pandas", "1.3"),
    ("scipy", "scipy", "1.7"),
    ("sklearn", "scikit-learn", "1.1"),
    ("Bio", "biopython", "1.79"),
    ("matplotlib", "matplotlib", "3.5"),
]
SCRIPTS = ["util_execucao_v7.py", "util_grupos_v7.py", "02_preparar_pqr_v7.py", "03_calcular_dipolo_v7.py",
           "04_features_v7.py", "04b_agrupar_v7.py", "05_montar_dataset_v7.py", "06_modelos_v7.py",
           "06b_features_elasticnet_v7.py", "06c_dependencia_parcial_v7.py", "07c_graficos_teste_v7.py"]
PASTAS = ["pqr", "logs", "logs_pdb2pqr", "resultados", "figuras"]
RESULTADOS_ANTIGOS = ["config_projeto.json", "dipolos.csv", "features.csv", "grupos.csv", "dataset.csv",
                      "tabela_proteinas.csv", "resultados/cv_resumo.csv", "resultados/teste_resultados.csv"]
AUTOTESTES = ["03_calcular_dipolo_v7.py", "04_features_v7.py", "06_modelos_v7.py"]


def versao_num(txt):
    """'1.26.4' -> (1, 26, 4) para comparar."""
    out = []
    for p in str(txt).split("."):
        num = "".join(ch for ch in p if ch.isdigit())
        if not num:
            break
        out.append(int(num))
    return tuple(out)


def saida_de(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return (r.stdout + r.stderr).strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


# --------------------------------------------------------------------------
# 1 e 2: Python, pacotes e programas
# --------------------------------------------------------------------------
def conferir_python():
    v = sys.version_info
    ok = v >= (3, 9)
    print(f"  Python {platform.python_version()} ({sys.executable}) "
          f"{'OK' if ok else '-> PRECISA de 3.9 ou mais novo'}")
    if not ok:
        sair("Python antigo demais. Instale o Python 3.9 ou mais novo.")


def conferir_pacotes(instalar, interativo):
    versoes, faltam = {}, []
    for mod, pip, minimo in PACOTES:
        try:
            m = importlib.import_module(mod)
            v = getattr(m, "__version__", "?")
            versoes[pip] = v
            aviso = "" if versao_num(v) >= versao_num(minimo) else f"  (recomendado >= {minimo})"
            print(f"  {pip:<14} {v}{aviso}")
        except ImportError:
            print(f"  {pip:<14} NÃO INSTALADO")
            faltam.append(pip)
    if faltam:
        pode = instalar or (interativo and perguntar_sim_nao(
            f"Instalar agora com pip: {' '.join(faltam)}?", True))
        if pode:
            with Etapa(f"Instalando {' '.join(faltam)}", "01"):
                rodar_com_relogio([sys.executable, "-m", "pip", "install", *faltam], "pip")
            importlib.invalidate_caches()
            return conferir_pacotes(False, False)
        print(f"\n  Instale depois com:  {sys.executable} -m pip install {' '.join(faltam)}")
        print("  (Se o pip recusar por 'externally-managed-environment', crie um ambiente virtual:\n"
              "   python3 -m venv venv && source venv/bin/activate && pip install ...)")
    return versoes, faltam


def conferir_programas(instalar, interativo):
    progs = {}
    # PDB2PQR (+ PROPKA, que vem com ele)
    if shutil.which("pdb2pqr") is None:
        print("  pdb2pqr        NÃO ENCONTRADO (necessário na etapa 2)")
        pode = instalar or (interativo and perguntar_sim_nao("Instalar o PDB2PQR (e o PROPKA) com pip?", True))
        if pode:
            with Etapa("Instalando pdb2pqr", "01"):
                rodar_com_relogio([sys.executable, "-m", "pip", "install", "pdb2pqr"], "pip")
    if shutil.which("pdb2pqr"):
        txt = saida_de(["pdb2pqr", "--version"])
        progs["pdb2pqr"] = txt.splitlines()[-1] if txt else "?"
        print(f"  pdb2pqr        {progs['pdb2pqr']}  ({shutil.which('pdb2pqr')})")
    try:
        import propka
        progs["propka"] = getattr(propka, "__version__", "?")
        print(f"  propka         {progs['propka']}")
    except ImportError:
        print("  propka         NÃO INSTALADO (vem junto com o pdb2pqr: pip install pdb2pqr)")
    # MMseqs2
    if shutil.which("mmseqs"):
        txt = saida_de(["mmseqs", "version"])
        progs["mmseqs"] = txt.splitlines()[0] if txt else "?"
        print(f"  mmseqs         {progs['mmseqs']}  ({shutil.which('mmseqs')})")
    else:
        print("  mmseqs         NÃO ENCONTRADO (necessário na etapa 4b). Instale com:\n"
              "                   conda install -c bioconda mmseqs2    ou    sudo apt install mmseqs2\n"
              "                 (sem ele, o 04b só consegue gravar o FASTA para você rodar em outra máquina)")
    return progs


# --------------------------------------------------------------------------
# 3: scripts
# --------------------------------------------------------------------------
def conferir_scripts():
    aqui = Path(__file__).resolve().parent
    faltam = [s for s in SCRIPTS if not (aqui / s).exists()]
    for s in SCRIPTS:
        print(f"  {'ok     ' if s not in faltam else 'FALTA  '} {s}")
    if faltam:
        print(f"\n  ATENÇÃO: faltam {len(faltam)} scripts na pasta {aqui}. Copie o pacote v7 completo.")
    if aqui != Path.cwd().resolve():
        print(f"\n  Os scripts estão em {aqui}, mas você está rodando de {Path.cwd()}.\n"
              "  Os arquivos de trabalho (pqr/, dipolos.csv, ...) serão criados na pasta ATUAL.")
    return faltam


# --------------------------------------------------------------------------
# 4: .pdb
# --------------------------------------------------------------------------
def examinar_pdb(pasta):
    arquivos = sorted(Path(pasta).glob("*.pdb"))
    problemas = []
    cont = {"vazios": 0, "sem_ATOM": 0, "cadeia_sem_nome": 0, "varios_modelos": 0, "so_HETATM": 0}
    tamanho = 0
    prog = Progresso(len(arquivos), "examinando .pdb", a_cada=max(1, min(1000, len(arquivos) // 10)))
    for arq in arquivos:
        prog.passo()
        tamanho += arq.stat().st_size
        if arq.stat().st_size == 0:
            cont["vazios"] += 1
            problemas.append(f"{arq.name}\tarquivo vazio")
            continue
        n_atom = n_het = n_model = 0
        sem_nome = False
        with open(arq, errors="replace") as f:
            for linha in f:
                if linha.startswith("ATOM"):
                    n_atom += 1
                    if len(linha) > 21 and linha[21] == " ":
                        sem_nome = True
                elif linha.startswith("HETATM"):
                    n_het += 1
                elif linha.startswith("MODEL"):
                    n_model += 1
        if n_atom == 0:
            cont["sem_ATOM"] += 1
            if n_het:
                cont["so_HETATM"] += 1
            problemas.append(f"{arq.name}\tsem linhas ATOM" + (" (só HETATM)" if n_het else ""))
        if sem_nome:
            cont["cadeia_sem_nome"] += 1
            problemas.append(f"{arq.name}\tcadeia sem identificador (tratada nas etapas 3, 4 e 4b)")
        if n_model > 1:
            cont["varios_modelos"] += 1
            problemas.append(f"{arq.name}\t{n_model} modelos (RMN): só o primeiro é usado")
    return arquivos, cont, problemas, tamanho


# --------------------------------------------------------------------------
# Principal
# --------------------------------------------------------------------------
def main(args):
    interativo = modo_interativo()
    print(f"Etapa 1: preparar e conferir o ambiente do pipeline {VERSAO}.")
    anterior = ler_ambiente()
    if anterior:
        print(f"(Já existe ambiente_projeto.json de {anterior.get('definido_em', '?')}: "
              f"pasta dos .pdb = {anterior.get('pasta_pdb')})")
    if interativo:
        args.pasta_pdb = perguntar_pasta("Pasta com os arquivos .pdb (a mesma que será usada em todas as etapas)",
                                         args.pasta_pdb, exigir_pdb=True)
        args.autotestes = perguntar_sim_nao("Rodar no fim os autotestes dos scripts 03, 04 e 06 "
                                            "(conferem as contas; ~1 minuto)?", True)
    pasta_pdb = Path(args.pasta_pdb)
    if not pasta_pdb.is_dir():
        sair(f"A pasta '{pasta_pdb}' não existe. Use --pasta-pdb <pasta com os .pdb>.")
    confirmar({"pasta do projeto (atual)": str(Path.cwd()),
               "pasta dos .pdb": f"{pasta_pdb} ({pasta_pdb.resolve()})",
               "instalar o que faltar": "pergunta" if interativo else ("sim" if args.instalar else "não"),
               "rodar autotestes": "sim" if args.autotestes else "não"})

    with Etapa("1. Python e pacotes", "01"):
        conferir_python()
        versoes, faltam_pac = conferir_pacotes(args.instalar, interativo)
    with Etapa("2. Programas externos", "01"):
        progs = conferir_programas(args.instalar, interativo)
    with Etapa("3. Scripts da versão v7", "01"):
        faltam_scr = conferir_scripts()
    with Etapa(f"4. Arquivos .pdb em {pasta_pdb}", "01"):
        arquivos, cont, problemas, tamanho = examinar_pdb(pasta_pdb)
        print(f"  {len(arquivos)} arquivos .pdb ({tamanho / 1e6:.0f} MB)")
        print(f"  vazios: {cont['vazios']} | sem linhas ATOM: {cont['sem_ATOM']} "
              f"(só HETATM: {cont['so_HETATM']}) | com cadeia sem identificador: {cont['cadeia_sem_nome']} | "
              f"RMN com vários modelos: {cont['varios_modelos']}")
        Path("ambiente_problemas_pdb.txt").write_text(
            "arquivo\tobservação\n" + "\n".join(problemas) + ("\n" if problemas else ""), encoding="utf-8")
        if problemas:
            print("  Detalhes em ambiente_problemas_pdb.txt. Vazios e sem ATOM vão falhar na etapa 2 "
                  "(e aparecem como excluídos na tabela da etapa 3); os outros casos são tratados.")
    with Etapa("5. Pastas de trabalho e espaço em disco", "01"):
        for p in PASTAS:
            existia = Path(p).is_dir()
            Path(p).mkdir(exist_ok=True)
            print(f"  {p + '/':<15} {'já existia' if existia else 'criada'}")
        livre = shutil.disk_usage(Path.cwd()).free
        precisa = 3 * tamanho      # .pqr (com hidrogênios) ocupam ~2-3x o .pdb
        print(f"  Espaço livre: {livre / 1e9:.1f} GB | estimado para os .pqr: ~{precisa / 1e9:.1f} GB "
              f"{'OK' if livre > 1.5 * precisa else '-> POUCO ESPAÇO'}")
        n_cpu = os.cpu_count() or 1
        print(f"  Núcleos de CPU: {n_cpu} (sugestão para o 02: --workers {max(1, min(n_cpu - 1, 8))})")
    with Etapa("6. Resultados de execuções anteriores", "01"):
        achados = [(n, datetime.fromtimestamp(Path(n).stat().st_mtime).strftime("%d/%m/%Y %H:%M"))
                   for n in RESULTADOS_ANTIGOS if Path(n).exists()]
        n_pqr = sum(1 for _ in Path("pqr").glob("*.pqr"))
        if n_pqr:
            print(f"  pqr/ já tem {n_pqr} arquivos .pqr: o 02 vai pulá-los (o comando do PDB2PQR não mudou).")
        for n, d in achados:
            print(f"  {n:<36} de {d}")
        if achados:
            print("  Esses arquivos serão REFEITOS ao rodar as etapas 3 a 6 com os scripts v7. Não apague nada:\n"
                  "  cada etapa sobrescreve o que é dela, e a etapa 5 confere se tudo está atualizado.")
        if Path("resultados/teste_resultados.csv").exists():
            print("  *** ATENÇÃO: o teste JÁ foi usado (existe resultados/teste_resultados.csv). "
                  "Declare no trabalho se algo mudou depois disso. ***")
        if not achados and not n_pqr:
            print("  Nenhum. Projeto novo.")

    amb = {"pasta_pdb": str(pasta_pdb), "pasta_pdb_completa": str(pasta_pdb.resolve()),
           "pasta_projeto": str(Path.cwd()), "n_pdb": len(arquivos),
           "python": platform.python_version(), "pacotes": versoes, "programas": progs}
    gravar_ambiente(amb)
    linhas = [f"Versões do ambiente (pipeline {VERSAO}), {datetime.now().strftime('%d/%m/%Y %H:%M')}",
              f"Sistema: {platform.system()} {platform.release()}",
              f"Python: {platform.python_version()}"]
    linhas += [f"{k}: {v}" for k, v in versoes.items()]
    linhas += [f"{k}: {v}" for k, v in progs.items()]
    Path("versoes_ambiente.txt").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print("\nGravados: ambiente_projeto.json (as etapas 2, 3, 4 e 4b usam esta pasta dos .pdb como "
          "padrão) e versoes_ambiente.txt (cite no texto).")

    falhou_auto = []
    if args.autotestes and not faltam_pac and not faltam_scr:
        with Etapa("7. Autotestes", "01"):
            aqui = Path(__file__).resolve().parent
            for s in AUTOTESTES:
                print(f"\n  {s} --autoteste")
                r = subprocess.run([sys.executable, str(aqui / s), "--autoteste"],
                                   capture_output=True, text=True)
                for l in (r.stdout + r.stderr).splitlines():
                    if l.startswith("[") or "Autoteste" in l or "Error" in l:
                        print(f"    {l}")
                if "Autoteste passou." not in r.stdout:
                    falhou_auto.append(s)

    print("\n" + "=" * 70)
    pend = []
    if faltam_pac:
        pend.append(f"instalar os pacotes: {' '.join(faltam_pac)}")
    if "pdb2pqr" not in progs:
        pend.append("instalar o PDB2PQR (pip install pdb2pqr)")
    if "mmseqs" not in progs:
        pend.append("instalar o MMseqs2 (etapa 4b)")
    if faltam_scr:
        pend.append(f"copiar os scripts que faltam: {', '.join(faltam_scr)}")
    if falhou_auto:
        pend.append(f"autoteste FALHOU em: {', '.join(falhou_auto)} (veja o registro)")
    if pend:
        print("PENDÊNCIAS antes de seguir:")
        for p in pend:
            print(f"  - {p}")
    else:
        print("Ambiente pronto.")
    print("\nSequência (rode na pasta do projeto; sem argumentos, cada script pergunta o que precisa):")
    for c in ["02_preparar_pqr_v7.py", "03_calcular_dipolo_v7.py", "04_features_v7.py", "04b_agrupar_v7.py",
              "05_montar_dataset_v7.py", "06_modelos_v7.py   (CV)", "06b_features_elasticnet_v7.py",
              "06c_dependencia_parcial_v7.py", "06_modelos_v7.py   (final, uma vez)", "07c_graficos_teste_v7.py"]:
        print(f"  python3 {c}")
    print("Cada execução grava logs/registro_<script>_<data_hora>.txt com tudo o que apareceu na tela.")
    if pend:
        from util_execucao_v7 import marcar_saida
        marcar_saida(f"concluído COM PENDÊNCIAS: {'; '.join(pend)}")


if __name__ == "__main__":
    iniciar_registro(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta-pdb", default=ler_ambiente().get("pasta_pdb", "pdb"),
                    help="pasta com os .pdb (padrão: a já gravada, ou pdb)")
    ap.add_argument("--instalar", action="store_true", help="instala com pip o que faltar, sem perguntar")
    ap.add_argument("--autotestes", action="store_true", help="roda os autotestes de 03, 04 e 06")
    main(ap.parse_args())
