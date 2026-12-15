"""
Etapa 2: converter cada .pdb em .pqr com o PDB2PQR (cargas atômicas + pH 7).

O que é um .pqr?  É um .pdb em que cada átomo ganhou:
  - hidrogênios que faltavam (o raio-X quase nunca os enxerga);
  - uma CARGA PARCIAL (campo de força AMBER);
  - um raio.
Essas cargas e as coordenadas são o que usamos, na etapa 3, para calcular o dipolo.

Escolhas de padronização (precisam ser as MESMAS para todas as proteínas; ver LEIA-ME.md):
  --ff=AMBER                        campo de força que define as cargas
  --titration-state-method=propka   PROPKA estima o estado de protonação de cada resíduo
  --with-ph=7.0                     ...em pH 7
  --drop-water                      remove moléculas de água
  --keep-chain                      mantém o identificador da cadeia (a etapa 3 precisa dele)
O PDB2PQR roda sobre a ENTRADA INTEIRA: a protonação de cada cadeia é estimada no ambiente
do complexo (resíduos da interface podem mudar de pKa). Na etapa 3 o dipolo de cada cadeia
é calculado só com os átomos dela.

Como usar:
  python3 02_preparar_pqr_v7.py                     # pergunta as opções e mostra o progresso
  python3 02_preparar_pqr_v7.py --pasta-pdb pdbs_para_avaliar   # sem perguntas
  python3 02_preparar_pqr_v7.py --workers 4         # 4 proteínas ao mesmo tempo
  python3 02_preparar_pqr_v7.py --teste 5           # só as 5 primeiras (para testar)

O que aparece na tela: quantos .pqr já existiam (são pulados), o andamento com tempo
decorrido, tempo restante estimado e horário previsto de término, e cada falha com o motivo.

Registro: cada execução grava logs/registro_<script>_<data_hora>.txt com tudo o que apareceu
na tela (perguntas, respostas, progresso, avisos e erros), com data e hora em cada linha.
"""
import argparse
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from util_execucao_v7 import (Etapa, Progresso, confirmar, exigir_arquivos, exigir_config, fmt_tempo,
                              gravar_config, hora_prevista, iniciar_registro, ler_config,
                              ler_resposta, modo_interativo, pasta_pdb_padrao, perguntar_numero,
                              perguntar_opcao, perguntar_pasta, perguntar_sim_nao, perguntar_texto,
                              rodar_com_relogio, sair)

PASTA_PQR = Path("pqr").resolve()
PASTA_LOGS = Path("logs_pdb2pqr").resolve()
TEMPO_MAX = 300  # segundos por proteína; passou disso, conta como falha


def processar(pdb):
    """Roda o PDB2PQR em uma proteína. Devolve (id, ok, mensagem, segundos)."""
    import time
    t0 = time.time()
    pid = pdb.stem
    saida = PASTA_PQR / f"{pid}.pqr"

    cmd = ["pdb2pqr", "--ff=AMBER",
           "--titration-state-method=propka", "--with-ph=7.0",
           "--drop-water", "--keep-chain",
           str(pdb), str(saida)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=TEMPO_MAX)
    except subprocess.TimeoutExpired:
        saida.unlink(missing_ok=True)
        (PASTA_PQR / f"{pid}.log").unlink(missing_ok=True)
        return pid, False, f"timeout (> {TEMPO_MAX} s)", time.time() - t0

    # O PDB2PQR escreve um arquivo <id>.log ao lado do .pqr. O motivo de uma
    # falha fica nele (linhas CRITICAL/ERROR). Lemos o motivo e movemos o log
    # para logs_pdb2pqr/, para a pasta pqr/ ficar só com .pqr.
    log = PASTA_PQR / f"{pid}.log"
    motivo_log = ""
    if log.exists():
        erros = [l for l in log.read_text(errors="replace").splitlines()
                 if "CRITICAL" in l or " ERROR" in l]
        if erros:
            motivo_log = re.sub(r"^.*?(CRITICAL|ERROR):\S+:\d+:\S+:", "", erros[0]).strip()[:160]
        log.replace(PASTA_LOGS / f"{pid}.log")
    (PASTA_LOGS / f"{pid}.stderr.txt").write_text(r.stderr)

    n_atomos = 0
    if saida.exists():
        n_atomos = sum(1 for l in saida.open() if l.startswith("ATOM"))

    if r.returncode != 0 or n_atomos == 0:
        saida.unlink(missing_ok=True)  # nunca deixar PQR vazio/incompleto
        linhas = [l for l in r.stderr.strip().splitlines() if l.strip()]
        motivo = motivo_log or (linhas[-1][:150] if linhas else f"código de saída {r.returncode}")
        return pid, False, motivo, time.time() - t0
    return pid, True, f"{n_atomos} átomos", time.time() - t0


def main(pasta_pdb, workers, teste):
    pasta_pdb = Path(pasta_pdb).resolve()
    if not pasta_pdb.is_dir():
        sair(f"Pasta {pasta_pdb} não encontrada.")
    PASTA_PQR.mkdir(exist_ok=True)
    PASTA_LOGS.mkdir(exist_ok=True)

    arquivos = sorted(pasta_pdb.glob("*.pdb"))
    if teste:
        arquivos = arquivos[:teste]
    prontos = [a for a in arquivos
               if (PASTA_PQR / f"{a.stem}.pqr").exists() and (PASTA_PQR / f"{a.stem}.pqr").stat().st_size > 0]
    ja_feitos = set(prontos)
    pendentes = [a for a in arquivos if a not in ja_feitos]

    confirmar({"pasta de entrada": str(pasta_pdb),
               "arquivos .pdb": len(arquivos),
               "já convertidos (serão pulados)": len(prontos),
               "a converter agora": len(pendentes),
               "proteínas em paralelo": workers,
               "tempo máximo por proteína": fmt_tempo(TEMPO_MAX)})

    falhas = []
    with Etapa(f"PDB2PQR em {len(pendentes)} proteínas", "02"):
        if not pendentes:
            print("  Nada a fazer: todos os .pqr já existem.")
        prog = Progresso(len(pendentes), "PDB2PQR", a_cada=max(1, min(50, len(pendentes) // 20)))
        tempos = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futuros = [ex.submit(processar, a) for a in pendentes]
            for fut in as_completed(futuros):
                pid, ok, msg, seg = fut.result()
                tempos.append(seg)
                if not ok:
                    falhas.append(f"{pid}\t{msg}")
                    print(f"  FALHOU {pid}: {msg}", flush=True)
                prog.passo(extra=f"ok {prog.k + 1 - len(falhas)} | falhas {len(falhas)}")
        if tempos:
            print(f"  Tempo por proteína: mediana {fmt_tempo(sorted(tempos)[len(tempos) // 2])}, "
                  f"máximo {fmt_tempo(max(tempos))}")

    Path("falhas_pqr.txt").write_text("\n".join(falhas) + ("\n" if falhas else ""))
    n_ok = len(prontos) + len(pendentes) - len(falhas)
    print(f"\nConcluído: {n_ok} PQR disponíveis ({len(prontos)} já existiam), "
          f"{len(falhas)} falhas (ver falhas_pqr.txt)")
    print("Próximo passo: python3 03_calcular_dipolo_v7.py")


if __name__ == "__main__":
    iniciar_registro(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2,
                    help="quantas proteínas processar ao mesmo tempo")
    ap.add_argument("--pasta-pdb", default=pasta_pdb_padrao(),
                    help="pasta com os .pdb de entrada (padrão: a definida no 01, ou pdb)")
    ap.add_argument("--teste", type=int, default=0,
                    help="processar só as N primeiras (0 = todas)")
    args = ap.parse_args()
    if modo_interativo():
        print("Etapa 2: gerar os .pqr (cargas AMBER, protonação PROPKA em pH 7).")
        args.pasta_pdb = perguntar_pasta("Pasta com os .pdb", args.pasta_pdb, exigir_pdb=True)
        n_cpu = os.cpu_count() or 2
        args.workers = perguntar_numero(f"Quantas proteínas ao mesmo tempo? (este computador tem "
                                        f"{n_cpu} núcleos)", max(1, min(n_cpu - 1, 4)), int, 1, n_cpu)
        args.teste = perguntar_numero("Processar só as N primeiras, para testar? (0 = todas)", 0, int, 0)
    main(args.pasta_pdb, args.workers, args.teste)
