"""
Utilitário (v7): registro da sessão, tempo, progresso, perguntas e configuração do projeto.

Usado por todos os scripts numerados. Não faz nenhum cálculo científico; só ajuda a
acompanhar a execução, a registrar tudo e a manter as escolhas iguais em todas as etapas.

  iniciar_registro   grava em logs/registro_<script>_<data_hora>.txt TUDO o que aparece na tela,
                     do início ao fim do script, com data e hora em cada linha: perguntas,
                     respostas digitadas, progresso, avisos, erros e a saída de programas
                     externos (MMseqs2). No fim, grava a duração e como o script terminou.
  Progresso          mostra "k/total | decorrido | faltam ~X | término ~HH:MM"
                     (estimativa = tempo médio por item até agora x itens restantes)
  Etapa              cronometra um bloco e grava o tempo em logs/tempos_execucao.csv
  rodar_com_relogio  roda um programa externo, mostra (e registra) a saída dele e avisa
                     periodicamente que ele continua rodando
  perguntar_*        menus interativos (Enter = resposta padrão)
  ler_config / gravar_config   config_projeto.json: origem do dipolo, rótulo e corte (etapa 3)
  ler_ambiente / pasta_pdb_padrao   ambiente_projeto.json: pasta dos .pdb etc. (etapa 1)

Regra de interatividade (vale para todos os scripts):
  - rodou SEM argumentos, num terminal  -> o script pergunta tudo NO INÍCIO e pede confirmação;
  - rodou COM qualquer argumento, ou fora de um terminal (nohup, servidor) -> não pergunta nada:
    usa os argumentos e, no que faltar, ambiente_projeto.json, config_projeto.json ou o padrão.
  Assim dá para escolher com calma na primeira vez e repetir exatamente igual depois.
"""
import atexit
import csv
import json
import os
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

VERSAO = "v7"
ARQ_CONFIG = "config_projeto.json"
ARQ_AMBIENTE = "ambiente_projeto.json"


# --------------------------------------------------------------------------
# Registro da sessão (tudo o que aparece na tela vai também para um .txt)
# --------------------------------------------------------------------------
def _agora():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class _Espelho:
    """Substitui sys.stdout/sys.stderr: escreve na tela normalmente e, no arquivo de registro,
    cada linha com a data e a hora em que apareceu."""

    def __init__(self, original, registro, marca=""):
        self.original, self.registro, self.marca = original, registro, marca
        self.inicio_de_linha = True

    def write(self, texto):
        self.original.write(texto)
        self.registro.gravar(texto, self)
        return len(texto)

    def flush(self):
        self.original.flush()
        self.registro.flush()

    def isatty(self):
        return self.original.isatty()

    def fileno(self):
        return self.original.fileno()

    @property
    def encoding(self):
        return getattr(self.original, "encoding", "utf-8")

    def __getattr__(self, nome):
        return getattr(self.original, nome)


class _Registro:
    def __init__(self, caminho):
        self.caminho = caminho
        self.arq = open(caminho, "w", encoding="utf-8", buffering=1)
        self.trava = threading.Lock()

    def gravar(self, texto, espelho):
        with self.trava:
            partes = texto.split("\n")
            for i, parte in enumerate(partes):
                fim_de_linha = i < len(partes) - 1
                if espelho.inicio_de_linha and (parte or fim_de_linha):
                    self.arq.write(f"[{_agora()}]{espelho.marca} ")
                    espelho.inicio_de_linha = False
                self.arq.write(parte)
                if fim_de_linha:
                    self.arq.write("\n")
                    espelho.inicio_de_linha = True

    def completar_linha(self, espelho, texto):
        """Termina, só no registro, a linha da pergunta com a resposta digitada."""
        with self.trava:
            if espelho.inicio_de_linha:
                self.arq.write(f"[{_agora()}] ")
            self.arq.write(texto + "\n")
            espelho.inicio_de_linha = True

    def anotar(self, texto):
        """Linha só no registro (não aparece na tela)."""
        with self.trava:
            self.arq.write(f"[{_agora()}] {texto}\n")

    def flush(self):
        try:
            self.arq.flush()
        except ValueError:
            pass


_REGISTRO = None
_ESTADO = {"t0": None, "status": "concluído normalmente", "script": ""}


def iniciar_registro(nome_script, pasta="."):
    """Chame no começo do script (dentro de if __name__ == "__main__").
    Cria logs/registro_<script>_<AAAAMMDD_HHMMSS>.txt e espelha nele a tela inteira."""
    global _REGISTRO
    if _REGISTRO is not None:
        return _REGISTRO.caminho
    pasta_logs = Path(pasta) / "logs"
    pasta_logs.mkdir(parents=True, exist_ok=True)
    base = Path(nome_script).stem
    carimbo = datetime.now().strftime("%Y%m%d_%H%M%S")
    caminho = pasta_logs / f"registro_{base}_{carimbo}.txt"
    n = 2
    while caminho.exists():                      # duas execuções no mesmo segundo
        caminho = pasta_logs / f"registro_{base}_{carimbo}_{n}.txt"
        n += 1
    _REGISTRO = _Registro(caminho)
    _ESTADO.update(t0=time.time(), script=base)
    cab = [
        "=" * 78,
        f"REGISTRO DE EXECUÇÃO  |  {base}  |  pipeline {VERSAO}",
        f"Início:          {_agora()}",
        f"Comando:         {' '.join([Path(sys.executable).name] + sys.argv)}",
        f"Pasta de trabalho: {Path.cwd()}",
        f"Python:          {platform.python_version()}  |  sistema: {platform.system()} {platform.release()}",
        f"Usuário/máquina: {os.environ.get('USER') or os.environ.get('USERNAME') or '?'} @ {platform.node()}",
        f"Modo:            {'interativo (perguntas no terminal)' if modo_interativo() else 'sem perguntas (argumentos)'}",
        "=" * 78,
    ]
    for l in cab:
        _REGISTRO.anotar(l)
    sys.stdout = _Espelho(sys.__stdout__, _REGISTRO)
    sys.stderr = _Espelho(sys.__stderr__, _REGISTRO, marca=" [ERRO/AVISO]")

    gancho_original = sys.excepthook

    def gancho(tipo, valor, tb):
        if issubclass(tipo, KeyboardInterrupt):
            _ESTADO["status"] = "INTERROMPIDO pelo usuário (Ctrl+C)"
        else:
            _ESTADO["status"] = f"TERMINOU COM ERRO: {tipo.__name__}: {valor}"
        gancho_original(tipo, valor, tb)

    sys.excepthook = gancho
    atexit.register(_encerrar_registro)
    print(f"(Registro desta execução: {caminho})")
    return caminho


def marcar_saida(status):
    """Usado quando o script termina de propósito antes do fim (cancelado, erro tratado)."""
    _ESTADO["status"] = status


def _encerrar_registro():
    global _REGISTRO
    if _REGISTRO is None:
        return
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    dur = time.time() - (_ESTADO["t0"] or time.time())
    _REGISTRO.anotar("=" * 78)
    _REGISTRO.anotar(f"Fim:      {_agora()}  |  duração total: {fmt_tempo(dur)}")
    _REGISTRO.anotar(f"Situação: {_ESTADO['status']}")
    _REGISTRO.anotar("=" * 78)
    sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    _REGISTRO.arq.close()
    _REGISTRO = None


def sair(mensagem, status=None):
    """SystemExit com a situação gravada no registro (cancelamento ou erro tratado)."""
    marcar_saida(status or f"PAROU: {mensagem}")
    raise SystemExit(mensagem)


# --------------------------------------------------------------------------
# Tempo
# --------------------------------------------------------------------------
def fmt_tempo(seg):
    """Segundos -> texto curto: '42 s', '3 min 05 s', '2 h 07 min'."""
    seg = max(0.0, float(seg))
    if seg < 60:
        return f"{seg:.0f} s"
    if seg < 3600:
        m, s = divmod(int(round(seg)), 60)
        return f"{m} min {s:02d} s"
    h, resto = divmod(int(round(seg)), 3600)
    return f"{h} h {resto // 60:02d} min"


def hora_prevista(seg_a_partir_de_agora):
    t = datetime.now() + timedelta(seconds=seg_a_partir_de_agora)
    hoje = datetime.now().date()
    return t.strftime("%H:%M") if t.date() == hoje else t.strftime("%d/%m %H:%M")


class Progresso:
    """Contador com estimativa de tempo restante.

    A estimativa é a média do tempo por item até agora multiplicada pelos itens que faltam.
    Ela melhora com o tempo; nos primeiros itens é grosseira (e o texto avisa).
    Imprime a cada `a_cada` itens ou a cada `intervalo` segundos, o que vier primeiro.
    """

    def __init__(self, total, rotulo="", a_cada=None, intervalo=20.0):
        self.total, self.rotulo = int(total), rotulo
        self.a_cada = a_cada or max(1, self.total // 20)
        self.intervalo = intervalo
        self.k = 0
        self.t0 = self.ultimo = time.time()

    def linha(self, extra=""):
        dec = time.time() - self.t0
        pct = 100 * self.k / self.total if self.total else 100
        txt = f"  [{self.rotulo}] {self.k}/{self.total} ({pct:.0f}%) | decorrido {fmt_tempo(dec)}"
        if 0 < self.k < self.total:
            falta = dec / self.k * (self.total - self.k)
            aviso = " (estimativa inicial)" if self.k < max(3, self.total // 50) else ""
            txt += f" | faltam ~{fmt_tempo(falta)} | término ~{hora_prevista(falta)}{aviso}"
        return txt + (f" | {extra}" if extra else "")

    def passo(self, n=1, extra="", forcar=False):
        self.k += n
        agora = time.time()
        if (forcar or self.k == self.total or self.k % self.a_cada == 0
                or agora - self.ultimo >= self.intervalo):
            print(self.linha(extra), flush=True)
            self.ultimo = agora

    def decorrido(self):
        return time.time() - self.t0


class Etapa:
    """with Etapa("Lendo arquivos", "03"): ...   -> imprime início/fim e grava o tempo."""

    def __init__(self, nome, script="", pasta="."):
        self.nome, self.script, self.pasta = nome, script, Path(pasta)

    def __enter__(self):
        self.t0 = time.time()
        print(f"\n-> {self.nome} (início {datetime.now().strftime('%H:%M:%S')})", flush=True)
        return self

    def __exit__(self, tipo, valor, tb):
        dt = time.time() - self.t0
        estado = "concluída" if tipo is None else "INTERROMPIDA"
        print(f"   {self.nome}: {estado} em {fmt_tempo(dt)}", flush=True)
        registrar_tempo(self.script, self.nome, dt, estado, self.pasta)
        return False


def registrar_tempo(script, etapa, segundos, estado="concluída", pasta="."):
    """Acrescenta uma linha em logs/tempos_execucao.csv (útil para relatar o custo de cada etapa)."""
    try:
        arq = Path(pasta) / "logs" / "tempos_execucao.csv"
        arq.parent.mkdir(parents=True, exist_ok=True)
        novo = not arq.exists()
        with open(arq, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if novo:
                w.writerow(["data_hora", "script", "etapa", "segundos", "estado"])
            w.writerow([_agora(), script, etapa, f"{segundos:.1f}", estado])
    except OSError:
        pass  # registrar tempo nunca pode derrubar a análise


def rodar_com_relogio(cmd, rotulo, intervalo=30):
    """Roda um programa externo. A saída dele aparece na tela E vai para o registro;
    a cada `intervalo` s sem novidade, avisa que ele continua rodando."""
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace", bufsize=1)
    ultimo = [t0]

    def ler():
        for linha in proc.stdout:
            print(f"  [{rotulo}] {linha.rstrip()}", flush=True)
            ultimo[0] = time.time()

    leitor = threading.Thread(target=ler, daemon=True)
    leitor.start()
    while proc.poll() is None:
        time.sleep(1)
        if time.time() - ultimo[0] >= intervalo:
            print(f"  [{rotulo}] ainda rodando... {fmt_tempo(time.time() - t0)}", flush=True)
            ultimo[0] = time.time()
    leitor.join(timeout=5)
    print(f"  [{rotulo}] terminou em {fmt_tempo(time.time() - t0)}", flush=True)
    if proc.returncode != 0:
        sair(f"{rotulo} falhou (código {proc.returncode}).")


# --------------------------------------------------------------------------
# Perguntas (cada resposta digitada também vai para o registro)
# --------------------------------------------------------------------------
def modo_interativo():
    """True quando o script foi chamado sem argumentos, num terminal."""
    return len(sys.argv) == 1 and sys.__stdin__ is not None and sys.__stdin__.isatty()


def ler_resposta(prompt):
    """Mostra a pergunta, lê a resposta e grava os dois no registro."""
    sys.stdout.write(prompt)
    sys.stdout.flush()
    linha = sys.stdin.readline()
    if linha == "":                      # fim da entrada (Ctrl+D): resposta vazia
        sys.stdout.write("\n")
        r = ""
    else:
        r = linha.rstrip("\n").strip()
    if _REGISTRO is not None and isinstance(sys.stdout, _Espelho):
        _REGISTRO.completar_linha(sys.stdout, f"{r}    <- digitado" if r else "(Enter: padrão)")
    return r


def perguntar_opcao(pergunta, opcoes, padrao):
    """opcoes: lista de (valor, descrição). Enter escolhe o padrão."""
    print(f"\n{pergunta}")
    valores = [v for v, _ in opcoes]
    for i, (v, desc) in enumerate(opcoes, 1):
        marca = "  <- padrão" if v == padrao else ""
        print(f"  {i}) {desc}{marca}")
    while True:
        r = ler_resposta(f"Escolha [1-{len(opcoes)}, Enter = {valores.index(padrao) + 1}]: ")
        if r == "":
            escolha = padrao
        elif r.isdigit() and 1 <= int(r) <= len(opcoes):
            escolha = valores[int(r) - 1]
        else:
            print("  Resposta inválida.")
            continue
        print(f"  -> escolhido: {dict(opcoes)[escolha]}")
        return escolha


def perguntar_numero(pergunta, padrao, tipo=int, minimo=None, maximo=None):
    while True:
        r = ler_resposta(f"\n{pergunta} [Enter = {padrao}]: ")
        if r == "":
            print(f"  -> {padrao}")
            return padrao
        try:
            v = tipo(r.replace(",", "."))
        except ValueError:
            print("  Digite um número.")
            continue
        if (minimo is not None and v < minimo) or (maximo is not None and v > maximo):
            print(f"  Fora do intervalo permitido ({minimo} a {maximo}).")
            continue
        print(f"  -> {v}")
        return v


def perguntar_texto(pergunta, padrao):
    r = ler_resposta(f"\n{pergunta} [Enter = {padrao}]: ")
    v = r or padrao
    print(f"  -> {v}")
    return v


def perguntar_pasta(pergunta, padrao, exigir_pdb=False, criar=False):
    """Pergunta uma pasta e confere se ela existe (e, se pedido, se tem .pdb)."""
    while True:
        v = Path(perguntar_texto(pergunta, padrao)).expanduser()
        if not v.is_dir():
            if criar:
                v.mkdir(parents=True, exist_ok=True)
                print(f"  (pasta criada: {v.resolve()})")
                return str(v)
            print(f"  A pasta '{v}' não existe (caminho completo: {v.resolve()}). Tente de novo.")
            continue
        if exigir_pdb:
            n = sum(1 for _ in v.glob("*.pdb"))
            if n == 0:
                print(f"  A pasta '{v}' não tem nenhum arquivo .pdb. Tente de novo.")
                continue
            print(f"  ({n} arquivos .pdb encontrados)")
        return str(v)


def perguntar_sim_nao(pergunta, padrao=True):
    op = "S/n" if padrao else "s/N"
    r = ler_resposta(f"\n{pergunta} [{op}]: ").lower()
    v = padrao if r == "" else r in ("s", "sim", "y", "yes")
    print(f"  -> {'sim' if v else 'não'}")
    return v


def confirmar(resumo, titulo="Configuração desta execução"):
    """Mostra as escolhas e pergunta se continua (só no modo interativo).
    O resumo sempre aparece na tela e, portanto, no registro."""
    print(f"\n{titulo}:")
    largura = max(len(k) for k in resumo)
    for k, v in resumo.items():
        print(f"  {k:<{largura}}  {v}")
    if modo_interativo() and not perguntar_sim_nao("Continuar?", True):
        sair("Cancelado pelo usuário. Nada foi alterado.", "CANCELADO pelo usuário na confirmação")


# --------------------------------------------------------------------------
# Configuração do projeto (escolhas que precisam ser iguais em todas as etapas)
# --------------------------------------------------------------------------
def ler_config(pasta="."):
    arq = Path(pasta) / ARQ_CONFIG
    if not arq.exists():
        return {}
    return json.loads(arq.read_text(encoding="utf-8"))


def gravar_config(cfg, pasta="."):
    cfg = dict(cfg)
    cfg["definido_em"] = _agora()
    cfg["versao_pipeline"] = VERSAO
    (Path(pasta) / ARQ_CONFIG).write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")


def exigir_config(pasta="."):
    cfg = ler_config(pasta)
    if not cfg:
        sair(f"{ARQ_CONFIG} não encontrado. Rode antes a etapa 3 (03_calcular_dipolo_v7.py).")
    return cfg


def exigir_arquivos(pasta, nomes, de_onde):
    """Para com mensagem clara se algum arquivo de entrada não existe."""
    faltam = [n for n in nomes if not (Path(pasta) / n).exists()]
    if faltam:
        sair(f"Faltam em '{Path(pasta).resolve()}': {', '.join(faltam)}. {de_onde}")


def ler_ambiente(pasta="."):
    """ambiente_projeto.json, gravado pelo 01_preparar_ambiente_v7.py (ou {} se não existir)."""
    arq = Path(pasta) / ARQ_AMBIENTE
    if not arq.exists():
        return {}
    try:
        return json.loads(arq.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def gravar_ambiente(dados, pasta="."):
    d = dict(dados)
    d["definido_em"] = _agora()
    d["versao_pipeline"] = VERSAO
    (Path(pasta) / ARQ_AMBIENTE).write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n",
                                            encoding="utf-8")


def pasta_pdb_padrao():
    """Pasta dos .pdb definida no 01 (ambiente_projeto.json); se não houver, 'pdb'."""
    return ler_ambiente().get("pasta_pdb", "pdb")
