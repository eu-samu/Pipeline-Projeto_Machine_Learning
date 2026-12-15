# Predição do momento de dipolo de proteínas a partir da sequência

Pipeline em Python (versão **v7**) que calcula o momento de dipolo elétrico de cadeias de proteína a partir da estrutura tridimensional e treina modelos de aprendizado de máquina para prevê-lo usando **apenas a sequência de aminoácidos**.

Este repositório acompanha o mini-artigo *"Predição do momento de dipolo elétrico de proteínas a partir de propriedades derivadas da sequência por aprendizado de máquina"*, trabalho da disciplina Fundamentos de Aprendizado de Máquina (Programa de Pós-Graduação em Engenharia de Sistemas Biológicos, UFRJ, 2026).

**A ideia central:** o rótulo (o dipolo) é calculado a partir da estrutura 3D; as entradas do modelo vêm só da sequência. Nenhuma coordenada ou carga atômica entra nos descritores — se entrasse, o modelo estaria vendo a resposta.

---

## Conteúdo do repositório

| Arquivo | O que é |
|---|---|
| `01_preparar_ambiente_v7.py` | confere programas, pacotes e os arquivos `.pdb` |
| `02_preparar_pqr_v7.py` | `.pdb` → `.pqr` (cargas AMBER, protonação PROPKA em pH 7) |
| `03_calcular_dipolo_v7.py` | calcula o dipolo (o rótulo) |
| `04_features_v7.py` | calcula os 35 descritores da sequência |
| `04b_agrupar_v7.py` | agrupa proteínas parecidas (MMseqs2) |
| `05_montar_dataset_v7.py` | junta tudo e separa treino e teste |
| `06_modelos_v7.py` | referências e modelos: validação cruzada e teste final |
| `06b_features_elasticnet_v7.py` | descritores mantidos pelo Elastic Net e sua estabilidade |
| `06c_dependencia_parcial_v7.py` | importância por permutação e dependência parcial |
| `07a_analise_erros_v7.py` | onde os modelos erram no teste |
| `07c_graficos_teste_v7.py` | figuras do teste |
| `util_execucao_v7.py`, `util_grupos_v7.py` | auxiliares importados pelos demais scripts |
| `Guia_da_Pipeline.pdf` | **guia completo de uso**: o que cada script faz, o que gera, ordem de execução, problemas comuns |
| `Logs_From_Model.zip` | registros de execução do trabalho (veja *Reprodução*) |
| `requirements.txt` | pacotes Python com as versões usadas |

Os scripts se chamam entre si pelos nomes acima, então **mantenha todos na mesma pasta**.

---

## Como baixar

Na página do repositório, clique no botão verde **Code** e depois em **Download ZIP**; descompacte numa pasta do seu computador. Quem usa Git pode clonar:

```bash
git clone https://github.com//eu-samu/Pipeline_Dipole-Momente_ML.git
```

Os scripts são arquivos de texto (`.py`) e podem ser abertos em qualquer editor. Cada um começa com uma explicação do que faz, do que precisa e do que gera. O **`Guia_da_Pipeline.pdf`** explica tudo em detalhe e é a melhor porta de entrada.

---

## Instalação

```bash
pip install -r requirements.txt
```

ou, sem fixar versões:

```bash
pip install numpy pandas scipy scikit-learn biopython matplotlib pdb2pqr
```

O **MMseqs2** não é um pacote Python e precisa ser instalado à parte:

```bash
conda install -c bioconda mmseqs2     # ou:  sudo apt install mmseqs2
```

Versões usadas no trabalho: Python 3.13.2, numpy 2.4.3, pandas 3.0.3, scipy 1.17.1, scikit-learn 1.9.0, biopython 1.87, matplotlib 3.10.9, PDB2PQR 3.7.1, PROPKA 3.5.1 e MMseqs2 15-6f452. Versões diferentes do PROPKA ou do scikit-learn podem alterar um pouco os números. O script 01 confere e grava as versões instaladas em `versoes_ambiente.txt`.

---

## Uso geral

A pipeline aceita **qualquer pasta com arquivos `.pdb`**, de qualquer banco ou origem. O nome do arquivo, sem a extensão, vira o identificador da entrada em todas as tabelas.

Rode os comandos de dentro da pasta onde estão os scripts e comece sempre pelo 01:

```bash
python3 01_preparar_ambiente_v7.py
```

Cada script funciona de dois jeitos:

- **sem argumentos:** faz todas as perguntas no início, mostra um resumo e pede confirmação;
- **com argumentos:** não pergunta nada, o que permite repetir uma execução exatamente igual.

Toda execução grava `logs/registro_<script>_<data_hora>.txt` com o comando, as perguntas, as respostas e tudo o que apareceu na tela. A ordem completa das etapas está no `Guia_da_Pipeline.pdf`.

---

## Reproduzir os resultados do mini-artigo

### 1. Baixar as estruturas usadas

As estruturas de proteína não cabem neste repositório. O arquivo **`pdbs_para_avaliar.zip`** está disponível em:

**[https://drive.google.com/drive/folders/1fOU0xXB95stL3Md7apZZpqpd46Q-0S9B?usp=sharing]**

Descompacte-o **na mesma pasta dos scripts**, de modo a ficar com uma pasta `pdbs_para_avaliar/` ao lado dos arquivos `.py`.

### 2. Procedência e crédito das estruturas

As estruturas **não são de minha autoria** e são redistribuídas apenas para permitir a reprodução deste trabalho, com os créditos abaixo.

- São as **conformações apo (sem ligante)** do conjunto **APObind**, de Aggarwal, Gupta e Priyakumar (2021). O APObind fornece estruturas apo para as proteínas do banco PDBbind, que reúne valores experimentais de afinidade de ligação para co-cristais proteína–ligante depositados no Protein Data Bank. Os autores montaram o conjunto porque métodos treinados só em conformações holo não têm bom desempenho quando a proteína está na forma nativa não ligada, já que a estrutura local do sítio muda com a ligação.
- As coordenadas originais vêm do **Protein Data Bank (PDB)**, cujos dados são de domínio público.
- Nenhum arquivo foi alterado: são as estruturas como distribuídas pelo APObind, apenas reunidas num `.zip`.

Se você usar essas estruturas, **cite as fontes originais**:

> Aggarwal, R.; Gupta, A.; Priyakumar, U. D. APObind: a dataset of ligand unbound protein conformations for machine learning applications in de novo drug design. *ICML 2021 Workshop on Computational Biology*, 2021. arXiv:2108.09926.
>
> Berman, H. M. et al. The Protein Data Bank. *Nucleic Acids Research*, v. 28, p. 235–242, 2000.

Para obter o conjunto diretamente da fonte, procure o APObind pelo artigo acima. O `.zip` no Drive existe só por conveniência, para que a reprodução não dependa de refazer a seleção.

### 3. Rodar com as mesmas escolhas

A pipeline tem escolhas que mudam o resultado (origem do dipolo, rótulo, faixa de tamanho, número de repetições). Os comandos abaixo fixam todas elas, nos valores usados no trabalho, e não fazem perguntas:

```bash
# Preparação dos dados
python3 01_preparar_ambiente_v7.py --pasta-pdb pdbs_para_avaliar --autotestes
python3 02_preparar_pqr_v7.py --pasta-pdb pdbs_para_avaliar --workers 12   # ajuste ao seu computador
python3 03_calcular_dipolo_v7.py --origem geometrico --rotulo cadeia --corte-min 50 --corte-max 1000
python3 04_features_v7.py --pasta-pdb pdbs_para_avaliar
python3 04b_agrupar_v7.py --mmseqs
python3 05_montar_dataset_v7.py --pasta .

# Modelagem (só o conjunto de treino)
python3 06_modelos_v7.py --repeticoes 5                 # validação cruzada principal (alvo em debye)
python3 06_modelos_v7.py --repeticoes 5 --alvo log      # sensibilidade: alvo em logaritmo
python3 06b_features_elasticnet_v7.py --pasta .
python3 06c_dependencia_parcial_v7.py --top 6 --pasta .

# Teste (uma única vez, depois de todas as escolhas)
python3 06_modelos_v7.py --final                        # pede para digitar SIM
python3 07c_graficos_teste_v7.py
python3 07a_analise_erros_v7.py --autoteste
python3 07a_analise_erros_v7.py --pasta .
```

O `--workers 12` só muda a velocidade do passo 02, não o resultado. A etapa 02 é a mais demorada (cerca de 1 h 39 min com 12 processos em paralelo).

### 4. Escolhas fixas do trabalho

| Etapa | Escolha |
|---|---|
| 02 | campo de força AMBER, protonação pelo PROPKA em pH 7, sem águas, mantendo o nome das cadeias |
| 03 | origem no centro geométrico dos átomos pesados; rótulo = primeira cadeia do `.pdb` com 50 a 1000 resíduos |
| 04b | MMseqs2 com identidade mínima de 30%, cobertura mínima de 80% (`--cov-mode 0`), sensibilidade 7,5 |
| 05 | divisão 80/20 por grupo, estratificada pelos quartis do dipolo, semente 42 |
| 06 | validação cruzada aninhada por grupo: 5 partições externas × 5 repetições, 3 partições internas; ajuste final com 5 partições |
| 06 | "dipolo elevado" = 3º quartil do dipolo no treino; bootstrap com 1000 reamostragens (métricas) e 5000 (diferenças pareadas) |
| todas | semente aleatória 42 |

### 5. Conferir os resultados

| Etapa | Valor esperado |
|---|---|
| 03 | 12.874 rótulos calculados (181 falhas no PDB2PQR; 84 fora da faixa de tamanho) |
| 04b | 1.375 grupos de sequência |
| 05 | 12.781 proteínas: treino com 10.225 (1.099 grupos) e teste com 2.556 (276 grupos) |
| 06 final | Elastic Net: RMSE de 304,8 D; B1 (tamanho): 313,8 D; diferença de −9,1 D (IC 95%: −13,6 a −4,4); R² de 0,386 |

### 6. Registros da execução original

O arquivo **`Logs_From_Model.zip`** traz os registros de todas as execuções feitas para o mini-artigo. Neles aparecem o comando usado, cada pergunta e a resposta digitada, as versões dos programas, o progresso e os avisos. Use-os para conferir exatamente quais escolhas foram feitas em cada etapa, inclusive nas execuções de sensibilidade.

---

## Licença e uso

O **código** deste repositório pode ser usado e adaptado livremente, com citação da fonte. As **estruturas de proteína** distribuídas pelo Drive pertencem às fontes citadas na seção *Procedência e crédito*; cite-as ao usá-las.

### Como citar este trabalho

> Silva, S. *Predição do momento de dipolo elétrico de proteínas a partir de propriedades derivadas da sequência por aprendizado de máquina.* Mini-artigo, disciplina Fundamentos de Aprendizado de Máquina, Programa de Pós-Graduação em Engenharia de Sistemas Biológicos, UFRJ, 2026.

### Ferramentas de terceiros usadas

PDB2PQR (Jurrus et al., 2018), PROPKA (Olsson et al., 2011), MMseqs2 (Steinegger & Söding, 2017), Biopython (Cock et al., 2009), scikit-learn (Pedregosa et al., 2011), NumPy, pandas, SciPy e Matplotlib. O código foi desenvolvido com apoio do assistente de inteligência artificial Claude (Anthropic), conforme declarado no mini-artigo.
