# LEIA-ME — escolhas metodológicas da pipeline (v7)

Este arquivo reúne as **justificativas** das escolhas feitas na pipeline. É para onde apontam os comentários dos scripts `02_preparar_pqr_v7.py` ("escolhas de padronização") e `03_calcular_dipolo_v7.py` ("o que vira o rótulo").

**Onde encontrar cada coisa:**

| Você quer saber | Veja |
|---|---|
| como instalar, rodar e o que cada script gera | **`Guia_da_Pipeline.pdf`** |
| como baixar o repositório e reproduzir o trabalho | **`README.md`** |
| **por que** cada escolha metodológica foi feita | este arquivo |

---

## 1. A ideia em uma frase

O **rótulo** (o dipolo "verdadeiro") é calculado a partir da **estrutura 3D**, com as cargas atômicas. Os **descritores** (entradas do modelo) são calculados **apenas da sequência**. A pergunta do projeto é quanto do dipolo a sequência consegue prever, e onde ela falha.

```
01 ─> confere o ambiente e a pasta dos .pdb
.pdb ──02──> .pqr ──03──> dipolos.csv (RÓTULO)
  │                          │
  ├──04──> features.csv ─────┤
  └──04b─> grupos.csv ───────┤
                             ▼
                    05 ──> dataset.csv (treino 80% / teste 20%, por grupo)
                             │
                    06 ──> validação cruzada no treino ──> 06 --final (teste, uma vez)
                    06b, 06c ─> interpretação dos modelos
                    07a, 07c ─> análise de erros e figuras
```

---

## 2. Preparação molecular (etapa 02)

Todas as estruturas passam pelo **mesmo** procedimento, para que os rótulos sejam comparáveis entre proteínas.

| Escolha | Justificativa |
|---|---|
| **PDB2PQR** (Dolinsky et al., 2004; Jurrus et al., 2018) | Ferramenta padrão e automatizada para acrescentar hidrogênios, reconstruir átomos pesados faltantes e atribuir cargas e raios. O procedimento é idêntico para todas as proteínas. |
| **Campo de força AMBER** (Cornell et al., 1995) | Conjunto de cargas parciais amplamente usado em dinâmica molecular de proteínas, coerente com a motivação do projeto. Cada resíduo tem carga inteira, então a carga líquida de uma cadeia correta também é inteira — isso serve de controle de qualidade. |
| **PROPKA em pH 7** (Olsson et al., 2011) | O dipolo depende muito do estado de protonação dos resíduos ionizáveis. O PROPKA estima o pKa de cada resíduo **no seu ambiente estrutural**, em vez de usar valores tabelados de resíduo isolado. pH 7 é a condição fisiológica de referência. |
| **Protonação estimada com a entrada inteira** | Resíduos na interface entre cadeias podem ter o pKa deslocado pelo parceiro. Estimar a protonação no complexo reflete o ambiente real da cadeia. O dipolo de cada cadeia é calculado depois, só com os átomos dela. |
| **Remover águas; usar só linhas `ATOM`** | Águas cristalográficas, ligantes e íons (`HETATM`) não fazem parte da cadeia polipeptídica e não estão na sequência. Incluí-los mudaria o dipolo com informação que os descritores não podem ter. Consequência: resíduos modificados registrados como `HETATM` (por exemplo, selenometionina) ficam fora **tanto do dipolo quanto da sequência**, de forma consistente. |
| **Tempo máximo de 300 s por proteína** | Evita que uma estrutura problemática trave o lote. Ela é registrada como falha, com o motivo, e aparece como excluída. |

---

## 3. Fórmula e unidade (etapa 03)

$$\vec\mu = \sum_i q_i\,(\vec r_i - \vec r_0), \qquad |\vec\mu|\,[\mathrm{D}] = |\vec\mu|\,[e\cdot\text{Å}] \times 4{,}803$$

- **1 e·Å = 4,803 D**, o mesmo fator usado por Felder et al. (2007).
- **Controle de qualidade:** a carga líquida de cada cadeia deve ser (quase) inteira. Valores não inteiros indicam um `.pqr` problemático e são contados no `resumo_selecao.txt`.
- **Autoteste** (`03 --autoteste`), com casos de resposta conhecida: par +1/−1 a 1 Å = 4,803 D; translação não muda o dipolo de um sistema neutro; distribuição simétrica dá zero; num sistema carregado, as duas origens diferem exatamente de Q·Δr; leitura de coordenadas "grudadas" no `.pqr`; ordem das cadeias; escolha da cadeia do rótulo.

---

## 4. Origem do dipolo: centro geométrico

**O fato físico:** se a origem passa de r₀ para r₀′, o dipolo muda em Q·(r₀ − r₀′), onde Q é a carga líquida. Num sistema neutro, a origem não importa. Uma cadeia isolada quase sempre tem Q ≠ 0, então **a origem precisa ser fixada e declarada**.

| Origem | Definição | Papel |
|---|---|---|
| **geometrico** (padrão) | média das posições dos átomos **pesados** (C, N, O, S) da cadeia | **Rótulo.** É a convenção de Felder et al. (2007), o que permite comparar a ordem de grandeza com a literatura. Também não depende dos hidrogênios, que são *modelados* pelo PDB2PQR e não observados. |
| **massa** | centro de massa de todos os átomos | **Análise de sensibilidade.** Sempre calculada (coluna `dipolo_cm`). |

As duas são **sempre calculadas**; a pergunta do script define apenas qual vira o rótulo (`dipolo_D`). O `resumo_selecao.txt` informa a diferença relativa entre elas (mediana e percentil 95); se for pequena, a conclusão não depende da escolha. Trocar a origem depois exige refazer as etapas 03, 04, 04b, 05 e seguintes, e a etapa 05 bloqueia a mistura.

---

## 5. O rótulo é o dipolo de UMA cadeia

**a) A entrada do PDB não é a molécula biológica.** O arquivo traz a *unidade assimétrica* do cristal, que pode conter um monômero de um dímero biológico, vários dímeros ou cópias empacotadas sem significado biológico (Krissinel & Henrick, 2007). O dipolo da entrada inteira mudaria com a forma de cristalização, e não com a proteína — ruído que nenhum descritor de sequência explica.

**b) Descritor e rótulo descrevem o mesmo objeto.** Os descritores vêm da sequência de uma cadeia. O dipolo de um complexo depende do **arranjo espacial** entre as cadeias, que a sequência não contém.

**c) Por que a primeira cadeia, e não todas nem a "melhor":**

- **Sem pseudorreplicação.** Usar todas as cadeias faria um homotetrâmero contar como quatro exemplos quase idênticos, pesando mais no ajuste e estreitando artificialmente os intervalos de confiança.
- **Sem viés de seleção.** O critério usa só a **posição no arquivo e o tamanho**, nunca o dipolo. Escolher a cadeia maior, ou a de maior dipolo, enviesaria o rótulo.

**d) "Primeira" segundo o `.pdb` original.** O **PDB2PQR reordena as cadeias** (ordem alfabética do identificador), por isso a etapa 03 lê a ordem no `.pdb` original. Se a primeira cadeia estiver fora da faixa de tamanho (por exemplo, um peptídeo inibidor listado antes da proteína), usa-se a próxima cadeia dentro da faixa.

**e) Cadeias sem identificador.** Estruturas antigas às vezes não têm identificador de cadeia; o PDB2PQR dá a elas o nome "A" no `.pqr`. A etapa 03 desfaz essa troca (a cadeia volta a se chamar `_`), para que rótulo e descritores usem a mesma cadeia.

**f) Limitação a declarar.** O modelo prevê o dipolo de **uma cadeia polipeptídica** na conformação do cristal, **não o da unidade funcional**. Para proteínas que funcionam como oligômeros, o dipolo biologicamente relevante é o do oligômero, e isso fica fora do escopo.

**Por que não dividir o dipolo total pelo número de cadeias:** o dipolo é um **vetor**, e |μ_A + μ_B| ≤ |μ_A| + |μ_B|. Num homodímero simétrico (C2), as componentes perpendiculares ao eixo de simetria se cancelam, e "total ÷ 2" não descreve nenhuma das cadeias. Por isso cada cadeia tem seu dipolo calculado separadamente, com a sua própria origem.

---

## 6. Faixa de tamanho: 50 a 1000 resíduos

**A faixa vale para a cadeia do rótulo**, porque é ela que gera o rótulo e os descritores. Um monômero de 300 resíduos e um dímero de 2 × 150 são casos diferentes, e o tamanho da entrada não os distingue.

**Mínimo de 50:**

- **Estrutural:** abaixo de ~50 resíduos estão, em geral, peptídeos e fragmentos sem enovelamento estável; em complexos, muitas vezes são peptídeos ligantes. Não pertencem à população "proteínas" do estudo.
- **Estatístico:** as 20 frações de composição são proporções estimadas a partir de L resíduos, com variância de cerca de p(1−p)/L. Com L = 30, um único resíduo muda uma fração em 3,3 pontos percentuais.

**Máximo de 1000:**

- **Estatístico:** cadeias únicas acima de 1000 resíduos são raras. Com tão poucos exemplos, o modelo estaria **extrapolando** nessa região.
- **Físico:** cadeias tão longas costumam ter vários domínios, e o dipolo passa a depender do arranjo entre domínios, que é flexível e não está na sequência.

**Regra que torna a faixa legítima:** ela foi definida **antes de qualquer modelo** e **antes de abrir o teste**, por critérios físicos e pela distribuição dos dados, **nunca pelo desempenho**. Remover pontos porque o modelo erra neles seria manipular o resultado; delimitar a população de interesse, e declarar isso, é definir o escopo. O `resumo_selecao.txt` mostra a distribuição de tamanho de todas as cadeias e a porcentagem fora da faixa.

---

## 7. Descritores: só da sequência (etapa 04)

- **Nenhuma carga nem coordenada do `.pqr` é usada.** O dipolo é calculado diretamente das cargas, então usá-las como entrada seria vazamento de informação: o problema ficaria trivial e o resultado não serviria para triagem sem estrutura.
- **A sequência vem dos resíduos observados** (átomos Cα nas linhas `ATOM`), não da sequência depositada (SEQRES), pelo mesmo motivo de consistência: o dipolo só "enxerga" os resíduos modelados. As entradas em que o número de resíduos da sequência difere do `.pqr` são marcadas como `divergente`, e há uma análise de sensibilidade sem elas.
- **Os 35 descritores:** tamanho (número de resíduos e massa); carga (carga em pH 7, carga por composição K+R−D−E, ponto isoelétrico, contagens de D, E, K, R e fração de carregados); composição (as 20 frações); globais (aromaticidade, GRAVY, índice de instabilidade); e dois descritores próprios de como a carga se distribui **ao longo da sequência**. Calculados com o Biopython (Cock et al., 2009).
- Os dois descritores de posição são apenas uma **pista**: vizinhança na sequência não é vizinhança no espaço 3D.

---

## 8. Controle de redundância (etapa 04b)

- **Problema:** bancos de estruturas têm muitas estruturas da mesma proteína. Se cópias quase idênticas caem no treino e no teste, o modelo "reconhece" a proteína e o erro fica otimista.
- **Solução:** agrupar por identidade de sequência com o **MMseqs2** (Steinegger & Söding, 2017), com **identidade ≥ 30% e cobertura ≥ 80%** (`--cov-mode 0`, `-s 7.5`). Abaixo de ~30% fica a "zona crepuscular", em que a homologia deixa de ser detectável de forma confiável pela sequência (Rost, 1999); acima disso, as proteínas tendem a compartilhar o enovelamento. É o limiar usual em bioinformática.
- **Só a cadeia do rótulo entra no agrupamento**, porque é ela o objeto de cada exemplo. Entradas ligadas por qualquer cadeia em comum formam um grupo (componentes conexos).
- O modo `--fallback-exato` (só sequências idênticas) serve **apenas para testar o código**, nunca para resultados.

---

## 9. Divisão treino/teste (etapa 05)

- **80% treino / 20% teste**, feita **antes de qualquer exploração**, com semente fixa (42).
- **Por grupo** (todas as entradas de um grupo ficam do mesmo lado) e **estratificada pelos quartis do dipolo**, para que treino e teste tenham distribuições comparáveis.
- **O teste é usado uma única vez**, no fim (`06 --final`). O script pede confirmação e avisa se o teste já tiver sido usado.

---

## 10. Modelos e critério de sucesso (etapa 06)

| Modelo | Papel |
|---|---|
| **B0**: média do treino | Piso. Qualquer modelo útil precisa ganhar dele (R² ≈ 0). |
| **B1**: reta no número de resíduos | **Referência central.** O dipolo cresce com o tamanho, e a pergunta é se a sequência acrescenta algo **além** disso. |
| **B2**: tamanho + carga em pH 7 | Testa se a carga líquida acrescenta algo. Fisicamente, ela é o que torna o dipolo dependente da origem. |
| **Ridge** (Hoerl & Kennard, 1970) e **Elastic Net** (Zou & Hastie, 2005) | Lineares com regularização. Lidam com descritores correlacionados (tamanho, massa, contagens). O Elastic Net também seleciona descritores. |
| **Random Forest** (Breiman, 2001) e **Gradient Boosting** (Friedman, 2001; 2002) | Capturam relações não lineares e interações. |

**Critério de justificativa:** um modelo mais complexo só se justifica se **superar as três referências**, não apenas o B1. Se um modelo ganha do B1 mas empata com o B2, a conclusão honesta é que a carga explica o ganho. "Supera" significa, nos dois casos, que o intervalo de 95% da diferença de RMSE fica **inteiro abaixo de zero** contra B0, B1 e B2 — na validação cruzada, pelo teste t corrigido; no teste, pelo bootstrap pareado. Se o intervalo cruza o zero, o modelo não é distinguível daquela referência com estes dados, e isso deve ser relatado como tal.

A "carga" do B2 é a carga **estimada da sequência** em pH 7, não a do `.pqr`, por coerência com a premissa do projeto. A padronização dos descritores (e do alvo, nos lineares) fica **dentro do pipeline**, ajustada só com os dados de treino de cada partição, para evitar vazamento.

---

## 11. Validação cruzada aninhada e repetida

- **Laço externo** (5 partições × N repetições; 5 no trabalho): estima o erro em proteínas novas.
- **Laço interno** (3 partições; 5 no `--final`): escolhe os hiperparâmetros usando só os dados de treino da partição externa.
- **Por quê:** escolher hiperparâmetros e estimar o erro nos mesmos dados produz estimativas otimistas (Varma & Simon, 2006; Cawley & Talbot, 2010). As repetições reduzem a variância da estimativa, que depende de como os grupos caíram nas partições.
- **Todas as partições respeitam os grupos de sequência.**
- **Comparar modelos na validação cruzada exige correção.** As 25 partições não são independentes: os treinos de duas partições compartilham cerca de 75% das proteínas. Tratar as diferenças como independentes, ou contar vitórias, subestima a variância e produz "diferenças significativas" que não existem (Dietterich, 1998; Nadeau & Bengio, 2003). Por isso usamos o **teste t corrigido para validação cruzada repetida** (Nadeau & Bengio, 2003; Bouckaert & Frank, 2004).

---

## 12. Métricas e incerteza

| Métrica | O que mede |
|---|---|
| **RMSE**, **MAE** | Erro típico em debye. O RMSE pune mais os erros grandes; o MAE é mais robusto a valores extremos. Reportar os dois mostra se o erro está concentrado em poucas proteínas. |
| **R²** | Fração da variância explicada; é relativo ao B0. |
| **Spearman** | Se o modelo **ordena** bem as proteínas — o que importa para triagem. |
| **Precisão no quartil superior** | Cenário de triagem: das 25% com maior dipolo previsto, quantas são de fato elevadas (≥ Q3 do **treino**). O limiar vem só do treino, para não vazar informação do teste. |

**Incerteza:** no teste, intervalos de 95% por **bootstrap** (Efron & Tibshirani, 1993) com 1000 reamostragens; nas comparações entre modelos, **bootstrap pareado** com 5000 reamostragens (as mesmas proteínas reamostradas para os dois modelos), que é muito mais sensível que comparar dois intervalos separados, porque a variabilidade entre proteínas se cancela. Na validação cruzada, média e desvio-padrão entre partições, com o teste t corrigido.

---

## 13. Interpretação dos descritores (etapas 06b e 06c)

- **Elastic Net:** coeficientes padronizados, mais a **estabilidade** em 15 ajustes (em quantos o descritor foi mantido e se o sinal se manteve). Entre descritores muito correlacionados, a penalidade L1 escolhe de forma instável qual manter; o Elastic Net atenua isso, mas não elimina (Zou & Hastie, 2005). Por isso a estabilidade conta mais que um único ajuste.
- **Importância por impureza (06):** é enviesada a favor de descritores contínuos e com muitos valores distintos (Strobl et al., 2007). Use só como indicação; prefira a do 06c.
- **Importância por permutação (06c)** (Breiman, 2001; Fisher et al., 2019): embaralha um descritor nas proteínas de **validação** e mede o aumento do RMSE em debye. Fica fora da amostra de ajuste e não tem o viés da impureza.
- **Dependência parcial (06c)** (Friedman, 2001), do percentil 5 ao 95: a previsão média quando o descritor varia. Curva subindo = associada a dipolo maior. A direção é comparada com o sinal do Elastic Net; direções que discordam entre modelos devem ser relatadas como incertas.
- **Limitação:** a dependência parcial supõe que o descritor varia sozinho. Com descritores muito correlacionados (`n_residuos` e `massa_Da`), parte da curva vem de combinações irreais — por isso a faixa é limitada a P5–P95 e a direção é conferida com o Elastic Net. Uma alternativa mais robusta seriam os gráficos ALE (Apley & Zhu, 2020).
- **Nenhum coeficiente ou importância é prova de causa.**

---

## 14. Análises de sensibilidade previstas

1. Origem no centro de massa (`dipolo_cm`), em vez do centro geométrico.
2. **Alvo em escala logarítmica** (`06 --alvo log`): os modelos aprendem log(dipolo) e a previsão volta para debye antes das métricas, que continuam comparáveis. No log, as proteínas de dipolo muito alto pesam menos no ajuste. Atenção: exp() da previsão no log estima a **mediana** condicional, não a média, então tende a subestimar e pode piorar o RMSE; Spearman e a precisão no quartil superior são as métricas mais informativas aqui. Arquivos com sufixo `_log`.
3. **Sem as entradas divergentes** (`--sem-divergentes`), também no 06b e no 06c.
4. Rótulo da entrada inteira (`03 --rotulo entrada`), só para mostrar o efeito da escolha da seção 5.

---
