# MMIA - Métodos Matemáticos em Inteligência Artificial

<p align="center">
  <img src="documents/logo/logo_isel.png" alt="Logótipo do ISEL" width="100%">
</p>

---

**Instituição:** [Instituto Politécnico de Lisboa](https://www.ipl.pt/)  
**Escola:** [ISEL - Instituto Superior de Engenharia de Lisboa](https://www.isel.pt/)  
**Repositório:** [MMIA-projeto-1](https://github.com/Ninjaok/MMIA-projeto-1)  
**Curso:** [Mestrado em Matemática Aplicada para a Indústria](https://www.isel.pt/curso/mestrado/mestrado-em-matematica-aplicada-para-industria)  
**Unidade Curricular:** [MMIA - Métodos Matemáticos em Inteligência Artificial](https://www.isel.pt/mmai/metodos-matematicos-em-inteligencia-artificial)  
**Professor:** [Luís Silva](https://www.isel.pt/docentes/luis-manuel-ferreira-da-silva)  

## Índice

1. [Elementos da Equipa](#elementos-da-equipa)
2. [Palavras-Chave](#palavras-chave)
3. [Descrição](#descrição)
4. [Como Executar o Projeto](#como-executar-o-projeto)
   - [Windows](#windows)
   - [Linux / macOS](#linux--macos)
5. [Objetivo](#objetivo)
6. [Solução](#solução)
   - [Preparação e validação do dataset](#preparação-e-validação-do-dataset)
   - [Análise das estatísticas descritivas](#análise-estatísticas-descritivas)
   - [Correlações](#correlações)
      - [Correlação com a PE](#correlação-com-a-pe)
   - [Divisão do dataset](#divisão-do-dataset)
   - [Padronização e matriz X̃](#padronização-e-matriz-x̃)
   - [Gradiente, Hessiana e convexidade](#fundamentação-teórica)
   - [Solução de referência θ\*](#solução-de-referência-θ)
   - [Implementação de GD, SGD e mini-batch](#implementação-de-gd-sgd-e-mini-batch)
   - [Critérios de paragem e métricas](#critérios-de-paragem-e-métricas)
   - [Taxa de aprendizagem](#taxa-de-aprendizagem-com-e-sem-padronização)
   - [Dimensão do mini-batch](#dimensão-do-mini-batch)
   - [Inicialização](#inicialização)
   - [Decaimento da taxa de aprendizagem](#decaimento-da-taxa-de-aprendizagem)
   - [Comparação experimental](#comparação-experimental)
   - [Resultados obrigatórios](#resultados-obrigatórios)
   - [Integração e validação](#integração-e-validação)
7. [Conclusão](#conclusão)
8. [Plano de Trabalho](#plano-de-trabalho)
9. [Referências](#referências)

## Elementos da Equipa

- [Luan Ribeiro](https://github.com/Ninjaok) - 54993
- [Artur Albuquerque](https://www.linkedin.com/in/artur-albuquerque/) - 55793

## Palavras-Chave

Palavras-chave: Gradient Descent; Linear Regression; Convex Optimization; Convergence Analysis; Mean Squared Error (MSE); Stochastic Gradient Descent; Learning Rate; Condition Number; Moore-Penrose Pseudoinverse.

## Descrição

O projeto de [MMIA-projeto-1](https://github.com/Ninjaok/MMIA-projeto-1) tem como objetivo apresentar a implementação de métodos matemáticos de raiz, a exploração sistemática de hiperparâmetros, o processamento e a análise de bases de dados, bem como a avaliação crítica dos resultados obtidos. Pretende-se, assim, demonstrar competências em otimização numérica e análise de dados, aplicando conhecimentos matemáticos e computacionais na formulação de problemas de regressão como problemas de otimização.

## Como Executar o Projeto

O projeto corre localmente, sem Google Colab nem Jupyter. Todo o código está em [`projeto_gd_ccpp.py`](projeto_gd_ccpp.py), dividido em células `# %%` que também se podem correr uma a uma no VS Code ou no Spyder. As anotações e conclusões de cada secção estão na [Solução](#solução). O enunciado está em [`documents/enunciado_trabalho_computacional.pdf`](documents/enunciado_trabalho_computacional.pdf).

**Requisitos:** Python 3.9 ou superior, com `numpy`, `pandas` e `matplotlib` (ver [`requirements.txt`](requirements.txt)).

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white">
  <img alt="Pandas" src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white">
  <img alt="Matplotlib" src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square">
  <img alt="Git" src="https://img.shields.io/badge/Git-F05032?style=flat-square&logo=git&logoColor=white">
  <img alt="GitHub" src="https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white">
</p>

### Windows

```powershell
git clone https://github.com/Ninjaok/MMIA-projeto-1.git
cd MMIA-projeto-1

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python projeto_gd_ccpp.py
```

### Linux / macOS

```bash
git clone https://github.com/Ninjaok/MMIA-projeto-1.git
cd MMIA-projeto-1

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python projeto_gd_ccpp.py
```

## Objetivo

O projeto tem como objetivo compreender o comportamento dos métodos de gradiente descendente no contexto da regressão, analisando os fundamentos matemáticos que sustentam a sua aplicação em problemas de otimização. Pretende-se aprofundar a relação entre o gradiente, a matriz Hessiana e as propriedades da função de custo, em particular a convexidade e as condições que influenciam a convergência dos métodos.

Adicionalmente, procura-se avaliar a influência dos diferentes hiperparâmetros no processo de aprendizagem, identificando as condições que favorecem uma convergência eficiente e estável. Por fim, pretende-se comparar os resultados obtidos pelas três variantes, analisando as diferenças no desempenho computacional, na qualidade das soluções e na capacidade de generalização, de forma a identificar as vantagens e limitações de cada abordagem.

## Solução

### Preparação e validação do dataset

Carregámos o dataset CCPP e confirmámos que contém **N = 9568 observações**, sem valores em falta. Os dados foram obtidos a partir da primeira folha do ficheiro original [`Folds5x2_pp.xlsx`](data/Folds5x2_pp.xlsx), tendo sido posteriormente exportados para [`data/dados_ccpp.csv`](data/dados_ccpp.csv).

Durante o processo de validação, identificámos **41 linhas duplicadas**, correspondentes a aproximadamente **0,43% das observações**. Estas linhas apresentam valores idênticos nas cinco colunas. Verificámos ainda que não existem observações com valores iguais nas variáveis AT, V, AP e RH, mas com valores diferentes na variável PE.

Optámos por **não remover as observações duplicadas**, uma vez que, de acordo com o enunciado, a sua remoção altera as médias e os desvios-padrão em menos de 0,03. Esta variação é considerada pouco significativa, pelo que a manutenção de todas as observações não compromete de forma relevante os resultados da análise.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 2; dados [[5]](#referências).

### Análise Estatísticas Descritivas

Calculamos as estatísticas descritivas, as distribuições das 5 variáveis e a matriz de correlações. Depois identificamos as diferenças de escala e as suas consequências para a otimização.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="figures/boxplots/01_boxplot_ap.png" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="figures/boxplots/01_boxplot_at.png" width="100%">
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="figures/boxplots/01_boxplot_v.png" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="figures/boxplots/01_boxplot_rh.png" width="100%">
    </td>
  </tr>
<tr>
  <td colspan="2" align="center" valign="top">
    <img src="figures/boxplots/01_boxplot_pe.png" width="50%">
  </td>
</tr>
</table>

Os boxplots e a curtose mostram seis pontos fortes:

- **Escalas muito diferentes.** O AP concentra-se perto de 1013 mbar, enquanto o AT, o V e a RH ficam entre 0 e 100. A média do AP é 51,56 vezes a do AT. Com esta diferença, um passo adequado para um peso pode ser grande demais para outro, e por isso a A4 padroniza os dados.
- **O AP quase não varia.** A caixa do AP (de Q1 a Q3) tem só 8,16 mbar, e a razão desvio/média é 0,0059, contra 0,1992 a 0,3792 nas outras explicativas. Sem padronização, a coluna do AP fica quase proporcional à coluna de 1s do termo independente b, e o efeito de b mistura-se com o do peso do AP.
- **Poucos outliers.** Só o AP (88: 15 abaixo e 73 acima) e a RH (12, todos de humidade baixa) os têm. O AT, o V e a PE não têm nenhum. Ao todo são 100 observações, cerca de 1 % dos dados.
- **Distribuições sem grande assimetria.** Em todas as variáveis a média fica perto da mediana, com uma diferença máxima de 2,82 MW na PE.
- **Nenhuma variável tem caudas pesadas.** A curtose em excesso, $k = \frac{m_4}{m_2^2} - 3$, vale 0 na normal; abaixo de 0 a distribuição é **platicúrtica** (achatada, caudas leves) e acima de 0 é **leptocúrtica** (pontiaguda, caudas pesadas). Nenhuma variável é leptocúrtica, por isso não há valores extremos a dominar o custo quadrático J nem o gradiente.
  - **AT, V e PE são platicúrticas** ($k$ = −1,04, −1,44 e −1,05). A distribuição ao fundo dos boxplots é larga e tem dois picos, que achatam a forma. O V é a variável mais achatada.
  - **AP é mesocúrtica** ($k$ = 0,09), a mais próxima da normal, com um só pico. Os seus 88 outliers não vêm de caudas pesadas, mas de a caixa ser muito estreita, o que encurta os bigodes.
  - **RH é ligeiramente platicúrtica** ($k$ = −0,44). Tem um só pico e uma cauda mais longa para a humidade baixa, onde estão os seus 12 outliers.
- **A distribuição ao fundo mostra formas que a média e a mediana escondem.**
  - **AT e PE têm dois picos**: no AT, perto de 14 °C e de 25 °C (o maior); na PE, perto de 440 MW (o maior) e de 465 MW. Os picos principais ficam em lados opostos da escala, a temperatura nos valores altos e a energia nos baixos, o que é coerente com a correlação negativa entre as duas (−0,9481).
  - **O V tem um pico estreito** perto de 41 cm Hg e uma zona larga entre 60 e 72 cm Hg. Há 13 observações entre 25,36 e 27,2 cm Hg, separadas das restantes, que começam acima de 32,8 cm Hg.
  - **O AP tem um só pico**, perto de 1013 mbar.
  - **A RH concentra-se entre 60 % e 90 %**, com uma cauda à esquerda até 25,56 %.
  - A regressão linear não exige variáveis com distribuição normal, por isso nenhuma destas formas impede o ajuste.

A RH chega a 100,16 %, com 55 observações acima de 100 %, o que não é fisicamente esperado. O dataset não documenta a causa; a explicação mais provável é ruído do sensor.

### Correlações

Medimos a relação linear entre cada par de variáveis com o coeficiente de correlação de Pearson,

$$r_{xy} = \frac{\sum_i (x_i - \bar x)(y_i - \bar y)}{\sqrt{\sum_i (x_i - \bar x)^2}\,\sqrt{\sum_i (y_i - \bar y)^2}}, \qquad -1 \le r_{xy} \le 1.$$

Perto de 1, as duas variáveis sobem juntas; perto de −1, quando uma sobe a outra desce; perto de 0, não há relação linear. A matriz de correlações das cinco variáveis, calculada nas 9568 observações, é:

<table>
  <tr>
    <td align="center">
      <img src="figures/heatmaps/02_matriz_correlacoes.png" width="100%">
    </td>
  </tr>
</table>

#### Correlação com a PE

A tabela classifica a correlação de cada variável explicativa com a PE. O quadrado $r^2$ indica a fração da variação da PE que essa variável, sozinha, explica por uma reta.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="figures/scatter_plots/03_correlacao_pe_at.png" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="figures/scatter_plots/03_correlacao_pe_v.png" width="100%">
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="figures/scatter_plots/03_correlacao_pe_ap.png" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="figures/scatter_plots/03_correlacao_pe_rh.png" width="100%">
    </td>
  </tr>
</table>

Cada gráfico mostra a nuvem de pontos da PE contra uma variável explicativa, a reta dos mínimos quadrados (a verde, a cor da PE) e a **banda de predição de 95 %** (a cinzento). A banda indica onde se espera que caia uma nova observação de PE para cada valor da variável:

$$\hat y(x) \pm t_{0{,}975;\,n-2}\; s\, \sqrt{1 + \frac{1}{n} + \frac{(x - \bar x)^2}{S_{xx}}}, \qquad s = \sqrt{\frac{\sum_i (y_i - \hat y_i)^2}{n - 2}}, \qquad S_{xx} = \sum_i (x_i - \bar x)^2,$$

com $t_{0{,}975;\,n-2} \approx 1{,}96$, porque $n = 9568$. O termo $1$ dentro da raiz é o ruído de cada observação; os outros dois são a incerteza da própria reta.

| Variável | Meia-largura da banda (na média de x) | Pontos dentro da banda |
| :---: | :---: | :---: |
| AT | ± 10,6 MW | 95,3 % |
| V | ± 16,5 MW | 94,2 % |
| AP | ± 28,6 MW | 95,8 % |
| RH | ± 30,8 MW | 97,5 % |

- **A largura da banda acompanha a força da correlação.** Com o AT, uma reta prevê a PE com um erro de cerca de ±10,6 MW; com a RH, o erro chega a ±30,8 MW, quase a amplitude da PE inteira (75,5 MW). Uma correlação fraca deixa a PE quase por explicar.
- **A cobertura confirma a banda.** Entre 94,2 % e 97,5 % dos pontos ficam dentro dela, perto dos 95 % esperados. Os desvios vêm de os resíduos não serem exatamente normais nem terem a mesma dispersão ao longo de x: no V, por exemplo, os pontos formam grupos verticais.
- **Porque não a banda de confiança.** A banda de confiança mostra só a incerteza da reta (sem o termo $1$). Com 9568 observações é muito estreita, de ±0,3 MW no AT a ±1 MW no AP, e ficaria escondida por baixo da linha.

- **AT é a variável com a relação linear mais forte** com a energia produzida: quando a temperatura sobe, a PE tende a descer. Sozinha, explica cerca de 90 % da variação da PE. Os boxplots mostram o mesmo: os picos principais do AT e da PE ficam em lados opostos da escala, a temperatura nos valores altos e a energia nos baixos.
- **V tem uma relação do mesmo sentido, um pouco mais fraca**, e explica cerca de 76 % da variação da PE.
- **AP e RH têm relações positivas e moderadas**: quando sobem, a PE tende a subir, mas explicam só cerca de 27 % e 15 % da variação.
- **Estes valores não se somam.** O AT e o V estão fortemente correlacionados entre si (0,8441), por isso grande parte do que o V explica já está no AT.

A classificação usa os limites |r| ≥ 0,7 (forte) e 0,3 ≤ |r| < 0,7 (moderada), escolhidos por nós como convenção.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 5.1; Aggarwal [[1]](#referências), secção 4.5.5.

### Divisão do dataset

As 9568 observações foram baralhadas com `np.random.default_rng(42).permutation` e divididas em três conjuntos, como pede o enunciado:

$$n_{\text{treino}} = \operatorname{round}(0{,}70\, n) = 6698, \qquad n_{\text{validação}} = \operatorname{round}(0{,}15\, n) = 1435, \qquad n_{\text{teste}} = n - n_{\text{treino}} - n_{\text{validação}} = 1435.$$

| Conjunto | Observações | Proporção | X | y | Média da PE (MW) | Desvio-padrão da PE (MW) | Uso |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| Treino | 6698 | 70 % | 6698 × 4 | 6698 | 454,41 | 17,11 | ajustar os pesos θ e calcular μ e σ da padronização |
| Validação | 1435 | 15 % | 1435 × 4 | 1435 | 454,77 | 16,99 | escolher os hiperparâmetros (η, B, decaimento) |
| Teste | 1435 | 15 % | 1435 × 4 | 1435 | 453,76 | 16,93 | avaliação final, usado uma única vez |

- **Reprodutível.** A semente 42 fixa a permutação: correr o script outra vez dá exatamente os mesmos três conjuntos.
- **Sem perdas nem sobreposições.** O teste é calculado por subtração, para que os três tamanhos somem sempre 9568. As interseções treino ∩ validação, treino ∩ teste e validação ∩ teste têm 0 linhas, e a união tem 9568 linhas diferentes.
- **X e y alinhados.** Em cada conjunto, X e y saem dos mesmos índices, por isso cada linha de X corresponde ao seu valor de PE.
- **Conjuntos representativos.** A média e o desvio-padrão da PE são quase iguais nos três conjuntos (diferença máxima de 1,0 MW na média), por isso nenhum fica com uma parte "mais fácil" ou "mais difícil" dos dados.
- **O teste fica de fora até ao fim.** Nenhuma decisão (padronização, η, B, decaimento) usa o teste; só assim o erro de teste estima o desempenho em dados novos.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 5.2.

### Padronização e matriz X̃

Padronizamos as 4 variáveis explicativas com μ e σ do treino, sem padronizar o termo independente. Depois construímos X̃ nas versões bruta e padronizada.

### Conclusões da padronização e da matriz X̃

A padronização responde às diferenças de escala encontradas na A2. Sem ela, o gradiente descendente pode oscilar e convergir devagar. A A6 quantifica o efeito no condicionamento de X̃ᵀX̃.

Cada valor foi transformado com (x − μ) / σ. O resultado diz a quantos desvios-padrão a observação está da média: positivo acima, negativo abaixo. Por exemplo, a primeira observação do treino tem AT = 13,70 °C, que passa a −0,7966.

Em notação matemática, para cada variável explicativa $j = 1, \dots, 4$, com os $N$ exemplos de treino:

$$\mu_j = \frac{1}{N}\sum_{i=1}^{N} x_{ij}, \qquad \sigma_j = \sqrt{\frac{1}{N}\sum_{i=1}^{N}\left(x_{ij} - \mu_j\right)^2}, \qquad x_{ij}^{\text{pad}} = \frac{x_{ij} - \mu_j}{\sigma_j}$$

A matriz de dados aumentada e o vetor de parâmetros são

$$\tilde X = \begin{bmatrix} 1 & AT_1 & V_1 & AP_1 & RH_1 \\ \vdots & \vdots & \vdots & \vdots & \vdots \\ 1 & AT_N & V_N & AP_N & RH_N \end{bmatrix} \in \mathbb{R}^{N \times 5}, \qquad \theta = \begin{bmatrix} b \\ w_1 \\ w_2 \\ w_3 \\ w_4 \end{bmatrix} \in \mathbb{R}^{5}$$

e a linha $i$ de $\tilde X\theta$ é a previsão $\hat y_i = b + w_1 AT_i + w_2 V_i + w_3 AP_i + w_4 RH_i$.

A média e o desvio-padrão de AT, V, AP e RH vêm só do treino, com divisão por n (`ddof=0`). O treino padronizado tem média 0 e desvio-padrão 1 em todas as variáveis. A validação e o teste foram padronizados com os valores do treino, e as suas médias ficaram entre −0,0412 e 0,0536.

A coluna de 1s do termo independente entrou depois da padronização, por isso não foi padronizada, como exige o enunciado. Obtivemos seis matrizes X̃ de 5 colunas (1, AT, V, AP, RH): treino, validação e teste, cada uma na versão bruta e na padronizada. A resposta PE não foi padronizada e mantém-se em MW.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secções 2 e 5.3; Aggarwal [[1]](#referências), secção 4.5.5.

### Fundamentação teórica

Esta secção responde às cinco alíneas do enunciado:

1. ∇_w J(w,b) e ∂J/∂b
2. ∇J(θ) na forma matricial
3. Hessiana ∇²J(θ)
4. Convexidade; condições para convexidade estrita e unicidade do minimizador
5. Consequências da convexidade (mínimos locais e globais)

**Ponto de partida.** A função de custo é

$$J(w, b) = \frac{1}{2N}\sum_{i=1}^{N}\left(w^\top x_i + b - y_i\right)^2 = \frac{1}{2N}\sum_{i=1}^{N} r_i^2, \qquad r_i = w^\top x_i + b - y_i$$

em que $r_i$ é o resíduo da observação $i$ (previsão menos valor real). Em forma matricial, com $r = \tilde X\theta - y$,

$$J(\theta) = \frac{1}{2N}\left\lVert \tilde X\theta - y \right\rVert_2^2$$

**3.1.1 Gradiente em ordem a $w$ e derivada em ordem a $b$.** Pela regra da cadeia, $\frac{\partial}{\partial w_j} r_i^2 = 2 r_i \frac{\partial r_i}{\partial w_j} = 2 r_i x_{ij}$ e $\frac{\partial}{\partial b} r_i^2 = 2 r_i$. Como a derivada de uma soma é a soma das derivadas, e o 2 cancela com o $\frac{1}{2}$:

$$\frac{\partial J}{\partial w_j} = \frac{1}{2N}\sum_{i=1}^{N} 2\, r_i\, x_{ij} = \frac{1}{N}\sum_{i=1}^{N} r_i\, x_{ij}, \qquad \frac{\partial J}{\partial b} = \frac{1}{2N}\sum_{i=1}^{N} 2\, r_i = \frac{1}{N}\sum_{i=1}^{N} r_i$$

$$\boxed{\nabla_w J(w, b) = \frac{1}{N}\sum_{i=1}^{N} r_i\, x_i, \qquad \frac{\partial J}{\partial b} = \frac{1}{N}\sum_{i=1}^{N} r_i}$$

A derivada em $b$ é a média dos resíduos; a derivada em $w_j$ é a média dos resíduos pesados pela variável $j$.

**3.1.2 Gradiente na forma matricial.** Expandindo a norma ao quadrado com $(AB)^\top = B^\top A^\top$:

$$\left\lVert \tilde X\theta - y \right\rVert^2 = \theta^\top \tilde X^\top \tilde X\, \theta - 2\, y^\top \tilde X\, \theta + y^\top y$$

Com as regras $\nabla_\theta(\theta^\top A\theta) = 2A\theta$ (para $A$ simétrica) e $\nabla_\theta(c^\top\theta) = c$, e multiplicando por $\frac{1}{2N}$:

$$\nabla \left\lVert \tilde X\theta - y \right\rVert^2 = 2\tilde X^\top \tilde X\,\theta - 2\tilde X^\top y \qquad\Longrightarrow\qquad \boxed{\nabla J(\theta) = \frac{1}{N}\tilde X^\top\left(\tilde X\theta - y\right)}$$

O resultado coincide com 3.1.1: a primeira coluna de $\tilde X$ (os 1s) dá $\frac{1}{N}\sum_i r_i$, a derivada em $b$, e cada coluna de uma variável dá $\frac{1}{N}\sum_i r_i x_{ij}$. As dimensões são $(5 \times N)(N \times 1) = 5 \times 1$, uma componente por parâmetro.

**3.1.3 Hessiana.** Derivando $\nabla J(\theta) = \frac{1}{N}\tilde X^\top\tilde X\,\theta - \frac{1}{N}\tilde X^\top y$ mais uma vez, o segundo termo não depende de $\theta$:

$$\boxed{H = \nabla^2 J(\theta) = \frac{1}{N}\tilde X^\top \tilde X}, \qquad H_{jk} = \frac{\partial^2 J}{\partial\theta_j\,\partial\theta_k} = \frac{1}{N}\sum_{i=1}^{N}\tilde x_{ij}\,\tilde x_{ik}$$

A Hessiana é uma matriz $5 \times 5$ simétrica, $(\tilde X^\top\tilde X)^\top = \tilde X^\top\tilde X$, e constante: como $J$ é quadrática, a curvatura é a mesma em todos os pontos.

**3.1.4 Convexidade, convexidade estrita e unicidade.** Uma função duas vezes diferenciável é convexa se a Hessiana é semidefinida positiva. Para qualquer $v \in \mathbb{R}^5$, usando $v^\top\tilde X^\top = (\tilde X v)^\top$:

$$v^\top H\, v = \frac{1}{N}\, v^\top\tilde X^\top\tilde X\, v = \frac{1}{N}\,(\tilde X v)^\top(\tilde X v) = \frac{1}{N}\left\lVert \tilde X v \right\rVert_2^2 \;\ge\; 0$$

Logo $H$ é semidefinida positiva e $J$ é convexa. O valor só é zero se $\tilde X v = 0$. Se as 5 colunas de $\tilde X$ forem linearmente independentes, isto é, $\operatorname{rank}(\tilde X) = 5$, isso só acontece para $v = 0$:

$$\operatorname{rank}(\tilde X) = 5 \;\Longrightarrow\; v^\top H v > 0 \ \ \forall\, v \ne 0 \;\Longrightarrow\; H \text{ definida positiva} \;\Longrightarrow\; J \text{ estritamente convexa} \;\Longrightarrow\; \theta^* \text{ único}$$

Em termos de valores próprios, se $Hv = \lambda v$ com $\lVert v\rVert = 1$, então $v^\top H v = \lambda$; $H$ é definida positiva se e só se todos os $\lambda > 0$. Se uma coluna fosse combinação das outras (por exemplo, AP exatamente constante, proporcional à coluna de 1s), existiria $v \ne 0$ com $\tilde X v = 0$, a curvatura nessa direção seria nula e haveria infinitos minimizadores. No CCPP o AP varia pouco, pelo que as colunas são independentes mas quase dependentes, o que torna o problema mal condicionado sem padronização (A6).

**3.1.5 Consequências da convexidade.**

Uma função convexa e diferenciável nunca fica abaixo dos seus hiperplanos tangentes:

$$J(\theta) \ge J(\theta_0) + \nabla J(\theta_0)^\top (\theta - \theta_0) \quad \text{para quaisquer } \theta, \theta_0.$$

Seja $\theta_0$ um ponto onde o gradiente é nulo, $\nabla J(\theta_0) = 0$. Aí o segundo termo desaparece e fica $J(\theta) \ge J(\theta_0)$ para todo o $\theta$. Logo, $\theta_0$ é um mínimo global. Como J é convexa (alínea 4), qualquer ponto onde o gradiente se anula, e portanto qualquer mínimo local, é também um mínimo global.

Quando $\tilde X$ tem as 5 colunas linearmente independentes, J é estritamente convexa e o minimizador é único (alínea 4). Esse minimizador é a solução de referência $\theta^*$ calculada na A6.

Para o gradiente descendente, isto tem três consequências:

1. O algoritmo não pode ficar preso num mínimo local que não seja o global, porque esses mínimos não existem.
2. Como o minimizador é único, todas as inicializações levam ao mesmo $\theta^*$, se o algoritmo convergir. A inicialização só altera o número de iterações necessárias.
3. O gradiente só se anula em $\theta^*$, o que justifica usar $\|\nabla J(\theta)\|_2 < \varepsilon$ como critério de paragem. Um gradiente pequeno não basta, porém, para que $\theta$ esteja perto de $\theta^*$. Como $\nabla J(\theta) = \nabla^2 J \, (\theta - \theta^*)$, temos $\|\theta - \theta^*\|_2 \le \|\nabla J(\theta)\|_2 / \lambda_{\min}$, onde $\lambda_{\min}$ é o menor valor próprio da Hessiana. Quando $\lambda_{\min}$ é muito pequeno, $\theta$ pode estar longe de $\theta^*$ mesmo com um gradiente pequeno.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 3.1; Aggarwal [[1]](#referências), secções 3.3.8 (matrizes semidefinidas positivas), 4.3 (funções convexas) e 4.6.2 (identidades de cálculo matricial); Bishop [[2]](#referências), secção 3.1.1.

### Solução de referência θ\*

Calculamos θ\* por QR ou pseudoinversa, sem inverter X̃ᵀX̃.

**Equações normais.** No mínimo, o gradiente anula-se. Multiplicando por $N > 0$ e distribuindo:

$$\nabla J(\theta^*) = \frac{1}{N}\tilde X^\top\left(\tilde X\theta^* - y\right) = 0 \;\Longrightarrow\; \tilde X^\top\tilde X\theta^* - \tilde X^\top y = 0 \;\Longrightarrow\; \boxed{\tilde X^\top\tilde X\,\theta^* = \tilde X^\top y}$$

São 5 equações lineares em 5 incógnitas. Geometricamente, $\tilde X^\top r^* = 0$: o vetor dos resíduos no ótimo é perpendicular a todas as colunas de $\tilde X$.

**Porquê QR e não a inversa.** O número de condição mede quanto uma matriz amplifica os erros de arredondamento (com cerca de 16 algarismos significativos em vírgula flutuante, $\kappa \approx 10^k$ pode custar até $k$ algarismos). Formar $\tilde X^\top\tilde X$ eleva o condicionamento ao quadrado, $\kappa(\tilde X^\top\tilde X) = \kappa(\tilde X)^2$. Nos dados brutos, $\kappa(\tilde X^\top\tilde X) \approx 4{,}4 \times 10^{10}$, enquanto a QR trabalha com $\kappa(\tilde X) = \sqrt{4{,}4 \times 10^{10}} \approx 2{,}1 \times 10^{5}$.

**Resolução por QR.** Com $\tilde X = QR$, $Q^\top Q = I$ e $R$ triangular superior com diagonal sem zeros:

$$(QR)^\top(QR)\,\theta^* = (QR)^\top y \;\Longrightarrow\; R^\top \underbrace{Q^\top Q}_{=\,I} R\,\theta^* = R^\top Q^\top y \;\Longrightarrow\; R^\top\left(R\theta^* - Q^\top y\right) = 0 \;\Longrightarrow\; \boxed{R\,\theta^* = Q^\top y}$$

$R^\top$ é invertível, pelo que $R^\top v = 0$ implica $v = 0$; não é preciso calcular nenhuma inversa. O sistema triangular resolve-se por substituição para trás, da última linha para a primeira:

$$\theta_k = \frac{\left(Q^\top y\right)_k - \sum_{l > k} R_{kl}\,\theta_l}{R_{kk}}, \qquad k = 5, 4, \dots, 1$$

**Expansão exata de $J$ em torno de $\theta^*$.** Para qualquer desvio $d$, com $r^* = \tilde X\theta^* - y$ e $\tilde X^\top r^* = 0$:

$$J(\theta^* + d) = \frac{1}{2N}\left\lVert r^* + \tilde X d \right\rVert^2 = \underbrace{\frac{1}{2N}\lVert r^*\rVert^2}_{J(\theta^*)} + \underbrace{d^\top\left(\tfrac{1}{N}\tilde X^\top r^*\right)}_{=\,0} + \frac{1}{2N}\lVert\tilde X d\rVert^2 \;\Longrightarrow\; \boxed{J(\theta^* + d) = J(\theta^*) + \tfrac{1}{2}\, d^\top H\, d}$$

Como $d^\top H d > 0$ para $d \ne 0$, qualquer afastamento de $\theta^*$ aumenta $J$: $\theta^*$ é o único mínimo global. A igualdade é exata porque $J$ é quadrática. Substituindo $\tilde X^\top y = \tilde X^\top\tilde X\theta^*$ no gradiente obtém-se também

$$\boxed{\nabla J(\theta) = H\,(\theta - \theta^*)}$$

**Verificação da decomposição QR.**

Para confirmar a decomposição, comparámos o produto Q·R com a matriz X̃ de treino padronizada (6698 × 5). O teste de igualdade exata (`np.array_equal`) falha por causa dos erros de arredondamento em vírgula flutuante. O teste com tolerância (`np.allclose`) passa. A maior diferença entre Q·R e X̃ fica abaixo de 10⁻¹³. O valor exato muda de máquina para máquina. Os dados padronizados estão em geral entre −4 e 4, muito acima desta diferença. A decomposição reconstrói X̃, e com ela θ\* calcula-se sem inverter X̃ᵀX̃.

**Lado direito do sistema.**

Com X̃ = QR e QᵀQ = I, o problema de mínimos quadrados reduz-se a Rθ = Qᵀy. O vetor `Qt_y` tem 5 valores, um por coluna de Q. Cada valor é a projeção de y nessa coluna. Estes valores ainda não são os parâmetros do modelo (b e os pesos de AT, V, AP e RH). Os parâmetros saem da resolução de Rθ = Qᵀy na célula seguinte. É a matriz R que liga as colunas de Q às colunas de X̃.

**Cálculo e verificação de θ\*.**

Como R é triangular superior, o sistema Rθ = Qᵀy resolve-se com `np.linalg.solve`, sem inverter X̃ᵀX̃. Obtivemos θ\* = (454,408; −14,8587; −2,9385; 0,2864; −2,3104), pela ordem b, AT, V, AP e RH. Para confirmar, calculámos θ\* de novo com `np.linalg.lstsq`, que usa outro método (SVD). Os dois vetores coincidem (`np.allclose` devolve `True`). X̃ tem característica (rank) 5, ou seja, as cinco colunas são linearmente independentes. Este θ\* é a referência para medir até onde chegam o GD, o SGD e o mini-batch.

**Verificação do QR e de θ\*.**

Além da reconstrução Q·R = X̃, confirmam-se QᵀQ = I e R triangular superior. Os três testes com `np.allclose` devolvem `True`. Com os resíduos r = X̃θ\* − y, o gradiente é ∇J(θ\*) = (1/N)·X̃ᵀr. As suas cinco componentes ficam abaixo de 10⁻¹² em valor absoluto, o que é zero à precisão da máquina. θ\* é, por isso, um ponto estacionário de J. A Hessiana (1/N)·X̃ᵀX̃ tem todos os valores próprios positivos, e o menor é 0,1021. Logo, J é estritamente convexa e este ponto é o seu único mínimo global.

**Fórmulas da Hessiana e do condicionamento.** Os valores próprios $\lambda$ de $H$ resolvem $Hv = \lambda v$ e são as curvaturas de $J$ nas direções principais (os vetores próprios $v$). Deles saem três números:

$$\kappa = \frac{\lambda_{\max}}{\lambda_{\min}}, \qquad 0 < \eta < \frac{2}{\lambda_{\max}}, \qquad \frac{\text{eixo maior}}{\text{eixo menor}} = \sqrt{\kappa}$$

O limite de $\eta$ vem do caso a uma dimensão: em $J(\theta) = \frac{\lambda}{2}\theta^2$, um passo de GD dá $\theta_{\text{novo}} = (1 - \eta\lambda)\,\theta$, que só converge se $\lvert 1 - \eta\lambda\rvert < 1$. As curvas de nível $J = c$ são elipses com semi-eixos proporcionais a $1/\sqrt{\lambda}$, daí a razão $\sqrt{\kappa}$. Nos dados padronizados, $H$ é a matriz de correlações das variáveis, com a linha e a coluna de $b$ à parte:

$$H_{\text{pad}} \approx \begin{bmatrix} 1 & 0 & 0 & 0 & 0 \\ 0 & 1 & 0{,}8456 & -0{,}5029 & -0{,}5407 \\ 0 & 0{,}8456 & 1 & -0{,}4121 & -0{,}3096 \\ 0 & -0{,}5029 & -0{,}4121 & 1 & 0{,}1020 \\ 0 & -0{,}5407 & -0{,}3096 & 0{,}1020 & 1 \end{bmatrix}$$

| | $\lambda_1$ | $\lambda_2$ | $\lambda_3$ | $\lambda_4$ | $\lambda_5$ |
| --- | --- | --- | --- | --- | --- |
| Padronizado | 0,1021 | 0,5555 | 0,9069 | 1,0000 | 2,4354 |
| Bruto | $2{,}35 \times 10^{-5}$ | 9,07 | 135,4 | 286,7 | $1{,}035 \times 10^{6}$ |

| | Padronizado | Bruto |
| --- | --- | --- |
| $\kappa = \lambda_{\max}/\lambda_{\min}$ | $2{,}4354 / 0{,}1021 = 23{,}84$ | $1{,}0354 \times 10^{6} / 2{,}3466 \times 10^{-5} = 4{,}41 \times 10^{10}$ |
| $\eta_{\max} = 2/\lambda_{\max}$ | $2 / 2{,}4354 = 0{,}821$ | $2 / 1{,}0354 \times 10^{6} = 1{,}93 \times 10^{-6}$ |
| $\sqrt{\kappa}$ (forma das curvas de nível) | $4{,}88$ (taça ligeiramente oval) | $2{,}10 \times 10^{5}$ (ravina) |

O $\lambda_{\max}$ bruto vem do AP: $H_{44} = \frac{1}{N}\sum_i AP_i^2 \approx 1{,}03 \times 10^{6}$, porque $1013^2 \approx 1{,}03 \times 10^{6}$. O $\lambda_{\min}$ padronizado está sobretudo na direção em que AT sobe e V desce (vetor próprio com cerca de −0,77 em AT e +0,57 em V), consequência da correlação de 0,85 entre as duas.

**Valores próprios da Hessiana e número de condição.**

A Hessiana de J é H = (1/N)·X̃ᵀX̃ e não depende de θ. Os seus valores próprios são as curvaturas de J nas cinco direções principais. Nos dados padronizados vão de 0,1021 a 2,4354. O valor 1,0 corresponde à direção do termo independente, porque a centragem deixa as outras colunas perpendiculares à coluna de 1s.

Nos dados brutos, os valores próprios vão de 2,35 × 10⁻⁵ a 1,04 × 10⁶. A curvatura máxima vem sobretudo do AP, com valores perto de 1013 mbar. A mínima vem da direção em que o AP e a coluna de 1s quase se anulam.

O número de condição κ = λmax/λmin é 23,84 com padronização e 4,41 × 10¹⁰ sem ela. Para o gradiente descendente convergir, o passo tem de cumprir η < 2/λmax. Isto dá η < 0,82 nos dados padronizados e η < 1,9 × 10⁻⁶ nos brutos. Com um passo tão pequeno, a direção de curvatura 2,35 × 10⁻⁵ quase não avança, e o método fica lento.

**Visualização de J em ℝ³.**

Os gráficos mostram um corte de J em que só variam b e w_AP. Os outros três parâmetros ficam fixos em θ\*.

Sem padronização, a superfície é uma ravina. As curvas de nível são retas quase paralelas: elipses tão alongadas que não fecham dentro da janela. O fundo da ravina segue a direção em que subir b em cerca de 1013 e descer w_AP em 1 deixa as previsões quase iguais. Isto acontece porque o AP varia pouco em torno de 1013 mbar e a sua coluna é quase paralela à coluna de 1s. É a direção do valor próprio mínimo, 2,35 × 10⁻⁵. Na mesma janela, J chega a cerca de 180 000 com variações de ±0,3 em w_AP e de ±300 em b.

Com padronização, a superfície é uma taça e as curvas de nível são círculos centrados em θ\*. Neste corte, as duas curvaturas valem 1. A coluna de 1s e a coluna do AP padronizada são perpendiculares e têm a mesma escala. O κ = 23,84 do modelo completo vem de outras direções, sobretudo do par AT e V (correlação 0,84), que este corte não mostra.

Na taça, o gradiente aponta para θ\*. Na ravina, aponta quase perpendicularmente ao fundo, e o método oscila entre as paredes e avança devagar ao longo do vale.

### Conclusões da solução de referência e do condicionamento

No treino, J(θ\*) ≈ 10,28, o que corresponde a um MSE de 20,56 e a um RMSE de cerca de 4,53 MW. Nenhum algoritmo pode descer abaixo deste custo no treino. A distância ‖θ − θ\*‖ mede quanto falta a cada método da Parte B.

Os pesos padronizados dão a variação da PE por desvio-padrão de cada variável. O AT domina: cerca de −15 MW por desvio-padrão, contra menos de 3 MW em valor absoluto nas outras três. Em unidades originais, o mesmo efeito é −1,991 MW por °C. O termo independente é a média da PE no treino. O peso do RH é negativo apesar da correlação positiva com a PE (0,3898). Esse peso mede o efeito do RH com AT, V e AP fixos.

Os valores próprios têm três consequências para a implementação. Primeiro, como ∇J(θ) = H(θ − θ\*), qualquer θ cumpre ‖θ − θ\*‖ ≤ ‖∇J(θ)‖/λmin ≈ 9,8·‖∇J(θ)‖ nos dados padronizados. Se o treino parar quando a norma do gradiente for inferior a ε, θ fica a menos de cerca de 10ε de θ\*. Segundo, o próprio θ\* tem gradiente inferior a 10⁻¹² (inferior a 10⁻⁹ nos dados brutos). Tolerâncias abaixo desse nível não são atingíveis. Terceiro, com η = 1/λmax, o erro na direção mais plana diminui por um fator 1 − 1/κ em cada iteração. Reduzi-lo um milhão de vezes exige cerca de 330 iterações nos dados padronizados (κ = 23,84). Nos brutos (κ = 4,41 × 10¹⁰), exige cerca de 6 × 10¹¹.

$$k = \frac{\ln\left(10^{-6}\right)}{\ln\left(1 - 1/\kappa\right)}: \qquad k_{\text{pad}} = \frac{-13{,}82}{\ln(1 - 1/23{,}84)} = \frac{-13{,}82}{-0{,}0429} \approx 322, \qquad k_{\text{bruto}} \approx 4{,}41 \times 10^{10} \times 13{,}82 \approx 6 \times 10^{11}$$

Daqui resulta a configuração da Parte B. As experiências com GD, SGD e mini-batch usam os dados padronizados. Aí, todos os passos da grelha do enunciado, de 10⁻⁵ a 10⁻¹, ficam abaixo do limite 2/λmax ≈ 0,82. Nos dados brutos, esses passos estão todos acima de 1,9 × 10⁻⁶ e o método diverge. A comparação pedida no enunciado exige aí passos abaixo desse valor. Mesmo com esses passos, não se espera convergência num número de épocas razoável.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 3.2; Aggarwal [[1]](#referências), secções 2.7.2 (decomposição QR), 2.8.1 (pseudoinversa), 2.9 (matrizes mal condicionadas), 3.3.7 (matrizes simétricas) e 4.7 (regressão linear).

### Implementação de GD, SGD e mini-batch

Implementamos os três algoritmos de raiz em NumPy, sem otimizadores prontos. A função aceita a taxa de aprendizagem, o máximo de épocas, a inicialização, a dimensão do mini-batch, o embaralhamento e a semente.

**Regra de atualização.** As três variantes usam o mesmo passo, $\theta \leftarrow \theta - \eta\, g$, e diferem apenas no lote $\mathcal{B}$ de $B$ linhas usado para estimar o gradiente:

$$g_{\mathcal{B}}(\theta) = \frac{1}{B}\sum_{i \in \mathcal{B}} \tilde x_i\left(\tilde x_i^\top\theta - y_i\right) = \frac{1}{B}\,\tilde X_{\mathcal{B}}^\top\left(\tilde X_{\mathcal{B}}\theta - y_{\mathcal{B}}\right)$$

| Variante | Lote | Atualizações por época |
| --- | --- | --- |
| GD | $B = N$ (todo o treino, $g = \nabla J$ exato) | $1$ |
| Mini-batch | $1 < B < N$ | $\lceil N/B \rceil$ |
| SGD | $B = 1$ | $N$ |

Em cada época as linhas são baralhadas com a semente indicada e divididas em lotes consecutivos. A inicialização é $\theta_0 = 0$, $\theta_0 \sim \mathcal{N}(0;\, 0{,}01^2)$ ou $\theta_0 \sim \mathcal{N}(0;\, 100^2)$ por componente.

**Equação do erro do GD.** Com $e_k = \theta_k - \theta^*$ e $\nabla J(\theta_k) = H e_k$ (A6):

$$e_{k+1} = \theta_k - \eta\, H e_k - \theta^* = (I - \eta H)\, e_k$$

Escrevendo $H = V\Lambda V^\top$ (teorema espectral, $V$ ortogonal) e $c_k = V^\top e_k$, cada componente evolui de forma independente:

$$\boxed{c_{k+1,\,j} = (1 - \eta\lambda_j)\, c_{k,\,j}} \qquad\Longrightarrow\qquad c_{k,\,j} = (1 - \eta\lambda_j)^k\, c_{0,\,j}$$

O erro diminui em todas as direções se $\lvert 1 - \eta\lambda_j\rvert < 1$ para todo $j$, ou seja, $0 < \eta\lambda_j < 2$. A condição mais exigente é a do maior valor próprio:

$$\boxed{0 < \eta < \frac{2}{\lambda_{\max}}}$$

Com $\eta = 1/\lambda_{\max}$, a direção mais lenta encolhe por $1 - \lambda_{\min}/\lambda_{\max} = 1 - 1/\kappa$ em cada passo, e é por isso que o número de condição controla a velocidade.

**Cortes de J no ponto de partida θ = 0.**

Cada gráfico mostra a variação de J quando muda um só parâmetro e os outros quatro ficam em 0. Nos dados padronizados, cada corte é uma parábola de curvatura 1. A inclinação da tangente em 0 é a componente correspondente de `gradiente_J`. Em b vale −454,41, em w_AT 16,24 e em w_V 14,91. Em w_AP vale −8,73 e em w_RH −6,66. O gradiente descendente anda no sentido contrário: sobe b, w_AP e w_RH e desce w_AT e w_V.

A componente de b é cerca de 28 vezes a maior das outras. O corte de b é mais de 700 vezes mais profundo (cerca de −103 000 contra no máximo −132). O primeiro passo altera, por isso, sobretudo o termo independente.

O mínimo do corte de b, 454,41, coincide com o b de θ\*, porque a coluna de 1s é perpendicular às colunas padronizadas. Nos pesos isso não acontece. Os mínimos dos cortes são −16,24, −14,91, 8,73 e 6,66. Em θ\*, os mesmos pesos valem −14,86, −2,94, 0,29 e −2,31, e no RH até o sinal muda. A diferença vem das correlações entre variáveis, sobretudo AT e V (0,84). Por isso, ajustar cada parâmetro uma vez a partir de θ = 0 não chega a θ\*. O gradiente descendente atualiza os cinco em conjunto e repete o passo até convergir.

**Primeiro teste do gradiente descendente (lote completo).**

Com θ₀ = 0, η = 0,5 e 200 épocas nos dados padronizados, o GD chega a ‖θ − θ\*‖ = 2,9 × 10⁻⁴. J desce de 103 389,71 para 10,278832, a cerca de 4 × 10⁻⁹ do mínimo calculado na A6. As diferenças que restam estão na quarta casa decimal de w_AT, w_V e w_RH.

Em cada época, a componente do erro em cada direção própria é multiplicada por 1 − ηλ. Na direção de b, com λ = 1, o fator é 0,5. O erro inicial de 454 fica abaixo de 10⁻⁹ ao fim de cerca de 40 épocas. Na direção de λmax = 2,4354, o fator é −0,22. Essa componente troca de sinal em cada época, mas encolhe, porque η = 0,5 está abaixo do limite 2/λmax ≈ 0,82. Como todos os fatores têm valor absoluto menor que 1, J desce em todas as épocas.

A direção mais lenta é a de λmin = 0,1021, ligada sobretudo ao par AT e V, com fator 0,949. Ao fim de 200 épocas resta cerca de 3 × 10⁻⁵ do erro inicial nessa direção. É daí que vêm as diferenças na quarta casa decimal.

**Teste da função de treino com mini-batches.**

Este teste valida a implementação. A comparação entre algoritmos, com η ajustado a cada B e cinco sementes, é feita na Parte B.

Com θ₀ = 0, η = 0,01, 20 épocas e a semente 0, a mesma função correu com três valores de B. B = 6698 é o GD, B = 32 o mini-batch e B = 1 o SGD, o que dá 20, 4200 e 133 960 atualizações.

O GD fica a ‖θ − θ\*‖ = 371,9 e J = 69 135. Cada passo reduz o erro em 1 %, e 454,7 × 0,99²⁰ ≈ 371,9: 20 passos deste tamanho ficam longe de θ\*. O mini-batch chega a ‖θ − θ\*‖ = 0,137 e J = 10,2845, a 0,006 do mínimo de 10,2788.

O SGD faz 32 vezes mais atualizações do que o mini-batch e termina mais longe, a 1,167 de θ\* e com J = 11,0970. Ao fim de uma época já estava a 1,15, e as 19 seguintes não o aproximaram. Com η fixo, o gradiente de cada linha isolada desvia θ em direções diferentes, e o método oscila à volta do mínimo. O SGD foi também o mais lento (mais de 20 vezes o tempo do mini-batch), porque o ciclo em Python corre uma vez por linha.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 4; Aggarwal [[1]](#referências), secções 4.2.1.2 (convergência do gradiente descendente), 4.5.2 e 4.7.2 (gradiente descendente estocástico).

### Critérios de paragem e métricas

Definimos pelo menos 2 critérios de paragem, além do máximo de épocas. Escrevemos também uma função para MSE, RMSE, R² e ‖θ − θ\*‖.

**Critérios implementados.** No fim de cada época $k$, o treino para quando se cumpre o primeiro de:

$$\left\lvert J(\theta_k) - J(\theta_{k-1}) \right\rvert < \varepsilon_J, \qquad \left\lVert \nabla J(\theta_k) \right\rVert_2 < \varepsilon_g, \qquad k = k_{\max}$$

com $\varepsilon_J = 10^{-6}$ e $\varepsilon_g = 10^{-3}$. Num passo de GD, a expansão de Taylor dá $J(\theta_k) - J(\theta_{k+1}) \approx \eta\,\lVert\nabla J(\theta_k)\rVert^2$, o que liga os dois critérios.

**Limite da distância ao mínimo.** Com $d = \theta - \theta^*$, $c = V^\top d$ e $\lVert c\rVert = \lVert d\rVert$:

$$\lVert\nabla J(\theta)\rVert^2 = \lVert H d\rVert^2 = d^\top H^2 d = d^\top V\Lambda^2 V^\top d = \sum_k \lambda_k^2\, c_k^2 \;\ge\; \lambda_{\min}^2\,\lVert d\rVert^2 \qquad\Longrightarrow\qquad \boxed{\lVert\theta - \theta^*\rVert \le \frac{\lVert\nabla J(\theta)\rVert}{\lambda_{\min}}}$$

Nos dados padronizados, $1/\lambda_{\min} = 1/0{,}1021 \approx 9{,}8$: o critério $\lVert\nabla J\rVert < \varepsilon_g$ garante $\lVert\theta - \theta^*\rVert < 9{,}8\,\varepsilon_g$.

**Decaimento da taxa de aprendizagem.** Na época $k$, o passo é

$$\eta_k = \frac{\eta_0}{1 + \gamma k}$$

com $\gamma = 0$ (o valor por omissão) a dar o passo constante.

**Métricas.** Para um conjunto com $n$ observações, $\hat y = \tilde X\theta$ e $\bar y$ a média de $y$:

$$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}\left(y_i - \hat y_i\right)^2, \qquad \text{RMSE} = \sqrt{\text{MSE}}, \qquad R^2 = 1 - \frac{\sum_i\left(y_i - \hat y_i\right)^2}{\sum_i\left(y_i - \bar y\right)^2}, \qquad \left\lVert\theta - \theta^*\right\rVert_2$$

Como $J$ tem o fator $\frac{1}{2}$, no treino $\text{MSE} = 2J$: $J(\theta^*) = 10{,}2788$ dá $\text{MSE} = 20{,}558$ e $\text{RMSE} = \sqrt{20{,}558} = 4{,}534$ MW.

**Critérios de paragem.**

A função `treinar_mix_gd_c_criterios` termina o treino por uma de três razões, avaliadas no fim de cada época:

- O treino atinge o número máximo de épocas.
- A variação do custo fica abaixo de uma tolerância: |J(θₖ) − J(θₖ₋₁)| < ε_J.
- A norma do gradiente fica abaixo de outra tolerância: ‖∇J(θₖ)‖ < ε_g.

O critério do gradiente usa sempre o conjunto de treino completo. O gradiente de um lote pequeno tem ruído e não se anula em θ\*. Cada critério desliga-se com `None`, e a função devolve o motivo da paragem.

Os critérios foram testados com o mesmo treino repetido três vezes: GD (B = 6698), θ₀ = 0, η = 0,5 e um máximo de 1000 épocas. Com ε_J = 10⁻⁶, o treino parou na época 127, a ‖θ − θ\*‖ = 0,0132. Com ε_g = 10⁻³, parou na época 133, a ‖θ − θ\*‖ = 0,00962. Sem critérios, fez as 1000 épocas e terminou a menos de 10⁻⁶ de θ\*.

Os dois critérios estão ligados. Num passo de GD, J(θₖ) − J(θₖ₊₁) ≈ η‖∇J(θₖ)‖². Exigir ΔJ < 10⁻⁶ com η = 0,5 equivale então a exigir ‖∇J‖ ≲ 1,4 × 10⁻³. Este limite é um pouco menos exigente do que o critério do gradiente com 10⁻³.

Só o critério do gradiente limita diretamente a distância ao mínimo, pela desigualdade ‖θ − θ\*‖ ≤ ‖∇J(θ)‖/λmin da A6, com λmin = 0,1021. Com ε_g = 10⁻³, essa distância fica abaixo de cerca de 0,0098. A distância medida, 0,00962, ficou quase sobre o limite, porque o erro que resta está quase todo na direção de λmin.

A mesma relação mostra o risco do critério de J. Como ΔJ ≈ η‖∇J‖², com um passo pequeno o custo varia pouco de uma época para a outra, mesmo longe do mínimo. Com η = 10⁻⁴ e ε_J = 10⁻⁶, o treino deve parar quando ‖∇J‖ ≈ 0,1. Nesse ponto, a distância a θ\* pode chegar a cerca de 1. Com taxas pequenas, convém por isso usar os dois critérios em conjunto e dar mais peso ao do gradiente.

Escolhemos ε_g = 10⁻³ porque limita a distância a θ\* a cerca de um centésimo. Escolhemos ε_J = 10⁻⁶ porque, num custo próximo de 10, corresponde a uma variação de cerca de uma parte em dez milhões.

**Registos e decaimento da taxa de aprendizagem.**

No fim de cada época, a função regista também o tempo decorrido desde o início do treino. Quando recebe o conjunto de validação, regista ainda o custo J nesse conjunto. A função aceita um decaimento da taxa de aprendizagem, ηₖ = η₀/(1 + γk), em que k é o número da época e γ é o parâmetro `decaimento`. Com γ = 0, o valor por omissão, o passo é constante.

Repetimos os três testes com estes acrescentos e os valores por omissão. Os resultados foram os mesmos (127, 133 e 1000 épocas), por isso o registo e o decaimento não alteram o algoritmo quando não são usados.

Na Parte B, o tempo serve para comparar os algoritmos pelo tempo de execução, e o custo de validação para escolher os hiperparâmetros sem usar o teste. O decaimento destina-se a reduzir a oscilação do SGD à volta do mínimo. Com η constante, o SGD ficou a cerca de 1,17 de θ\* no teste da A7.

**Métricas de avaliação.**

A função `metricas` recebe um vetor θ e um conjunto de dados e devolve quatro valores:

- O erro quadrático médio, MSE = (1/N)Σ(ŷᵢ − yᵢ)².
- A sua raiz, RMSE, na unidade da PE (MW).
- O coeficiente de determinação, R² = 1 − Σ(ŷᵢ − yᵢ)²/Σ(yᵢ − ȳ)², que é a fração da variação da PE explicada pelo modelo.
- A distância ‖θ − θ\*‖ à solução de referência.

A função está separada da função de treino para se aplicar a qualquer conjunto. Aplica-se ao treino e à validação na escolha dos hiperparâmetros, e ao teste só na avaliação final.

Aplicada ao próprio θ\*, dá MSE = 20,558, RMSE = 4,534 MW e R² = 0,9298 no treino. Na validação dá MSE = 22,456, RMSE = 4,739 MW e R² = 0,9222. O MSE de treino é o dobro de J(θ\*) = 10,279, porque J tem o fator ½. Na validação, que não entrou no cálculo de θ\*, o RMSE sobe 0,2 MW e o R² desce 0,008. Com cinco parâmetros para 6698 observações de treino, uma diferença desta ordem não sugere sobreajustamento. Um RMSE de 4,7 MW é cerca de 1 % da PE média no treino, 454 MW.

Os valores de treino são o menor MSE e o maior R² que um modelo linear com estas quatro variáveis pode ter nesse conjunto. Servem de referência para o GD, o SGD e o mini-batch.

**Síntese da implementação (A7 e A8).**

Os três algoritmos estão numa só função, `treinar_mix_gd_c_criterios`. O tamanho do lote B define a variante: B = 1 é o SGD, B = N_treino = 6698 é o GD e os valores intermédios são o mini-batch. Em cada época, a função baralha as linhas de treino (parâmetro `embaralhar`, com a semente indicada) e divide-as em lotes de B linhas. Depois atualiza θ uma vez por lote com θ ← θ − η∇J, com o gradiente calculado só nas linhas do lote. O ponto de partida vem de `inicializar_theta`: θ₀ = 0, ou valores aleatórios normais de média 0 e desvio-padrão 0,01 ou 100.

No teste final, os dois critérios de paragem estavam ligados e θ₀ = 0. O GD (η = 0,5) parou pelo critério da variação de J na época 127, a 0,013 de θ\*. O mini-batch com B = 32 (η = 0,05) e o SGD (η = 0,005) chegaram ao máximo de épocas, 200 e 30. Terminaram a 0,196 e 0,529 de θ\*. Com η constante, o ruído dos lotes pequenos mantém θ a oscilar à volta do mínimo. Nem a variação de J nem a norma do gradiente descem até às tolerâncias.

O RMSE de validação dos três ficou entre 4,739 MW, igual ao de θ\*, e 4,770 MW. Com decaimento ηₖ = 0,005/(1 + 0,2k), o mesmo SGD terminou a 0,131 de θ\*, quatro vezes mais perto do que com η constante.

Nos dados brutos, com η = 0,01, o GD divergiu. J foi multiplicado por cerca de 1,07 × 10⁸ em cada época. Este fator coincide com (1 − ηλmax)² = 10 353² ≈ 1,07 × 10⁸.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secções 4.1 e 7; Aggarwal [[1]](#referências), secção 4.4.2 (decaimento da taxa de aprendizagem).

---
**Objetos usados na Parte B.**
A Parte B usa os conjuntos de dados brutos e padronizados, θ\*, a função de treino `treinar_mix_gd_c_criterios` e a função `metricas`.

### Taxa de aprendizagem (com e sem padronização)

Para cada variante, comparamos pelo menos 5 valores de η em várias ordens de grandeza, com dados padronizados e não padronizados. Identificamos um η pequeno, um adequado e um divergente. Depois relacionamos os resultados com os valores próprios da Hessiana e com o condicionamento de X̃ᵀX̃.

**Fundamentação.** B1 testa a recursão do erro deduzida na A7, $c_{k+1,\,j} = (1 - \eta\lambda_j)\,c_{k,\,j}$. Cada regime corresponde a um valor do fator $1 - \eta\lambda$ nos dados padronizados ($\lambda_{\min} = 0{,}1021$, $\lambda_{\max} = 2{,}4354$, $2/\lambda_{\max} = 0{,}821$):

| $\eta$ | $1 - \eta\lambda_{\min}$ | $1 - \eta\lambda_{\max}$ | Regime |
| --- | --- | --- | --- |
| $0{,}001$ | $0{,}9999$ | $0{,}9976$ | demasiado pequeno: o erro encolhe menos de 0,1 % por passo |
| $0{,}5$ | $0{,}9490$ | $-0{,}2177$ | adequado: $\lvert 1 - \eta\lambda\rvert < 1$ em todas as direções |
| $0{,}8$ | $0{,}9183$ | $-0{,}9483$ | ainda converge, a oscilar de sinal na direção de $\lambda_{\max}$ |
| $1{,}0$ | $0{,}8979$ | $-1{,}4354$ | diverge: $\lvert 1 - \eta\lambda_{\max}\rvert > 1$ e essa componente cresce |

As grelhas usadas foram $\eta \in \{0{,}001;\ 0{,}01;\ 0{,}1;\ 0{,}5;\ 0{,}8;\ 1{,}0\}$ no GD, $\{0{,}001;\ 0{,}01;\ 0{,}05;\ 0{,}1;\ 0{,}2\}$ no mini-batch ($B = 32$) e $\{0{,}0001;\ 0{,}001;\ 0{,}005;\ 0{,}01;\ 0{,}05\}$ no SGD; o mini-batch e o SGD correm cada $\eta$ com as 5 sementes. Nos dados brutos, a grelha é $\eta \in \{10^{-8};\ 10^{-7};\ 5 \times 10^{-7};\ 10^{-6};\ 2 \times 10^{-6}\}$ nas três variantes, com o último valor de propósito acima do limite. Aí, $\lambda_{\max} \approx 1{,}035 \times 10^{6}$ obriga a $\eta < 1{,}93 \times 10^{-6}$, e então a direção mais plana encolhe por passo um fator $1 - \eta\lambda_{\min} \approx 1 - 1{,}93 \times 10^{-6} \times 2{,}35 \times 10^{-5} \approx 1 - 4{,}5 \times 10^{-11}$, na prática 1.

**Conclusões da taxa de aprendizagem.**

A taxa adequada para o GD é 0,5. Nos dados padronizados, o GD segue o limite teórico η < 2/λmax ≈ 0,821. Com η = 0,8 converge e atinge θ\* (‖θ − θ\*‖ = 0 com quatro casas decimais). Com η = 1,0 diverge, e J passa de 10⁵ para 10⁹⁶. As taxas pequenas convergem devagar. Com η = 0,001, o RMSE de validação fica em 337 MW ao fim de 300 épocas; com η = 0,1 já chega a 4,74 MW.

O mini-batch (B = 32) e o SGD (B = 1) precisam de taxas menores. Com 5 sementes, o melhor mini-batch tem η = 0,01 (RMSE de validação 4,7404; ‖θ − θ\*‖ = 0,065 ± 0,025). O melhor SGD tem η = 0,001 (4,7431; ‖θ − θ\*‖ = 0,17 ± 0,07). Na grelha testada, as taxas maiores não divergem, mas aumentam a variação entre sementes: no SGD, o desvio do RMSE de validação passa de 0,0064 com η = 0,001 para 0,1121 com η = 0,05.

Sem padronização, λmax ≈ 1,0×10⁶, logo η < 1,9×10⁻⁶. A taxa η = 0,5, que converge nos dados padronizados, diverge nos brutos. Numa grelha de 10⁻⁸ a 2×10⁻⁶, as três variantes divergem com η = 2×10⁻⁶, acima do limite. Abaixo dele, nenhuma chega perto da solução. O melhor RMSE de validação é 15,0 MW no GD (η = 10⁻⁶), 6,62 MW no mini-batch (η = 10⁻⁶) e 6,30 MW no SGD (η = 5×10⁻⁷), contra 4,74 MW com padronização. Todas ficam a cerca de 469 de θ\*, quase o valor do termo independente b\* = 469,17. Com κ ≈ 4,4×10¹⁰, a taxa tem de ser tão pequena que b quase não sai de 0.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secções 5.3 e 6.1; Aggarwal [[1]](#referências), secções 4.2.1.2, 4.2.1.3 (divergência) e 4.5.5.

### Dimensão do mini-batch

Testamos B ∈ {1, 8, 32, 128, N_treino}. Para cada B, registamos as épocas, o número de atualizações, o tempo, o J final, o erro de validação e a variabilidade da trajetória.

**Fundamentação.** O gradiente de um lote é a média dos gradientes individuais, $\nabla J_i(\theta) = \tilde x_i\left(\tilde x_i^\top\theta - y_i\right)$:

$$g_{\mathcal{B}}(\theta) = \frac{1}{B}\sum_{i \in \mathcal{B}} \nabla J_i(\theta), \qquad \mathbb{E}\left[g_{\mathcal{B}}(\theta)\right] = \nabla J(\theta)$$

É um estimador sem enviesamento do gradiente completo, e a sua variância diminui à medida que $B$ aumenta (aproximadamente na proporção $1/B$, quando $B \ll N$). Com $E$ épocas, o número total de atualizações é

$$U = E \cdot \left\lceil \frac{N_{\text{treino}}}{B} \right\rceil$$

Com $E = 100$ e $N_{\text{treino}} = 6698$: $B = 1 \Rightarrow U = 669\,800$; $B = 8 \Rightarrow U = 83\,800$; $B = 32 \Rightarrow U = 21\,000$; $B = 128 \Rightarrow U = 5\,300$; $B = N \Rightarrow U = 100$. No GD o lote é sempre o treino inteiro, pelo que o embaralhamento não muda a soma e o resultado é igual para todas as sementes.

**Conclusões da dimensão do mini-batch.**

Todos os B usam a mesma taxa η = 0,01 e 100 épocas. Cada época tem ⌈N_treino/B⌉ atualizações. No total, o SGD faz 669 800, o mini-batch B = 32 faz 21 000 e o GD apenas 100.

Por época, os lotes pequenos descem muito mais depressa. O SGD chega a um RMSE de validação de 4,77 MW, e o GD, com só 100 passos, fica em 166 MW. Esta vantagem vem só de os lotes pequenos fazerem mais atualizações em cada época. Por atualização, as cinco curvas sobrepõem-se. Com η = 0,01, cada passo reduz J quase o mesmo, seja qual for B.

O mini-batch progride depressa por época e varia pouco entre sementes. Lotes maiores reduzem o ruído: o desvio-padrão do RMSE entre as 5 sementes desce de 0,021 (B = 1) para 0,0005 (B = 128). O GD (B = N) é determinista.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 6.2; Aggarwal [[1]](#referências), secção 4.5.2.

### Inicialização

Comparamos três pontos de partida: θ₀ = 0, aleatório pequeno e aleatório grande. Usamos os mesmos em todas as variantes e discutimos os resultados à luz da convexidade.

**Fundamentação.** As inicializações comparadas são

$$\theta_0 = 0, \qquad \theta_0 \sim \mathcal{N}\left(0;\ 0{,}01^2\, I\right), \qquad \theta_0 \sim \mathcal{N}\left(0;\ 100^2\, I\right)$$

iguais em GD, mini-batch e SGD (semente 0 para gerar $\theta_0$). Pela expansão exata da A6, $J(\theta^* + d) = J(\theta^*) + \frac{1}{2}d^\top H d$ com $H$ definida positiva: há um só mínimo global. No GD, $c_{k,\,j} = (1 - \eta\lambda_j)^k\, c_{0,\,j}$ tende para 0 qualquer que seja $c_0$; o ponto de partida só altera a constante inicial. Para levar o erro abaixo de uma tolerância $\varepsilon$ na direção mais lenta são precisas cerca de

$$k \approx \frac{\ln\left(\varepsilon / \lvert c_{0,\min}\rvert\right)}{\ln\left\lvert 1 - \eta\lambda_{\min}\right\rvert}$$

iterações, que crescem só com o logaritmo da distância inicial. Por isso a inicialização grande pede mais épocas, mas chega ao mesmo $\theta^*$.

**Conclusões da inicialização.**

As três inicializações (zeros, N(0; 0,01) e N(0; 100)) convergem para o mesmo mínimo. A A5 prevê isto para uma função estritamente convexa.

No GD, todas chegam a J = 10,28. A inicialização «grande» parte de um J ligeiramente mais baixo (102 088,07 contra 103 389,71). Precisa de mais épocas (157 contra 127), mas acaba no mesmo ponto.

No mini-batch e no SGD, ao fim de 60 e 40 épocas o ponto de partida já não se nota. Para cada semente, as três inicializações dão o mesmo θ final. Nas 5 sementes, ‖θ − θ\*‖ é 0,065 ± 0,025 no mini-batch e 0,41 ± 0,08 no SGD. O que faz variar o resultado é a ordem dos exemplos, e não o ponto de partida.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 6.3; Aggarwal [[1]](#referências), secções 4.3 e 4.4.4 (inicialização).

### Decaimento da taxa de aprendizagem

Comparamos η constante com pelo menos uma estratégia de decaimento.

**Fundamentação.** No mínimo, o gradiente completo é nulo, mas os gradientes individuais não:

$$\nabla J(\theta^*) = \frac{1}{N}\sum_{i=1}^{N}\nabla J_i(\theta^*) = 0, \qquad \nabla J_i(\theta^*) = \tilde x_i\, r_i^* \ne 0$$

Os resíduos $r_i^*$ só se cancelam na média. Mesmo em $\theta^*$, o SGD dá um passo $-\eta\,\nabla J_i(\theta^*) \ne 0$ e afasta-se, ficando a oscilar numa região de raio proporcional a $\eta$. O decaimento usado reduz esse raio ao longo do treino:

$$\eta_k = \frac{\eta_0}{1 + \gamma k}, \qquad \eta_0 = 0{,}01, \qquad \gamma \in \{0;\ 0{,}1;\ 0{,}5\}$$

Nas primeiras épocas $\eta_k \approx \eta_0$, pelo que a rapidez inicial não muda; mais tarde o passo encolhe e a oscilação diminui. Como $\sum_k \eta_k = \infty$ (série harmónica), o passo acumulado continua a permitir chegar ao mínimo.

**Conclusões do decaimento.**

Com η constante, o SGD estabiliza num patamar ruidoso acima do mínimo, a ‖θ − θ\*‖ = 0,62. O decaimento ηk = η0/(1 + γk) reduz os passos ao longo do treino e aproxima esse patamar do mínimo. Com γ = 0,1, a distância desce para 0,25; com γ = 0,5, desce para 0,085. J aproxima-se então de J(θ\*) ≈ 10,28.

A descida inicial é igual nos três casos, porque o η0 é o mesmo. A diferença está na fase final. Com decaimento, a trajetória oscila menos e varia menos entre sementes, e o RMSE de validação melhora de 4,80 para 4,74.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 6.4; Aggarwal [[1]](#referências), secção 4.4.2.

### Comparação experimental

Mostramos a evolução de J por época, por atualização e por tempo, e as métricas em treino, validação e teste. Usamos 5 sementes e reportamos a média, o desvio-padrão, o melhor e o pior.

Cada configuração vem da validação das secções anteriores. O GD usa η = 0,5, que converge na B1 abaixo do limite 2/λmax ≈ 0,82. O mini-batch usa η = 0,01, que tem o menor RMSE de validação na B1 (4,7404, contra 4,7494 com η = 0,05, média de 5 sementes). O SGD usa η = 0,01 com decaimento γ = 0,5, o melhor da B4 (4,7386, contra 4,7444 com γ = 0,1). O η = 0,01 do SGD não é o melhor η constante da B1 (0,001, com 4,7431), mas com decaimento γ = 0,5 chega a 4,7386 na B4. O mini-batch fica sem decaimento, porque a B4 só testou o decaimento no SGD e não há dados que o justifiquem no mini-batch.

**Configurações comparadas** (escolhidas na validação, em B1–B4):

| Variante | $B$ | $\eta$ | Decaimento $\gamma$ | Máximo de épocas |
| --- | --- | --- | --- | --- |
| GD | $N_{\text{treino}} = 6698$ | $0{,}5$ | — | 500 |
| Mini-batch | $32$ | $0{,}01$ | — | 150 |
| SGD | $1$ | $0{,}01$ | $0{,}5$ | 60 |

**As três escalas.** A mesma curva de $J$ pode ser lida em função de três unidades diferentes:

$$\text{épocas } E, \qquad \text{atualizações } U = E\left\lceil N/B \right\rceil, \qquad \text{tempo } t \approx U \cdot c(B)$$

em que $c(B)$ é o custo de uma atualização. Uma época de SGD faz $N$ atualizações e uma de GD faz uma só, por isso a ordenação das variantes muda consoante a unidade. Para as 5 sementes $s = 1, \dots, 5$ apresentam-se a média $\bar m = \frac{1}{5}\sum_s m_s$, o desvio-padrão $\sqrt{\frac{1}{5}\sum_s (m_s - \bar m)^2}$, o melhor $\min_s m_s$ e o pior $\max_s m_s$ de cada métrica $m$.

**Conclusões da comparação experimental.**

Com as configurações escolhidas, os três algoritmos chegam praticamente à mesma solução. O R² fica em ≈ 0,93 e o RMSE de teste em ≈ 4,48 MW, o valor da referência θ\* (4,48 MW). As distâncias a θ\* são pequenas (média de 5 sementes): GD 0,013, SGD 0,056 e mini-batch 0,088.

A leitura da convergência muda com a escala do eixo. Por época, o SGD e o mini-batch chegam ao mínimo em poucas épocas, e o GD precisa de mais. Por atualização, o GD é o mais eficiente: converge em 127 passos de gradiente exato, contra centenas de milhar do SGD. Por tempo, o GD é o mais rápido (centésimos de segundo). O SGD, com cerca de 400 mil atualizações, é o mais lento (mais de 100 vezes o tempo do GD).

Esta diferença vem do η: o GD usa 0,5 e os outros dois usam 0,01. Na descida, o mini-batch e o SGD têm curvas por atualização coincidentes, porque partem do mesmo η = 0,01 (o decaimento do SGD só reduz o passo a partir da segunda época), tal como na B2. Entre as 5 sementes, o GD é determinista. O SGD e o mini-batch variam pouco, com desvio de no máximo 0,0021 MW no RMSE de teste.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 7.

### Resultados obrigatórios

Apresentamos os 9 resultados obrigatórios do enunciado: boxplots entre sementes, observado e previsto no teste, resíduos, tabela-resumo, entre outros.

**Fundamentação.** No conjunto de teste, com $n = 1435$ observações, os resíduos e o seu resumo são

$$e_i = y_i - \hat y_i, \qquad \bar e = \frac{1}{n}\sum_{i=1}^{n} e_i, \qquad s_e = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(e_i - \bar e\right)^2}$$

Um modelo bem ajustado tem $\bar e \approx 0$, resíduos sem padrão em relação a $\hat y$ e pontos de $(y_i, \hat y_i)$ próximos da reta $\hat y = y$. Quando $\bar e \approx 0$, $s_e$ coincide praticamente com o RMSE de teste.

**Conclusões dos resultados finais.**

O modelo final é o GD, que converge para θ\*. No teste, tem RMSE de 4,48 MW e R² de 0,93. No gráfico de observado e previsto, os pontos ficam alinhados sobre a reta ŷ = y. Os resíduos no teste têm média ≈ 0 (0,006 MW) e desvio-padrão 4,48 MW. A distribuição é aproximadamente simétrica. No gráfico de resíduo contra previsão há uma ligeira curvatura: os resíduos são mais negativos nos extremos da previsão, abaixo de cerca de 435 MW e acima de cerca de 475 MW, do que no meio. A relação entre as variáveis e a PE não é exatamente linear, e este é um limite do modelo linear com estas quatro variáveis.

Na tabela-resumo, o GD, o mini-batch e o SGD ficam próximos da referência θ\* nos dados padronizados. Nos dados brutos, o GD com a maior taxa estável (η = 1×10⁻⁶) fica muito aquém: RMSE de teste 14,85 e R² 0,23.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 8.

### Integração e validação

O notebook corre do início ao fim num kernel limpo, sem alterações manuais e sem erros. Uma execução completa demora cerca de 220 s, com Python 3.9.6, NumPy 2.0.2, pandas 2.3.3 e matplotlib 3.9.4. As métricas, os valores de J e os θ finais repetem-se entre execuções e entre máquinas. Só mudam os tempos e os erros de arredondamento, da ordem de 10⁻¹⁴.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 9.

## Conclusão

O problema tem uma solução única. A Hessiana (1/N)X̃ᵀX̃ tem todos os valores próprios positivos, o menor igual a 0,1021, por isso J é estritamente convexa. A solução de referência θ\*, obtida por QR, tem RMSE de validação de 4,7388 MW. No GD, as três inicializações, incluindo a de amplitude 100, pararam a cerca de 0,013 de θ\*. No mini-batch e no SGD, deram o mesmo θ final para cada semente.

A padronização decide se o problema é resolúvel por gradiente. Com ela, κ = 23,84 e o GD converge para qualquer η abaixo de 0,82. Sem ela, κ ≈ 4,4×10¹⁰ e o limite desce para 1,9×10⁻⁶. Nos dados brutos, nenhuma das três variantes chegou perto de θ\*: o melhor RMSE de validação foi 6,30 MW, no SGD, contra 4,74 MW com padronização.

A taxa de aprendizagem tem de baixar quando o lote diminui. A taxa adequada foi 0,5 no GD, que chega a θ\* em 300 épocas. No mini-batch e no SGD, o menor RMSE de validação deu-se com 0,01 e 0,001. No SGD com η constante, θ fica a oscilar à volta do mínimo. O decaimento γ = 0,5 reduziu a distância a θ\* de 0,62 para 0,085 e o desvio de J entre sementes de 0,19 para 0,003.

A comparação entre algoritmos depende da escala do eixo. Por época, os lotes pequenos ganham: ao fim de 100 épocas com η = 0,01, o SGD tem RMSE de validação de 4,77 MW e o GD ainda está em 166 MW. Por atualização, com o mesmo η, as curvas coincidem na descida, e a vantagem por época vem só do número de atualizações. Por tempo, o GD ganha porque faz muito menos atualizações: 127 contra 401 880 do SGD na B5. Como cada atualização é vetorizada, uma atualização do GD custa só cerca de 21 vezes mais do que uma do SGD, apesar de usar 6698 vezes mais exemplos. Lotes maiores dão resultados mais estáveis: o desvio do RMSE de validação entre sementes desce de 0,0205 com B = 1 para 0,0005 com B = 128.

Com as configurações escolhidas na validação, os três algoritmos generalizam da mesma forma. O RMSE de teste fica em 4,48 MW e o R² em 0,93 nos três, iguais aos da referência. O RMSE de treino (4,53 MW) e o de validação (4,74 MW) estão próximos do de teste, sem sinais de sobreajuste num modelo de 5 parâmetros. As distâncias médias a θ\* são 0,013 no GD, 0,056 no SGD e 0,088 no mini-batch. Os resíduos no teste mostram uma ligeira curvatura em relação à previsão: a relação não é exatamente linear, um limite do modelo com estas quatro variáveis. O SGD demora mais de 100 vezes o tempo do GD e o mini-batch mais de 10 vezes.

Neste problema, com 6698 exemplos e 5 parâmetros, o GD com dados padronizados é a melhor escolha: é determinista, o mais rápido e o que fica mais perto de θ\*. A vantagem do SGD e do mini-batch, mais progresso por época, só compensaria com conjuntos de dados muito maiores, onde uma passagem completa pelos dados é cara.

## Plano de Trabalho

| Aluno | Responsabilidade |
| :---: | --- |
| Artur | Preparo de dataset, Análise exploratória, Divisão dos dados |
| Artur | Padronização dos dados, Histograma |
| Artur | Fundamentação teórica ,  Solução de referência |
| Artur | Implementação de GD, SGD e mini-batch |
| Artur | Critérios de paragem e métricas |
| Luan | Taxa de aprendizagem, Dimensão do mini-batch e Inicialização |
| Luan | Decaimento da taxa de aprendizagem e Comparação experimental |
| Artur e Luan | Analise de Resultados e Integração e validação |
| Artur e Luan | Conclusões e Desenvolvimento Slide |

## Referências

1. **Aggarwal, C. C.** (2020). *Linear Algebra and Optimization for Machine Learning*. Springer. Livro de referência da unidade curricular, usado sobretudo nos capítulos de álgebra linear, valores próprios e otimização.
2. **Bishop, C. M.** (2006). *Pattern Recognition and Machine Learning*. Springer. Capítulo 3, sobre modelos de regressão linear.
3. [Silva, L.](https://www.isel.pt/docentes/luis-manuel-ferreira-da-silva) (2026). *Métodos Matemáticos em Inteligência Artificial*: slides das aulas. ISEL, Departamento de Matemática.
4. [Silva, L.](https://www.isel.pt/docentes/luis-manuel-ferreira-da-silva) (2026). *Fichas de exercícios de Métodos Matemáticos em Inteligência Artificial*. ISEL, Departamento de Matemática.
5. **Tüfekci, P. e Kaya, H.** (2014). *Combined Cycle Power Plant* [conjunto de dados]. UCI Machine Learning Repository. Disponível em <https://doi.org/10.24432/C5002N>.
6. **Tüfekci, P.** (2014). Prediction of full load electrical power output of a base load operated combined cycle power plant using machine learning methods. *International Journal of Electrical Power & Energy Systems*, 60, 126-140.
