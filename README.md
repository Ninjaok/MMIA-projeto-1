# MMIA - Métodos Matemáticos em Inteligência Artificial

<p align="center">
  <img src="documents/logo/ISEL.png" alt="Logótipo do ISEL" width="100%">
</p>

---

**Instituição:** [Instituto Politécnico de Lisboa](https://www.ipl.pt/)  
**Escola:** [ISEL - Instituto Superior de Engenharia de Lisboa](https://www.isel.pt/)  
**Repositório:** [MMIA-projeto-1](https://github.com/Ninjaok/MMIA-projeto-1)  
**Curso:** [Mestrado em Matemática Aplicada para a Indústria](https://www.isel.pt/curso/mestrado/mestrado-em-matematica-aplicada-para-industria)  
**Unidade Curricular:** [MMIA - Métodos Matemáticos em Inteligência Artificial](https://www.isel.pt/mmai/metodos-matematicos-em-inteligencia-artificial)  
**Semestre:** 2026/2027 - 1.º ano, 1.º semestre

## Índice

1. [Elementos da Equipa](#elementos-da-equipa)
2. [Palavras-Chave](#palavras-chave)
3. [Descrição](#descrição)
4. [Objetivo](#objetivo)
5. [Como Executar o Projeto](#como-executar-o-projeto)
   - [Windows](#windows)
   - [Linux / macOS](#linux--macos)
6. [Solução](#solução)
   - **Dados**
     - [Preparação do dataset](#preparação-do-dataset)
     - [Análise exploratória](#análise-exploratória): [Histogramas](#histogramas) · [Correlação com a PE](#correlação-com-a-pe) · [Correlação entre explicativas](#correlação-entre-as-variáveis-explicativas)
     - [Divisão treino / validação / teste](#divisão-treino--validação--teste)
     - [Padronização e matriz X̃](#padronização-e-matriz-x̃)
   - **Fundamentação matemática**
     - [Gradiente, Hessiana e convexidade](#fundamentação-teórica)
     - [Solução de referência θ\*](#solução-de-referência-θ)
   - **Implementação**
     - [Implementação de GD, SGD e mini-batch](#implementação-de-gd-sgd-e-mini-batch)
     - [Critérios de paragem e métricas](#critérios-de-paragem-e-métricas)
   - **Experiências e resultados**
     - [Taxa de aprendizagem](#taxa-de-aprendizagem-com-e-sem-padronização)
     - [Dimensão do mini-batch](#dimensão-do-mini-batch)
     - [Inicialização](#inicialização)
     - [Decaimento da taxa de aprendizagem](#decaimento-da-taxa-de-aprendizagem)
     - [Comparação experimental](#comparação-experimental)
     - [Resultados obrigatórios](#resultados-obrigatórios)
7. [Plano de Trabalho](#plano-de-trabalho)
8. [Conclusão](#conclusão)
9. [Referências](#referências)

## Elementos da Equipa

- [Luan Ribeiro](https://github.com/Ninjaok) - 54993
- [Artur Albuquerque](https://github.com/Artur-Albuquerque) - 55793

## Palavras-Chave

Gradient Descent (GD); Stochastic Gradient Descent (SGD); Mini-batch Gradient Descent; Linear Regression; Convex Optimization; Data Preprocessing; Model Evaluation; Python; NumPy; Pandas; Matplotlib.

## Descrição

O projeto de [MMIA-projeto-1](https://github.com/Ninjaok/MMIA-projeto-1)  tem como objetivo apresentar a implementação de métodos matemáticos de raiz, a exploração sistemática de hiperparâmetros, o processamento e a análise de bases de dados, bem como a avaliação crítica dos resultados obtidos. Pretende-se, assim, demonstrar competências em otimização numérica e análise de dados, aplicando conhecimentos matemáticos e computacionais na formulação de problemas de regressão como problemas de otimização.

## Como Executar o Projeto

O projeto corre localmente, sem Google Colab nem Jupyter. Todo o código, com as anotações e conclusões do trabalho em comentários, está em [`projeto_gd_ccpp.py`](projeto_gd_ccpp.py).

**Requisitos:** Python 3.9 ou superior, com `numpy`, `pandas` e `matplotlib` (ver [`requirements.txt`](requirements.txt)).

### Windows

```powershell
git clone https://github.com/Ninjaok/MMIA-projeto-1.git
cd MMIA-projeto-1

python3 -m venv .venv
source .venv/bin/activate          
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

### Preparação do dataset

A primeira etapa consiste no carregamento do dataset CCPP e na validação da sua estrutura, confirmando a existência de **N = 9568 observações** e verificando a presença de eventuais valores em falta.

Os dados foram carregados a partir do ficheiro `Folds5x2_pp.xlsx`, utilizando a primeira folha. De acordo com o README do dataset, as cinco folhas contêm as mesmas observações, organizadas por ordens diferentes, pelo que a utilização de apenas uma delas é suficiente. O conjunto de dados apresenta 9568 linhas e 5 colunas (AT, V, AP, RH e PE), conforme indicado no [enunciado](documents/enunciado-trabalho-computacional.pdf). Após a verificação, confirmou-se que não existem valores em falta em nenhuma das colunas.

Durante a análise inicial, foram também identificadas observações duplicadas, correspondentes a **0,43% do conjunto de dados**. Estas observações são cópias exatas de outras linhas nas cinco variáveis, não tendo sido identificados casos em que os mesmos valores de AT, V, AP e RH correspondam a diferentes valores de PE. Optou-se por manter as duplicadas, uma vez que o [enunciado](documents/enunciado-trabalho-computacional.pdf) estabelece um total de N = 9568 observações e a sua remoção provocaria alterações inferiores a **0,03% nas médias e nos desvios-padrão**.

### Análise exploratória

A análise exploratória permitiu identificar diferenças significativas nas escalas das quatro variáveis explicativas. Em particular, a média da pressão atmosférica (AP), de 1013,2591 mbar, é aproximadamente 51,56 vezes superior à média da temperatura ambiente (AT), de 19,6512 °C.

Verificou-se também que a variável AP apresenta uma dispersão relativa bastante reduzida face à sua média. O seu desvio-padrão é de 5,9388, correspondendo a uma razão desvio-padrão/média de 0,0059, enquanto nas restantes variáveis explicativas esta razão assume valores entre 0,1992 e 0,3792.

Esta diferença de escala pode provocar dificuldades na otimização, nomeadamente na distinção entre o termo independente e o peso associado à variável AP. Sem padronização, os valores desta variável são relativamente elevados e apresentam pouca dispersão, podendo dificultar a convergência do método do gradiente descendente e a escolha de uma taxa de aprendizagem adequada. Por este motivo, será aplicada a padronização das variáveis na A4, antes da implementação dos métodos de otimização.

Relativamente à variável RH (humidade relativa), verificou-se que esta atinge um valor máximo de 100,16%, existindo **55 observações acima dos 100%**. Embora valores superiores a 100% não sejam fisicamente expectáveis no contexto habitual da humidade relativa, o dataset não apresenta informação que permita determinar a origem destas observações. Estas poderão estar associadas a imprecisões de medição ou ruído do sensor, pelo que serão consideradas na análise sem assumir uma causa específica.

### Histogramas

O AT e a PE têm dois picos. No AT, o pico maior está perto de 25 °C e o menor perto de 14 °C. Na PE, o pico maior está perto de 440 MW e o segundo perto de 465 MW. A média e a mediana calculadas no `describe()` não mostram esta forma.

Os picos principais do AT e da PE ficam em lados opostos da escala: a temperatura concentra-se nos valores altos e a energia nos valores baixos. Isto é coerente com a correlação negativa entre as duas variáveis (−0,9481).

O V tem um pico estreito perto de 41 cm Hg e uma zona larga entre 60 e 72 cm Hg. Há 13 observações entre 25,36 e 27,2 cm Hg, separadas das restantes, que começam acima de 32,8 cm Hg.

O AP tem um único pico, perto de 1013 mbar, e é a variável com a forma mais simétrica.

O RH concentra-se entre 60 % e 90 %, com uma cauda à esquerda que desce até 25,56 %. À direita, os valores terminam perto de 100 %, o limite físico da humidade relativa.

A regressão linear não exige que as variáveis tenham distribuição normal, por isso estas formas não impedem o ajuste do modelo.

### Correlação com a PE

| Variável | Correlação com PE | Classificação |
| --- | --- | --- |
| AT | −0,9481 | forte negativa |
| V | −0,8698 | forte negativa |
| AP | 0,5184 | moderada positiva |
| RH | 0,3898 | moderada positiva |

O AT é a variável com a relação linear mais forte com a energia produzida: quando a temperatura sobe, a PE tende a descer. O V tem uma relação do mesmo sentido, um pouco mais fraca. O AP e o RH têm relações positivas e moderadas. A classificação usa os limites |r| ≥ 0,7 (forte) e 0,3 ≤ |r| < 0,7 (moderada), escolhidos por nós como convenção.

### Correlação entre as variáveis explicativas

O par AT e V tem uma correlação de 0,8441: as duas variáveis tendem a subir e a descer juntas. Os pares AT e RH (−0,5425), AT e AP (−0,5075), V e AP (−0,4135) e V e RH (−0,3122) têm correlações moderadas. O AP e o RH praticamente não têm relação linear (0,0996).

Como o AT e o V transportam informação parecida, o algoritmo tem mais dificuldade em decidir que parte do efeito pertence a cada peso. As quatro variáveis mantêm-se no modelo, porque o [enunciado](documents/enunciado-trabalho-computacional.pdf) define o modelo com AT, V, AP e RH.

A correlação mede apenas relações lineares. Um valor perto de zero, como o do AP com o RH, indica ausência de relação linear e não ausência de qualquer relação.

### Divisão treino / validação / teste

**Tarefa:** dividir aleatoriamente em 70 / 15 / 15 %, de forma reprodutível. *(§5.2)*

### Conclusões da divisão dos dados

As 9568 observações foram divididas aleatoriamente em treino (6698, 70 %), validação (1435, 15 %) e teste (1435, 15 %), com a semente 42 em `np.random.default_rng`, o que torna a divisão reprodutível. O tamanho do teste foi calculado por subtração, para que os três conjuntos somem sempre o total.

Os conjuntos não partilham linhas e, em cada um, X e y correspondem às mesmas observações. O treino é usado para ajustar os pesos, a validação para escolher os hiperparâmetros e o teste só na avaliação final.

### Padronização e matriz X̃

**Tarefa:** padronizar as 4 variáveis explicativas com μ e σ do treino (sem padronizar o termo independente) e construir X̃ nas versões bruta e padronizada. *(§2, §5.3)*

### Conclusões da padronização e da matriz X̃

Padronizámos as variáveis explicativas por causa das diferenças de escala encontradas na A2. A média do AP é 51,56 vezes maior do que a do AT. O desvio-padrão do AP é pequeno em relação à sua média, por isso a coluna do AP fica quase proporcional à coluna de 1s de X̃. Com variáveis em escalas tão diferentes, um tamanho de passo adequado para um peso pode ser demasiado grande para outro, e o gradiente descendente pode oscilar e convergir devagar. O efeito no condicionamento de X̃ᵀX̃ será quantificado na A6.

Cada valor foi transformado com a fórmula (x − μ) / σ, que subtrai a média da variável e divide pelo seu desvio-padrão. Um valor padronizado indica a quantos desvios-padrão a observação está da média: um valor positivo fica acima da média e um negativo fica abaixo. Por exemplo, a primeira observação do treino tem AT = 13,70 °C, que passa a −0,7966 depois da padronização.

Em notação matemática, para cada variável explicativa $j = 1, \dots, 4$, com os $N$ exemplos de treino:

$$\mu_j = \frac{1}{N}\sum_{i=1}^{N} x_{ij}, \qquad \sigma_j = \sqrt{\frac{1}{N}\sum_{i=1}^{N}\left(x_{ij} - \mu_j\right)^2}, \qquad x_{ij}^{\text{pad}} = \frac{x_{ij} - \mu_j}{\sigma_j}$$

A matriz de dados aumentada e o vetor de parâmetros são

$$\tilde X = \begin{bmatrix} 1 & AT_1 & V_1 & AP_1 & RH_1 \\ \vdots & \vdots & \vdots & \vdots & \vdots \\ 1 & AT_N & V_N & AP_N & RH_N \end{bmatrix} \in \mathbb{R}^{N \times 5}, \qquad \theta = \begin{bmatrix} b \\ w_1 \\ w_2 \\ w_3 \\ w_4 \end{bmatrix} \in \mathbb{R}^{5}$$

e a linha $i$ de $\tilde X\theta$ é a previsão $\hat y_i = b + w_1 AT_i + w_2 V_i + w_3 AP_i + w_4 RH_i$.

A média e o desvio-padrão de AT, V, AP e RH foram calculados só no treino, com o desvio-padrão a dividir por n (`ddof=0`). Depois de padronizado, o treino tem média 0 e desvio-padrão 1 em todas as variáveis. A validação e o teste foram padronizados com os mesmos valores do treino, e as suas médias ficaram entre −0,0412 e 0,0536.

A coluna de 1s do termo independente foi acrescentada depois da padronização, por isso não foi padronizada, como exige o [enunciado](documents/enunciado-trabalho-computacional.pdf) (secção 5.3). Obtivemos seis matrizes X̃ de 5 colunas (1, AT, V, AP, RH): treino, validação e teste, cada uma na versão bruta e na padronizada. A resposta PE não foi padronizada e mantém-se em MW.

### Fundamentação teórica

**Tarefa:** *(§3.1)*

1. ∇_w J(w,b) e ∂J/∂b
2. ∇J(θ) na forma matricial
3. Hessiana ∇²J(θ)
4. Convexidade; condições para convexidade estrita e unicidade do minimizador
5. Consequências da convexidade (mínimos locais vs globais)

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

**3.1.5 Consequências da convexidade**

Uma função convexa e diferenciável nunca fica abaixo dos seus hiperplanos tangentes:

$$J(\theta) \ge J(\theta_0) + \nabla J(\theta_0)^\top (\theta - \theta_0) \quad \text{para quaisquer } \theta, \theta_0.$$

Se num ponto $\theta_0$ o gradiente é nulo, $\nabla J(\theta_0) = 0$, o segundo termo desaparece e fica $J(\theta) \ge J(\theta_0)$ para todo o $\theta$. Ou seja, $\theta_0$ é um mínimo global. Como J é convexa (alínea 4), qualquer ponto onde o gradiente se anula, e portanto qualquer mínimo local, é também um mínimo global.

Quando $\tilde X$ tem as 5 colunas linearmente independentes, J é estritamente convexa e o minimizador é único (alínea 4). Esse minimizador é a solução de referência $\theta^*$ calculada na secção 3.2.

Para o gradiente descendente, isto tem três consequências:

1. O algoritmo não pode ficar preso num mínimo local que não seja o global, porque esses mínimos não existem.
2. Como o minimizador é único, todas as inicializações levam ao mesmo $\theta^*$, se o algoritmo convergir. A inicialização só altera o número de iterações necessárias.
3. O gradiente só se anula em $\theta^*$, o que justifica usar $\|\nabla J(\theta)\|_2 < \varepsilon$ como critério de paragem. Um gradiente pequeno não garante, porém, que $\theta$ esteja perto de $\theta^*$. Como $\nabla J(\theta) = \nabla^2 J \, (\theta - \theta^*)$, temos $\|\theta - \theta^*\|_2 \le \|\nabla J(\theta)\|_2 / \lambda_{\min}$, onde $\lambda_{\min}$ é o menor valor próprio da Hessiana. Quando $\lambda_{\min}$ é muito pequeno, $\theta$ pode estar longe de $\theta^*$ mesmo com um gradiente pequeno.

### Solução de referência θ\*

**Tarefa:** calcular θ\* por QR ou pseudoinversa, sem inverter X̃ᵀX̃. *(§3.2)*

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

**Verificação da decomposição QR.** Para confirmar que a decomposição está correta, multiplicámos as duas matrizes obtidas e comparámos o produto Q·R com a matriz X̃ de treino padronizada (6698 × 5). O teste de igualdade exata (`np.array_equal`) falha, porque o computador arredonda os números nas últimas casas decimais. O teste com tolerância (`np.allclose`) passa. A maior diferença entre Q·R e X̃ é 9,28 × 10⁻¹⁴, muito abaixo da escala dos dados padronizados, que andam em geral entre −4 e 4. A decomposição reconstrói X̃ e pode ser usada para calcular θ\* sem inverter X̃ᵀX̃.

**Lado direito do sistema.** Com X̃ = QR, o problema de mínimos quadrados passa a ser Rθ = Qᵀy, porque as colunas de Q são ortonormais (QᵀQ = I). O vetor `Qt_y` tem 5 valores, um por coluna de Q, e cada um mede quanto de y está na direção dessa coluna. Estes valores ainda não são os parâmetros do modelo (b e os pesos de AT, V, AP e RH). Para os obter, resolve-se Rθ = Qᵀy na célula seguinte, e é o R que liga as colunas de Q às colunas originais de X̃.

**Cálculo e verificação de θ\*.** Como R é triangular superior, o sistema Rθ = Qᵀy resolve-se de baixo para cima com `np.linalg.solve`, sem inverter X̃ᵀX̃. Obtivemos θ\* = (454,408; −14,8587; −2,9385; 0,2864; −2,3104), pela ordem b, AT, V, AP e RH. Para confirmar o resultado, calculámos θ\* de novo com `np.linalg.lstsq`, que resolve os mínimos quadrados por outro método (SVD). Os dois vetores coincidem (`np.allclose` devolve `True`) e X̃ tem rank 5, ou seja, as cinco colunas são independentes e o mínimo é único. Este θ\* é a referência usada para medir até onde chegam o GD, o SGD e o mini-batch.

**Verificação do QR e de θ\*.** As três propriedades da decomposição confirmam-se: QᵀQ = I, R é triangular superior e Q·R reconstrói X̃ (os três testes com `np.allclose` devolvem `True`). Com os resíduos r = X̃θ\* − y, o gradiente ∇J(θ\*) = (1/N)·X̃ᵀr tem as cinco componentes entre 1,3 × 10⁻¹⁴ e 4,3 × 10⁻¹⁴ em valor absoluto, o que corresponde a zero à precisão do computador. θ\* é, por isso, um ponto crítico de J. Como a Hessiana (1/N)·X̃ᵀX̃ tem todos os valores próprios positivos (o menor é 0,1021) e X̃ tem rank 5, J é estritamente convexa e este ponto crítico é o seu único mínimo global.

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

**Valores próprios da Hessiana e número de condição.** A Hessiana de J é H = (1/N)·X̃ᵀX̃ e não depende de θ. Os seus valores próprios são as curvaturas de J nas cinco direções principais. Nos dados padronizados vão de 0,1021 a 2,4354, e o valor 1,0 corresponde à direção do intercepto, porque a centragem deixa as outras colunas perpendiculares à coluna de 1s. Nos dados brutos vão de 2,35 × 10⁻⁵ a 1,04 × 10⁶: a curvatura máxima vem sobretudo de AP, com valores perto de 1013 hPa, e a mínima da direção em que AP e a coluna de 1s quase se anulam. Em ambos os casos todos os valores próprios são positivos, por isso J tem um único mínimo. O número de condição κ = λmax/λmin é 23,84 com padronização e 4,41 × 10¹⁰ sem ela. Para o gradiente descendente convergir, o passo tem de cumprir η < 2/λmax, ou seja, η < 0,82 nos dados padronizados e η < 1,9 × 10⁻⁶ nos brutos. Com um passo tão pequeno, a direção de curvatura 2,35 × 10⁻⁵ quase não avança, o que antecipa a lentidão do método sem padronização.

**Visualização de J em ℝ³.** Os gráficos mostram um corte de J em que variam apenas b e w_AP; os outros três parâmetros ficam fixos no valor de θ\*. Sem padronização, a superfície é uma ravina e as curvas de nível são retas quase paralelas, com elipses tão alongadas que não chegam a fechar dentro da janela. O fundo da ravina segue a direção em que subir b em cerca de 1013 e descer w_AP em 1 deixa as previsões quase iguais, porque AP varia pouco em torno de 1013 hPa e a sua coluna é quase paralela à coluna de 1s. É a direção do valor próprio mínimo, 2,35 × 10⁻⁵. Na mesma janela, J chega a cerca de 180 000 com variações de ±0,3 em w_AP e de ±300 em b. Com padronização, a superfície é uma taça e as curvas de nível são círculos centrados em θ\*: neste corte as duas curvaturas valem 1, porque a coluna de 1s e a coluna de AP padronizada são perpendiculares e têm a mesma escala. O κ = 23,84 do modelo completo vem de outras direções, sobretudo do par AT e V (correlação 0,84), que este corte não mostra. Para o gradiente descendente, a diferença é direta: na taça o gradiente aponta para θ\*, na ravina aponta quase perpendicularmente ao fundo, e o método oscila entre as paredes e avança devagar ao longo do vale.

### Conclusões da solução de referência e do condicionamento

As verificações anteriores fixam θ\* = (454,408; −14,8587; −2,9385; 0,2864; −2,3104), pela ordem b, AT, V, AP e RH, como o único mínimo de J nos dados padronizados. No treino, J(θ\*) ≈ 10,28, o que corresponde a um MSE de 20,56 e a um RMSE de cerca de 4,53 MW. Nenhum algoritmo pode descer abaixo deste custo no treino, e a distância ‖θ − θ\*‖ passa a medir quanto falta a cada método da Parte B.

Os pesos padronizados dão a variação da PE por desvio-padrão de cada variável. O AT domina: cerca de −15 MW por desvio-padrão, contra menos de 3 MW em valor absoluto para as outras três. Em unidades originais, o mesmo efeito é −1,991 MW por °C. O termo independente é a média da PE no treino. O peso do RH é negativo apesar da correlação positiva com a PE (0,3898), porque mede o efeito do RH com AT, V e AP fixos.

Os valores próprios têm três consequências para a implementação. Primeiro, como ∇J(θ) = H(θ − θ\*), qualquer θ cumpre ‖θ − θ\*‖ ≤ ‖∇J(θ)‖/λmin ≈ 9,8·‖∇J(θ)‖ nos dados padronizados; parar quando a norma do gradiente for inferior a ε garante que θ está a menos de cerca de 10ε de θ\*. Segundo, o próprio θ\* tem gradiente da ordem de 10⁻¹⁴ (10⁻¹¹ nos dados brutos), pelo que tolerâncias abaixo desse nível não são atingíveis. Terceiro, com η = 1/λmax, o erro na direção mais plana diminui por um fator 1 − 1/κ em cada iteração: reduzi-lo um milhão de vezes exige cerca de 330 iterações nos dados padronizados (κ = 23,84) e cerca de 6 × 10¹¹ nos brutos (κ = 4,41 × 10¹⁰).

$$k = \frac{\ln\left(10^{-6}\right)}{\ln\left(1 - 1/\kappa\right)}: \qquad k_{\text{pad}} = \frac{-13{,}82}{\ln(1 - 1/23{,}84)} = \frac{-13{,}82}{-0{,}0429} \approx 322, \qquad k_{\text{bruto}} \approx 4{,}41 \times 10^{10} \times 13{,}82 \approx 6 \times 10^{11}$$

Daqui resulta a configuração da Parte B. As experiências com GD, SGD e mini-batch usam os dados padronizados, onde todos os passos da grelha do [enunciado](documents/enunciado-trabalho-computacional.pdf), de 10⁻⁵ a 10⁻¹, ficam abaixo do limite 2/λmax ≈ 0,82. Nos dados brutos, esses mesmos passos estão todos acima de 1,9 × 10⁻⁶ e o método diverge; a comparação pedida no [enunciado](documents/enunciado-trabalho-computacional.pdf) exige passos abaixo desse valor, e mesmo assim não se espera convergência num número de épocas razoável. O κ que resta nos dados padronizados vem sobretudo do par AT e V (correlação 0,84).

### Implementação de GD, SGD e mini-batch

**Tarefa:** implementar de raiz (NumPy, sem otimizadores prontos), com os parâmetros: taxa de aprendizagem, máximo de épocas, inicialização, dimensão do mini-batch, embaralhamento e semente. *(§4)*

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

**Cortes de J no ponto de partida θ = 0.** Cada gráfico mostra a variação de J quando se mexe num só parâmetro, com os outros quatro fixos em 0. Nos dados padronizados, cada corte é uma parábola de curvatura 1, e a inclinação da tangente em 0 é a componente correspondente de `gradiente_J`: −454,41 em b, 16,24 em w_AT, 14,91 em w_V, −8,73 em w_AP e −6,66 em w_RH. O gradiente descendente anda no sentido contrário à inclinação, por isso sobe b, w_AP e w_RH e desce w_AT e w_V. A componente de b é cerca de 28 vezes maior do que a maior das outras, e o corte de b é mais de 700 vezes mais profundo (cerca de −103 000 contra no máximo −132), pelo que o primeiro passo altera sobretudo o termo independente. O mínimo do corte de b, 454,41, coincide com o b de θ\*, porque a coluna de 1s é perpendicular às colunas padronizadas. Nos pesos isso não acontece: os mínimos dos cortes são −16,24, −14,91, 8,73 e 6,66, enquanto θ\* tem −14,86, −2,94, 0,29 e −2,31, e no RH até o sinal muda. A diferença vem das correlações entre variáveis, sobretudo AT e V (0,85). Por isso, acertar cada parâmetro uma única vez a partir de θ = 0 não chega a θ\*: o gradiente descendente atualiza os cinco em conjunto e repete o passo até convergir.

**Primeiro teste do gradiente descendente (lote completo).** Com θ₀ = 0, η = 0,5 e 200 épocas nos dados padronizados, o GD chega a ‖θ − θ\*‖ = 2,9 × 10⁻⁴, e J desce de 103 389,71 para 10,278832, a cerca de 4 × 10⁻⁹ do valor mínimo calculado no A6. As diferenças que restam aparecem na quarta casa decimal de w_AT, w_V e w_RH. Em cada época, a componente do erro em cada direção própria é multiplicada por 1 − ηλ. Na direção de b, com λ = 1, o fator é 0,5, e o erro inicial de 454 fica abaixo de 10⁻⁹ ao fim de cerca de 40 épocas. Na direção de λmax = 2,4354, o fator é −0,22: essa componente troca de sinal em cada época, mas encolhe, porque η = 0,5 está abaixo do limite 2/λmax ≈ 0,82. Como todos os fatores têm valor absoluto menor que 1, J desce em todas as épocas. A direção mais lenta é a de λmin = 0,1021, ligada sobretudo ao par AT e V, com fator 0,949; ao fim de 200 épocas ainda resta cerca de 3 × 10⁻⁵ do erro inicial nessa direção, e é daí que vêm as diferenças na quarta casa decimal.

**Teste da função de treino com mini-batches.** Com θ₀ = 0, η = 0,01, 20 épocas e a semente 0, a mesma função foi corrida com B = 6698 (GD), B = 32 (mini-batch) e B = 1 (SGD), o que dá 20, 4200 e 133 960 atualizações. O GD fica a ‖θ − θ\*‖ = 371,9 e J = 69 135: cada passo reduz o erro em 1 %, e 454,7 × 0,99²⁰ ≈ 371,9, pelo que 20 passos deste tamanho estão longe de chegar a θ\*. O mini-batch chega a ‖θ − θ\*‖ = 0,137 e J = 10,2845, a 0,006 do mínimo de 10,2788. O SGD faz 32 vezes mais atualizações do que o mini-batch e termina mais longe, a 1,167 de θ\* e com J = 11,0970. Ao fim de uma só época já estava a 1,15, e as 19 épocas seguintes não o aproximaram: com η fixo, o gradiente de cada linha isolada desvia θ em direções diferentes e o método oscila à volta do mínimo. O SGD também demorou 1,00 s, contra 0,09 s do mini-batch, porque o ciclo em Python corre uma vez por linha. Estes valores servem para validar a implementação; a comparação entre algoritmos, com η ajustado a cada B e cinco sementes, fica para a Parte B.

### Critérios de paragem e métricas

**Tarefa:** pelo menos 2 critérios de paragem, mais o máximo de épocas *(§4.1)*; função para MSE, RMSE, R² e ‖θ − θ\*‖ *(§7)*.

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

**Critérios de paragem.** A função `treinar_mix_gd_c_criterios` termina o treino por uma de três razões, avaliadas no fim de cada época: atingir o número máximo de épocas; a variação do custo ficar abaixo de uma tolerância, |J(θₖ) − J(θₖ₋₁)| < ε_J; ou a norma do gradiente ficar abaixo de outra, ‖∇J(θₖ)‖ < ε_g. O gradiente do segundo critério é calculado sempre com o conjunto de treino completo, porque o gradiente de um lote pequeno tem ruído e não se anula em θ\*. Cada critério pode ser desligado passando `None`, e a função devolve o motivo da paragem.

Os critérios foram testados repetindo o mesmo treino três vezes, com GD (B = 6698), θ₀ = 0, η = 0,5 e um máximo de 1000 épocas. Com ε_J = 10⁻⁶, o treino parou na época 127, a ‖θ − θ\*‖ = 0,0132. Com ε_g = 10⁻³, parou na época 133, a ‖θ − θ\*‖ = 0,00962. Sem critérios, fez as 1000 épocas e terminou a menos de 10⁻⁶ de θ\*. Os dois critérios estão ligados: num passo de GD, J(θₖ) − J(θₖ₊₁) ≈ η‖∇J(θₖ)‖², pelo que exigir ΔJ < 10⁻⁶ com η = 0,5 equivale a exigir ‖∇J‖ ≲ 1,4 × 10⁻³, um pouco menos exigente do que o critério do gradiente com 10⁻³. Só o critério do gradiente dá uma garantia direta sobre a distância ao mínimo, porque ‖θ − θ\*‖ ≤ ‖∇J(θ)‖/λmin, com λmin = 0,1021. Com ε_g = 10⁻³, essa distância fica abaixo de cerca de 0,0098; a distância medida, 0,00962, ficou praticamente sobre o limite, porque o erro que resta está quase todo na direção de λmin.

A mesma relação mostra o risco do critério de J. Como ΔJ ≈ η‖∇J‖², com um passo pequeno o custo varia pouco de uma época para a outra mesmo longe do mínimo. Com η = 10⁻⁴ e ε_J = 10⁻⁶, é de esperar que o treino pare quando ‖∇J‖ ≈ 0,1, a uma distância de θ\* que pode chegar a cerca de 1. Nas experiências com taxas pequenas convém, por isso, usar os dois critérios em conjunto e confiar sobretudo no do gradiente. Escolheu-se ε_g = 10⁻³ por garantir uma distância a θ\* da ordem de um centésimo, e ε_J = 10⁻⁶ por corresponder, num custo próximo de 10, a uma variação de cerca de uma parte em dez milhões.

**Registos e decaimento da taxa de aprendizagem.** A função regista também, no fim de cada época, o tempo decorrido desde o início do treino e, quando recebe o conjunto de validação, o custo J nesse conjunto. Aceita ainda um decaimento da taxa de aprendizagem, ηₖ = η₀/(1 + γk), em que k é o número da época e γ é o parâmetro `decaimento`; com γ = 0, o valor por omissão, o passo é constante. Repetidos os três testes com estes acrescentos e os valores por omissão, os resultados foram os mesmos (127, 133 e 1000 épocas), pelo que o registo e o decaimento não alteram o algoritmo quando não são usados. Estes elementos servem a Parte B: o tempo permite comparar os algoritmos em função do tempo de execução, o custo de validação permite escolher os hiperparâmetros sem usar o conjunto de teste, e o decaimento destina-se a reduzir a oscilação do SGD à volta do mínimo, que com η constante ficou a cerca de 1,17 de θ\* no teste da A7.

**Métricas de avaliação.** A função `metricas` recebe um vetor θ e um conjunto de dados e devolve quatro valores: o erro quadrático médio, MSE = (1/N)Σ(ŷᵢ − yᵢ)²; a sua raiz, RMSE, na mesma unidade da PE (MW); o coeficiente de determinação, R² = 1 − Σ(ŷᵢ − yᵢ)²/Σ(yᵢ − ȳ)², que indica a fração da variação da PE explicada pelo modelo; e a distância ‖θ − θ\*‖ à solução de referência. Está separada da função de treino para poder ser aplicada a qualquer conjunto: ao treino e à validação durante a escolha dos hiperparâmetros, e ao teste só na avaliação final. Aplicada ao próprio θ\*, dá MSE = 20,558, RMSE = 4,534 MW e R² = 0,9298 no treino, e MSE = 22,456, RMSE = 4,739 MW e R² = 0,9222 na validação. O MSE de treino é o dobro de J(θ\*) = 10,279, porque J tem o fator ½. Na validação, que não foi usada para estimar θ\*, o RMSE sobe 0,2 MW e o R² desce 0,008; com cinco parâmetros para 6698 observações de treino, uma diferença desta ordem não sugere sobreajustamento. Um RMSE de 4,7 MW corresponde a cerca de 1 % da PE média no treino, 454 MW. Os valores de treino são o menor MSE e o maior R² que um modelo linear com estas quatro variáveis pode ter nesse conjunto, e servem de referência para avaliar os resultados do GD, do SGD e do mini-batch.

**Conclusão da implementação (A7).** Os três algoritmos estão numa só função, `treinar_mix_gd_c_criterios`, em que o tamanho do lote B define a variante: B = 1 corresponde ao SGD, B = N_treino = 6698 ao GD e valores intermédios ao mini-batch. Em cada época, as linhas de treino são baralhadas (se `embaralhar=True`, com a semente indicada), divididas em lotes de B linhas, e θ é atualizado uma vez por lote com θ ← θ − η∇J, em que o gradiente é calculado só com as linhas do lote. A função aceita os parâmetros pedidos no [enunciado](documents/enunciado-trabalho-computacional.pdf) (taxa de aprendizagem, número máximo de épocas, inicialização, dimensão do mini-batch, embaralhamento e semente). O ponto de partida é gerado por `inicializar_theta`: θ₀ = 0, ou valores aleatórios normais de média 0 e desvio-padrão 0,01 ou 100.

No teste final, com θ₀ = 0 e os dois critérios de paragem ligados, o GD (η = 0,5) parou pelo critério da variação de J na época 127, a 0,013 de θ\*. O mini-batch com B = 32 (η = 0,05) e o SGD (η = 0,005) chegaram ao máximo de épocas (200 e 30), a 0,196 e 0,529 de θ\*: com η constante, o ruído dos lotes pequenos mantém θ a oscilar à volta do mínimo, e nem a variação de J nem a norma do gradiente descem até às tolerâncias. O RMSE de validação dos três ficou entre 4,739 MW, igual ao de θ\*, e 4,770 MW. Com decaimento ηₖ = 0,005/(1 + 0,2k), o mesmo SGD terminou a 0,131 de θ\*, quatro vezes mais perto do que com η constante. Nos dados brutos, com η = 0,01, o GD divergiu: J foi multiplicado por cerca de 1,07 × 10⁸ em cada época, o que coincide com (1 − ηλmax)² = 10 353² ≈ 1,07 × 10⁸, calculado a partir do maior valor próprio da Hessiana. A função de treino, a função `metricas` e a solução de referência θ\* ficam prontas para as experiências da Parte B.

### Taxa de aprendizagem (com e sem padronização)

**Tarefa:** para cada variante, comparar ≥ 5 valores de η em várias ordens de grandeza, com dados padronizados e não padronizados; identificar η pequeno / adequado / divergente; relacionar com os valores próprios da Hessiana e com o condicionamento de X̃ᵀX̃. *(§5.3, §6.1)*

**Fundamentação.** B1 testa a recursão do erro deduzida na A7, $c_{k+1,\,j} = (1 - \eta\lambda_j)\,c_{k,\,j}$. Cada regime corresponde a um valor do fator $1 - \eta\lambda$ nos dados padronizados ($\lambda_{\min} = 0{,}1021$, $\lambda_{\max} = 2{,}4354$, $2/\lambda_{\max} = 0{,}821$):

| $\eta$ | $1 - \eta\lambda_{\min}$ | $1 - \eta\lambda_{\max}$ | Regime |
| --- | --- | --- | --- |
| $0{,}001$ | $0{,}9999$ | $0{,}9976$ | demasiado pequeno: o erro encolhe menos de 0,1 % por passo |
| $0{,}5$ | $0{,}9490$ | $-0{,}2177$ | adequado: $\lvert 1 - \eta\lambda\rvert < 1$ em todas as direções |
| $0{,}8$ | $0{,}9183$ | $-0{,}9483$ | ainda converge, a oscilar de sinal na direção de $\lambda_{\max}$ |
| $1{,}0$ | $0{,}8979$ | $-1{,}4354$ | diverge: $\lvert 1 - \eta\lambda_{\max}\rvert > 1$ e essa componente cresce |

As grelhas usadas foram $\eta \in \{0{,}001;\ 0{,}01;\ 0{,}1;\ 0{,}5;\ 0{,}8;\ 1{,}0\}$ no GD, $\{0{,}001;\ 0{,}01;\ 0{,}05;\ 0{,}1;\ 0{,}2\}$ no mini-batch ($B = 32$) e $\{0{,}0001;\ 0{,}001;\ 0{,}005;\ 0{,}01;\ 0{,}05\}$ no SGD. Nos dados brutos, $\lambda_{\max} \approx 1{,}035 \times 10^{6}$ obriga a $\eta < 1{,}93 \times 10^{-6}$, e então a direção mais plana encolhe por passo um fator $1 - \eta\lambda_{\min} \approx 1 - 1{,}93 \times 10^{-6} \times 2{,}35 \times 10^{-5} \approx 1 - 4{,}5 \times 10^{-11}$, na prática 1.

**Conclusões da taxa de aprendizagem.**

Nos dados padronizados, o GD segue o limite teórico η < 2/λmax ≈ 0,821: com η = 0,8 converge e atinge θ\* (‖θ − θ\*‖ = 0); com η = 1,0 diverge (J passa de 10⁵ para 10⁹⁶). Taxas pequenas convergem devagar — η = 0,001 fica em RMSE de validação 337 ao fim de 300 épocas; η = 0,1 já chega a 4,74 MW. A taxa adequada para o GD é 0,5.

O mini-batch (B = 32) e o SGD (B = 1) usam taxas menores: o melhor mini-batch é η = 0,01 (‖θ − θ\*‖ = 0,07) e o melhor SGD é η = 0,001 (‖θ − θ\*‖ = 0,17). Taxas maiores aumentam o ruído da trajetória sem chegarem a divergir.

Sem padronização, a Hessiana tem λmax ≈ 1,0×10⁶, logo η < 1,9×10⁻⁶. A taxa η = 0,5 que converge nos dados padronizados explode nos brutos; a maior taxa estável (η = 1×10⁻⁶) quase não progride (RMSE de validação 15,0 contra 4,74), porque κ ≈ 4,4×10¹⁰. A padronização é indispensável para o gradiente descendente.

### Dimensão do mini-batch

**Tarefa:** B ∈ {1, 8, 32, 128, N_treino}; registar épocas, nº de atualizações, tempo, J final, erro de validação e variabilidade da trajetória. *(§6.2)*

**Fundamentação.** O gradiente de um lote é a média dos gradientes individuais, $\nabla J_i(\theta) = \tilde x_i\left(\tilde x_i^\top\theta - y_i\right)$:

$$g_{\mathcal{B}}(\theta) = \frac{1}{B}\sum_{i \in \mathcal{B}} \nabla J_i(\theta), \qquad \mathbb{E}\left[g_{\mathcal{B}}(\theta)\right] = \nabla J(\theta)$$

É um estimador sem enviesamento do gradiente completo, e a sua variância diminui à medida que $B$ aumenta (aproximadamente na proporção $1/B$, quando $B \ll N$). Com $E$ épocas, o número total de atualizações é

$$U = E \cdot \left\lceil \frac{N_{\text{treino}}}{B} \right\rceil$$

Com $E = 100$ e $N_{\text{treino}} = 6698$: $B = 1 \Rightarrow U = 669\,800$; $B = 8 \Rightarrow U = 83\,800$; $B = 32 \Rightarrow U = 21\,000$; $B = 128 \Rightarrow U = 5\,300$; $B = N \Rightarrow U = 100$. No GD o lote é sempre o treino inteiro, pelo que o embaralhamento não muda a soma e o resultado é igual para todas as sementes.

**Conclusões da dimensão do mini-batch.**

Com a mesma taxa η = 0,01 e 100 épocas, o número de atualizações por época é N_treino/B: o SGD faz 669 800 atualizações, o mini-batch B = 32 faz 21 000 e o GD apenas 100. Por época, os lotes pequenos descem muito mais depressa — o SGD chega a RMSE de validação 4,77 e o GD, com só 100 passos, fica em 166. Por atualização, porém, o GD é o mais eficiente, porque cada passo usa o gradiente exato de todo o treino.

Lotes maiores reduzem o ruído: o desvio-padrão do RMSE entre as 5 sementes cai de 0,021 (B = 1) para 0,0005 (B = 128), e o GD (B = N) é determinista (desvio nulo). O mini-batch junta as duas vantagens: progride depressa por época e varia pouco.

### Inicialização

**Tarefa:** θ₀ = 0, aleatória pequena e aleatória grande, as mesmas em todas as variantes; discutir à luz da convexidade. *(§6.3)*

**Fundamentação.** As inicializações comparadas são

$$\theta_0 = 0, \qquad \theta_0 \sim \mathcal{N}\left(0;\ 0{,}01^2\, I\right), \qquad \theta_0 \sim \mathcal{N}\left(0;\ 100^2\, I\right)$$

Pela expansão exata da A6, $J(\theta^* + d) = J(\theta^*) + \frac{1}{2}d^\top H d$ com $H$ definida positiva: há um só mínimo global. No GD, $c_{k,\,j} = (1 - \eta\lambda_j)^k\, c_{0,\,j}$ tende para 0 qualquer que seja $c_0$; o ponto de partida só altera a constante inicial. Para levar o erro abaixo de uma tolerância $\varepsilon$ na direção mais lenta são precisas cerca de

$$k \approx \frac{\ln\left(\varepsilon / \lvert c_{0,\min}\rvert\right)}{\ln\left\lvert 1 - \eta\lambda_{\min}\right\rvert}$$

iterações, que crescem só com o logaritmo da distância inicial. Por isso a inicialização grande pede mais épocas, mas chega ao mesmo $\theta^*$.

**Conclusões da inicialização.**

As três inicializações (zeros, N(0; 0,01) e N(0; 100)) convergem para o mesmo mínimo, como se espera de uma função convexa com mínimo único. No GD, todas chegam a J = 10,28; a inicialização "grande" parte de um J ligeiramente mais alto e precisa de mais épocas (157 contra 127), mas acaba no mesmo sítio. No SGD, ao fim de 40 épocas o ponto de partida já não se nota: as três dão exatamente o mesmo θ final (‖θ − θ\*‖ = 0,38). A convexidade garante que a inicialização muda o caminho, não o destino.

### Decaimento da taxa de aprendizagem

**Tarefa:** η constante vs pelo menos uma estratégia de decaimento. *(§6.4)*

**Fundamentação.** No mínimo, o gradiente completo é nulo, mas os gradientes individuais não:

$$\nabla J(\theta^*) = \frac{1}{N}\sum_{i=1}^{N}\nabla J_i(\theta^*) = 0, \qquad \nabla J_i(\theta^*) = \tilde x_i\, r_i^* \ne 0$$

Os resíduos $r_i^*$ só se cancelam na média. Mesmo em $\theta^*$, o SGD dá um passo $-\eta\,\nabla J_i(\theta^*) \ne 0$ e afasta-se, ficando a oscilar numa região de raio proporcional a $\eta$. O decaimento usado reduz esse raio ao longo do treino:

$$\eta_k = \frac{\eta_0}{1 + \gamma k}, \qquad \eta_0 = 0{,}01, \qquad \gamma \in \{0;\ 0{,}1;\ 0{,}5\}$$

Nas primeiras épocas $\eta_k \approx \eta_0$, pelo que a rapidez inicial não muda; mais tarde o passo encolhe e a oscilação diminui. Como $\sum_k \eta_k = \infty$ (série harmónica), o passo acumulado continua a permitir chegar ao mínimo.

**Conclusões do decaimento.**

Com η constante, o SGD estabiliza num patamar ruidoso acima do mínimo (‖θ − θ\*‖ = 0,62). O decaimento ηk = η0/(1 + γk) encolhe os passos ao longo do treino e aperta esse patamar: γ = 0,1 baixa a distância para 0,25 e γ = 0,5 para 0,085, aproximando J de J(θ\*) ≈ 10,28. A rapidez inicial é igual nos três casos (o η0 é o mesmo); o decaimento melhora a fase final, com menos oscilação, menor variabilidade entre sementes e melhor RMSE de validação (4,74 contra 4,80).

### Comparação experimental

**Tarefa:** evolução de J por época, por atualização e por tempo; métricas em treino, validação e teste; 5 sementes com média, desvio-padrão, melhor e pior. *(§7)*

**Configurações comparadas** (escolhidas na validação, em B1–B4):

| Variante | $B$ | $\eta$ | Decaimento $\gamma$ | Máximo de épocas |
| --- | --- | --- | --- | --- |
| GD | $N_{\text{treino}} = 6698$ | $0{,}5$ | — | 500 |
| Mini-batch | $32$ | $0{,}05$ | — | 150 |
| SGD | $1$ | $0{,}01$ | $0{,}1$ | 60 |

**As três escalas.** A mesma curva de $J$ pode ser lida em função de três unidades diferentes:

$$\text{épocas } E, \qquad \text{atualizações } U = E\left\lceil N/B \right\rceil, \qquad \text{tempo } t \approx U \cdot c(B)$$

em que $c(B)$ é o custo de uma atualização. Uma época de SGD faz $N$ atualizações e uma de GD faz uma só, por isso a ordenação das variantes muda consoante a unidade. Para as 5 sementes $s = 1, \dots, 5$ apresentam-se a média $\bar m = \frac{1}{5}\sum_s m_s$, o desvio-padrão $\sqrt{\frac{1}{5}\sum_s (m_s - \bar m)^2}$, o melhor $\min_s m_s$ e o pior $\max_s m_s$ de cada métrica $m$.

**Conclusões da comparação experimental.**

Com as configurações escolhidas, os três algoritmos chegam praticamente à mesma solução: R² ≈ 0,93 e RMSE de teste ≈ 4,48 MW, próximos da referência θ\* (4,48 MW). As distâncias a θ\* são pequenas (média de 5 sementes): GD 0,013, SGD 0,16 e mini-batch 0,26.

A leitura da convergência muda com a escala. Por época, o SGD e o mini-batch chegam ao mínimo em poucas épocas, enquanto o GD precisa de mais. Por atualização, o GD é o mais eficiente: converge em 127 passos de gradiente exato, contra centenas de milhar do SGD. Por tempo, o GD é o mais rápido (centésimos de segundo); o SGD, com ~400 mil atualizações, é o mais lento (cerca de 1 s). Como J é registado por época, a descida dentro da primeira época do SGD e do mini-batch não aparece no eixo das atualizações. Entre as 5 sementes, o GD é determinista (desvio nulo) e o SGD e o mini-batch variam pouco (desvio ≤ 0,011 MW no RMSE de teste).

### Resultados obrigatórios

**Tarefa:** os 9 itens do §8 (boxplots entre sementes, observado vs previsto no teste, resíduos, tabela-resumo, …). *(§8)*

**Fundamentação.** No conjunto de teste, com $n = 1435$ observações, os resíduos e o seu resumo são

$$e_i = y_i - \hat y_i, \qquad \bar e = \frac{1}{n}\sum_{i=1}^{n} e_i, \qquad s_e = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(e_i - \bar e\right)^2}$$

Um modelo bem ajustado tem $\bar e \approx 0$, resíduos sem padrão em relação a $\hat y$ e pontos de $(y_i, \hat y_i)$ próximos da reta $\hat y = y$. Quando $\bar e \approx 0$, $s_e$ coincide praticamente com o RMSE de teste.

**Conclusões dos resultados finais.**

O modelo final (o GD, que converge para θ\*) prevê a potência com RMSE de teste 4,48 MW e R² 0,93. O gráfico de observado vs previsto mostra os pontos alinhados sobre a reta ŷ = y; os resíduos no teste têm média ≈ 0 (0,006 MW) e desvio-padrão 4,48 MW, com distribuição aproximadamente simétrica e sem padrão evidente em relação à previsão.

A tabela-resumo fecha o trabalho: nos dados padronizados, GD, mini-batch e SGD igualam a referência θ\*; nos dados brutos, o GD com a maior taxa estável (η = 1×10⁻⁶) fica muito aquém (RMSE de teste 14,85, R² 0,23), o que confirma o peso da padronização e do condicionamento.

## Plano de Trabalho

| Aluno | Responsabilidade |
| :---: | --- |
| Artur | Preparo de dataset, Análise exploratória, Divisão dos dados |
| Artur | Padronização dos dados,Histograma |
| Artur | Fundamentação teórica ,  Solução de referência |
| Artur | Implementação de GD, SGD e mini-batch |
| Artur | Critérios de paragem e métricas |
| Luan | Taxa de aprendizagem, Dimensão do mini-batch e Inicialização |
| Luan | Decaimento da taxa de aprendizagem e Comparação experimental |
| Artur e Luan | Analise de Resultados e Integração e validação |
| Artur e Luan | Conclusões e Desenvolvimento Slide |

## Conclusão

## Referências

- Agarwall Linear Algebra And Optimization
- Bishop, C. M. (2006). Pattern Recognition and Machine Learning. Springer.
- Slides Luís Silva ISEL / Departamento de Matemática
- Fichas de Exercícios Luís Silva ISEL / Departamento de Matemática
