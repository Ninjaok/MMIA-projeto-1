# Fundamentação teórica · gradiente, Hessiana e convexidade, transformação a transformação

[English](theory_derivation.md)

Este documento guarda as provas completas da secção [Fundamentação teórica](../../README.pt.md#fundamentação-teórica) do README. Responde às cinco alíneas da secção 3.1 do enunciado:

1. $\nabla_w J(w,b)$ e $\partial J/\partial b$ → secção 2;
2. $\nabla J(\theta)$ na forma matricial → secções 3 e 4;
3. a Hessiana $\nabla^2 J(\theta)$ → secção 5;
4. convexidade, convexidade estrita e unicidade do minimizador → secção 6;
5. consequências da convexidade → secção 7.

**Como está escrito.** Cada transformação tem um número (**T1, T2, …**) e três partes:

> **Antes** → **Depois** · **Porquê** (a regra ou propriedade usada, com o número **P** da tabela da secção 0)

Nenhuma transformação junta dois passos. Se te perderes, procura o último **T** que percebeste e continua a partir daí.

**Exemplo de controlo.** Cada resultado geral é testado num exemplo pequeno, com uma variável explicativa e três observações:

```math
\tilde X = \begin{bmatrix}1&1\\1&2\\1&3\end{bmatrix},\qquad y = \begin{bmatrix}1\\2\\2\end{bmatrix},\qquad \theta = \begin{bmatrix}b\\w\end{bmatrix},\qquad N = 3.
```

---

## 0. Notação e propriedades usadas

### 0.1 Símbolos

| Símbolo | Significado | No CCPP |
|---|---|---|
| $N$ | número de observações (linhas) | 6698 (treino) |
| $p$ | número de variáveis explicativas | 4 (AT, V, AP, RH) |
| $x_{ij}$ | valor da variável $j$ na observação $i$ | ex.: $x_{i1} = AT_i$ |
| $y_i$ | valor real do alvo na observação $i$ | $PE_i$ (MW) |
| $w = (w_1,\dots,w_p)$ | pesos | 4 números |
| $b$ | termo independente | 1 número |
| $\theta = (\theta_0,\theta_1,\dots,\theta_p)$ | todos os parâmetros: $\theta_0 = b$, $\theta_j = w_j$ | 5 números |
| $\tilde X_{ij}$ | entrada $(i,j)$ da matriz aumentada: $\tilde X_{i0} = 1$, $\tilde X_{ij} = x_{ij}$ para $j \ge 1$ | $N\times 5$ |
| $r_i$ | resíduo da observação $i$: previsão − real | MW |
| $H$ | Hessiana de $J$ | $5\times 5$ |
| $j, k, l$ | índices dos parâmetros, de $0$ a $p$ | |
| $i$ | índice das observações, de $1$ a $N$ | |

### 0.2 Propriedades (a "caixa de ferramentas")

| # | Propriedade | Exemplo pequeno |
|---|---|---|
| **P1** | Derivada de uma soma = soma das derivadas: $\dfrac{\partial}{\partial t}\sum_i f_i = \sum_i \dfrac{\partial f_i}{\partial t}$ | $(t^2 + 3t)' = 2t + 3$ |
| **P2** | Constantes saem da derivada e da soma: $`\dfrac{\partial}{\partial t}(c\,f) = c\,\dfrac{\partial f}{\partial t}`$ | $(5t^2)' = 5\cdot 2t$ |
| **P3** | Regra da cadeia para um quadrado: $`\dfrac{\partial}{\partial t}\big(g(t)\big)^2 = 2\,g(t)\,\dfrac{\partial g}{\partial t}`$ | $\big((3t-6)^2\big)' = 2(3t-6)\cdot 3$ |
| **P4** | Derivada parcial: deriva-se numa variável com as outras congeladas | $\dfrac{\partial}{\partial w}(b + 2w) = 2$ |
| **P5** | Delta de Kronecker: $\dfrac{\partial\theta_j}{\partial\theta_k} = \delta_{jk}$ (1 se $j = k$, 0 se não) | $\partial b/\partial b = 1$, $\partial w/\partial b = 0$ |
| **P6** | "Peneira" do delta: $`\sum_j a_j\,\delta_{jk} = a_k`$ | $a_0\cdot 0 + a_1\cdot 1 + a_2\cdot 0 = a_1$ |
| **P7** | Produto matriz × vetor: $`(A v)_i = \sum_j A_{ij}\,v_j`$ | |
| **P8** | Transposta: $`(A^\top)_{ij} = A_{ji}`$ | |
| **P9** | Transposta de um produto: $(AB)^\top = B^\top A^\top$ | $(Av)^\top = v^\top A^\top$ |
| **P10** | Um número é igual à sua transposta: $s^\top = s$ | $y^\top \tilde X\theta = \theta^\top\tilde X^\top y$ |
| **P11** | Norma ao quadrado: $\lVert v\rVert^2 = \sum_i v_i^2 = v^\top v \ge 0$, e só é 0 se $v = 0$ | $\lVert(3,4)\rVert^2 = 25$ |
| **P12** | Distributividade: $(a - b)^\top(c - d) = a^\top c - a^\top d - b^\top c + b^\top d$ | |
| **P13** | $A^\top A$ é sempre simétrica: $(A^\top A)^\top = A^\top A$ | usa P9 |
| **P14** | Teorema espectral: uma matriz simétrica escreve-se $H = V\Lambda V^\top$, com $V^\top V = I$ e $\Lambda$ diagonal | |

---

## 1. A função de custo e a sua reescrita

Ponto de partida, tal como o enunciado define a função objetivo:

```math
J(w,b) = \frac{1}{2N}\sum_{i=1}^{N}\left(w^\top x_i + b - y_i\right)^2
```

### T1 · Abrir o produto interno e pôr o $b$ como "peso da coluna de 1s"

**Antes:**
```math
w^\top x_i + b - y_i
```

**Depois:**
```math
\theta_0\cdot 1 + \theta_1x_{i1} + \dots + \theta_px_{ip} - y_i = \sum_{j=0}^{p}\tilde X_{ij}\,\theta_j - y_i
```

**Porquê.** $w^\top x_i = \sum_j w_jx_{ij}$ (P7 com uma linha); $\theta_0 = b$ multiplica a coluna de 1s ($\tilde X_{i0} = 1$).

### T2 · Dar nome ao resíduo

```math
\boxed{r_i(\theta) = \sum_{j=0}^{p}\tilde X_{ij}\,\theta_j - y_i}
\qquad\Longrightarrow\qquad
\boxed{J(\theta) = \frac{1}{2N}\sum_{i=1}^{N} r_i(\theta)^2}
```

**Porquê.** É só um nome. $r_i$ depende de $\theta$; os $\tilde X_{ij}$ e $y_i$ são dados, ou seja, constantes.

### T3 · Forma matricial de $J$

**Antes:**
```math
J = \frac{1}{2N}\sum_{i=1}^{N} r_i^2
```

**Depois:**
```math
\boxed{J(\theta) = \frac{1}{2N}\,\lVert\tilde X\theta - y\rVert^2}
```

**Porquê.** $\sum_i r_i^2 = \lVert r\rVert^2$ (P11), e pela P7 a entrada $i$ de $\tilde X\theta$ é $\sum_j\tilde X_{ij}\theta_j$, logo $r = \tilde X\theta - y$.

### ✔ Controlo no exemplo: $J$ como polinómio

Com $`r_i = b + w\,x_i - y_i`$ e $x = (1, 2, 3)$, $y = (1, 2, 2)$, abrir cada quadrado e somar:

| Termo | Soma | Valor |
|---|---|---|
| $b^2$ | $`3\,b^2`$ | $3b^2$ |
| $w^2x_i^2$ | $w^2(1 + 4 + 9)$ | $14w^2$ |
| $y_i^2$ | $1 + 4 + 4$ | $9$ |
| $2bwx_i$ | $2bw(1 + 2 + 3)$ | $12bw$ |
| $-2by_i$ | $-2b(1 + 2 + 2)$ | $-10b$ |
| $-2wx_iy_i$ | $-2w(1 + 4 + 6)$ | $-22w$ |

```math
\boxed{J(b,w) = \frac{1}{6}\left(3b^2 + 14w^2 + 12bw - 10b - 22w + 9\right)}
```

Tudo o que se deduzir em geral tem de bater certo com este polinómio.

---

## 2. Alínea 1: $\nabla_w J$ e $\partial J/\partial b$ (rota das somas)

Objetivo: calcular $\dfrac{\partial J}{\partial\theta_k}$ para um $k$ qualquer, de $0$ a $p$.

### T4 · Tirar a constante e passar a derivada para dentro da soma

**Antes:**
```math
\frac{\partial J}{\partial\theta_k} = \frac{\partial}{\partial\theta_k}\left[\frac{1}{2N}\sum_{i=1}^{N} r_i^2\right]
```

**Depois:**
```math
\frac{\partial J}{\partial\theta_k} = \frac{1}{2N}\sum_{i=1}^{N}\frac{\partial\,(r_i^2)}{\partial\theta_k}
```

**Porquê.** $\frac{1}{2N}$ é constante (P2) e a derivada de uma soma é a soma das derivadas (P1).

### T5 · Regra da cadeia no quadrado

**Antes:**
```math
\frac{\partial\,(r_i^2)}{\partial\theta_k}
```

**Depois:**
```math
2\,r_i\,\frac{\partial r_i}{\partial\theta_k}
```

**Porquê.** P3, com $g = r_i$.

### T6 · Derivada do resíduo

**Antes:**
```math
\frac{\partial r_i}{\partial\theta_k} = \frac{\partial}{\partial\theta_k}\left(\sum_{j=0}^{p}\tilde X_{ij}\theta_j - y_i\right)
```

**Passo a:** termo a termo (P1), com $y_i$ constante:
```math
= \sum_{j=0}^{p}\tilde X_{ij}\,\frac{\partial\theta_j}{\partial\theta_k}
```

**Passo b:** delta de Kronecker (P5):
```math
= \sum_{j=0}^{p}\tilde X_{ij}\,\delta_{jk}
```

**Depois** (peneira do delta, P6):
```math
\boxed{\frac{\partial r_i}{\partial\theta_k} = \tilde X_{ik}}
```

**Em palavras.** Ao mexer só em $\theta_k$, o resíduo varia à razão do valor que multiplica $\theta_k$. Para $b$ é 1; para $w_{AT}$ é $AT_i$.

### T7 · Juntar T4, T5 e T6 e cancelar o 2 com o ½

**Antes:**
```math
\frac{1}{2N}\sum_{i=1}^{N} 2\,r_i\,\tilde X_{ik}
```

**Depois:**
```math
\boxed{\frac{\partial J}{\partial\theta_k} = \frac{1}{N}\sum_{i=1}^{N}\tilde X_{ik}\,r_i}
```

**Porquê.** O 2 é constante e sai da soma (P2); $\tfrac{2}{2N} = \tfrac1N$. É por isto que o ½ está na definição de $J$.

### T8 · As duas formas que o enunciado pede

Com $k = 0$ ($\tilde X_{i0} = 1$) e $k = j \ge 1$ ($\tilde X_{ij} = x_{ij}$):

```math
\boxed{\frac{\partial J}{\partial b} = \frac{1}{N}\sum_{i=1}^{N} r_i
\qquad\qquad
\nabla_w J = \frac{1}{N}\sum_{i=1}^{N} r_i\,x_i}
```

em que a componente $j$ de $\nabla_w J$ é $`\frac{1}{N}\sum_i x_{ij}\,r_i`$.

**Leitura.** Em $b$: a média dos resíduos. Em $w_j$: a média dos resíduos pesados pela variável $j$.

### ✔ Controlo no exemplo

Derivando o polinómio diretamente (P1, P2, P4):

```math
\frac{\partial J}{\partial b} = b + 2w - \frac53, \qquad \frac{\partial J}{\partial w} = 2b + \frac{14}{3}w - \frac{11}{3}.
```

No ponto $\theta = (0, 1)$:
- pelo polinómio: $\partial J/\partial b = \tfrac13$ e $\partial J/\partial w = 1$;
- pela fórmula T8: os resíduos são $r = (0, 0, 1)$, logo $\partial J/\partial b = \tfrac13(0 + 0 + 1) = \tfrac13$ ✓ e $\partial J/\partial w = \tfrac13(1\cdot0 + 2\cdot0 + 3\cdot1) = 1$ ✓.

---

## 3. Alínea 2: o gradiente na forma matricial

### T9 · Empilhar as derivadas

**Antes:** $p + 1$ derivadas soltas, $\dfrac{\partial J}{\partial\theta_0}, \dots, \dfrac{\partial J}{\partial\theta_p}$.

**Depois:**
```math
\nabla J(\theta) =
\frac{1}{N}
\begin{bmatrix}\sum_i\tilde X_{i0}\,r_i\\ \vdots\\ \sum_i\tilde X_{ip}\,r_i\end{bmatrix}
```

**Porquê.** O gradiente é o vetor das derivadas parciais, pela ordem dos parâmetros.

### T10 · Reconhecer um produto matriz × vetor

**Antes:** entrada $k$ $`= \sum_{i=1}^{N}\tilde X_{ik}\,r_i`$.

**Depois:**
```math
\sum_{i=1}^{N}(\tilde X^\top)_{ki}\,r_i = \left(\tilde X^\top r\right)_k
```

**Porquê.** P8 e depois P7, com $A = \tilde X^\top$ ($(p+1)\times N$) e $v = r$ ($N\times 1$).

### T11 · Forma final

```math
\boxed{\nabla J(\theta) = \frac{1}{N}\,\tilde X^\top\left(\tilde X\theta - y\right)}
```

**Porquê.** $r = \tilde X\theta - y$ (T3).

**Dimensões:** $(5 \times N)(N \times 1) = 5 \times 1$, uma componente por parâmetro. A primeira linha de $\tilde X^\top$ (só 1s) dá $\partial J/\partial b$, e as outras dão $\nabla_w J$, como em T8. No código: `Xtil.T @ (Xtil @ theta - y) / N`.

---

## 4. A mesma conta pela rota matricial (verificação independente)

Agora derivamos sem abrir as somas, só com regras de matrizes. Se o resultado for o mesmo, as duas rotas confirmam-se.

### T12 · Abrir a norma ao quadrado

**Antes:**
```math
\lVert\tilde X\theta - y\rVert^2
```

**Passo a:** P11:
```math
(\tilde X\theta - y)^\top(\tilde X\theta - y)
```

**Passo b:** P12 e P9:
```math
\theta^\top\tilde X^\top\tilde X\theta - \theta^\top\tilde X^\top y - y^\top\tilde X\theta + y^\top y
```

**Passo c:** $y^\top\tilde X\theta$ é um número, igual à sua transposta $\theta^\top\tilde X^\top y$ (P10, P9).

**Depois:**
```math
\boxed{\lVert\tilde X\theta - y\rVert^2 = \theta^\top\underbrace{\tilde X^\top\tilde X}_{A}\theta \;-\; 2\,\underbrace{(\tilde X^\top y)}_{c}{}^\top\theta \;+\; y^\top y}
```

É a versão matricial de $(a - b)^2 = a^2 - 2ab + b^2$. $A$ é simétrica (P13).

### T13 · Duas regras de derivação, demonstradas entrada a entrada

**R1:** $\nabla_\theta(c^\top\theta) = c$.

```math
\frac{\partial}{\partial\theta_k}\sum_j c_j\theta_j = \sum_j c_j\,\delta_{jk} = c_k
```

(P1, P2, P5 e P6.)

**R2:** $\nabla_\theta(\theta^\top A\theta) = 2A\theta$, para $A$ simétrica.

**Passo a:** com somas (P7 duas vezes), $`\theta^\top A\theta = \sum_j\sum_l \theta_j\,A_{jl}\,\theta_l`$.

**Passo b:** regra do produto, $(uv)' = u'v + uv'$:
```math
\frac{\partial}{\partial\theta_k}\theta^\top A\theta = \sum_j\sum_l\left(\delta_{jk}A_{jl}\theta_l + \theta_jA_{jl}\delta_{lk}\right) = \sum_l A_{kl}\theta_l + \sum_j\theta_jA_{jk}
```

**Passo c:** $A_{jk} = A_{kj}$ (simetria), logo as duas somas são iguais:
```math
= 2\sum_l A_{kl}\theta_l = 2\,(A\theta)_k
```

É o análogo de $(a x^2)' = 2ax$.

### T14 · Aplicar as regras e multiplicar por $\tfrac{1}{2N}$

**Antes:**
```math
\nabla J = \frac{1}{2N}\,\nabla\left[\theta^\top A\theta - 2\,c^\top\theta + y^\top y\right]
```

**Passo a:** R2 no 1.º termo, R1 no 2.º, e $y^\top y$ não depende de $\theta$:
```math
\frac{1}{2N}\left(2\tilde X^\top\tilde X\theta - 2\tilde X^\top y\right)
```

**Depois:**
```math
\boxed{\nabla J(\theta) = \frac1N\tilde X^\top(\tilde X\theta - y)}
```

Igual a T11 ✓. As duas rotas confirmam-se.

---

## 5. Alínea 3: a Hessiana

### T15 · Derivar a derivada

```math
H_{kl} = \frac{\partial^2 J}{\partial\theta_l\,\partial\theta_k} = \frac{\partial}{\partial\theta_l}\left(\frac1N\sum_{i=1}^{N}\tilde X_{ik}\,r_i\right)
```

**Passo a:** P1 e P2 ($\tilde X_{ik}$ é constante):
```math
\frac1N\sum_{i=1}^{N}\tilde X_{ik}\,\frac{\partial r_i}{\partial\theta_l}
```

**Depois** (T6 com $l$ no lugar de $k$):
```math
\boxed{H_{kl} = \frac1N\sum_{i=1}^{N}\tilde X_{ik}\,\tilde X_{il}}
```

**Não há nenhum $\theta$ no resultado.** A Hessiana é constante: a curvatura de $J$ é igual em todos os pontos, como em $f(x) = 3x^2$, que tem $f''(x) = 6$ em todo o lado.

### T16 · Forma matricial

**Antes:** entrada $(k,l)$ $`= \frac1N\sum_i(\tilde X^\top)_{ki}\,\tilde X_{il}`$ (P8).

**Depois:**
```math
\boxed{H = \nabla^2 J(\theta) = \frac1N\,\tilde X^\top\tilde X}
```

**Porquê.** É a entrada $(k,l)$ do produto $\tilde X^\top\tilde X$. Pela rota matricial: derivar $\nabla J = \frac1N\tilde X^\top\tilde X\theta - \frac1N\tilde X^\top y$ dá $\frac1N\tilde X^\top\tilde X$ (a derivada de $A\theta$ é $A$) e o termo constante dá zero ✓.

$H$ é $5\times 5$ e simétrica, porque $\tilde X_{ik}\tilde X_{il} = \tilde X_{il}\tilde X_{ik}$ (ou P13).

### T17 · Leitura das entradas

| Entrada | Fórmula | Significado | Dados padronizados |
|---|---|---|---|
| $H_{00}$ | $\frac1N\sum_i 1\cdot 1$ | sempre 1 | 1 |
| $H_{0j}$ | $\frac1N\sum_i x_{ij}$ | média da variável $j$ | 0 |
| $H_{jj}$ | $\frac1N\sum_i x_{ij}^2$ | média dos quadrados | 1 |
| $H_{jl}$ | $\frac1N\sum_i x_{ij}x_{il}$ | "sobreposição" das variáveis $j$ e $l$ | correlação $r_{jl}$ |

A coluna da direita está provada em [`standardisation_derivation.pt.md`](standardisation_derivation.pt.md#8-prova-com-dados-padronizados-a-hessiana-é-a-matriz-de-correlações), T11 a T14.

### ✔ Controlo no exemplo

Derivando outra vez as derivadas do polinómio:

| | $\partial/\partial b$ | $\partial/\partial w$ |
|---|---|---|
| $\partial J/\partial b = b + 2w - \tfrac53$ | $1$ | $2$ |
| $\partial J/\partial w = 2b + \tfrac{14}{3}w - \tfrac{11}{3}$ | $2$ | $\tfrac{14}{3}$ |

Pela fórmula T16:

```math
H = \frac13\begin{bmatrix}1+1+1 & 1+2+3\\1+2+3 & 1+4+9\end{bmatrix} = \begin{bmatrix}1&2\\2&\tfrac{14}{3}\end{bmatrix}\ ✓
```

---

## 6. Alínea 4: convexidade, convexidade estrita e unicidade

**Critério.** Uma função duas vezes diferenciável é convexa se a Hessiana é semidefinida positiva em todo o lado, isto é, se $v^\top H v \ge 0$ para todo o $v$. Se $v^\top H v > 0$ para todo o $v \ne 0$ (definida positiva), a função é estritamente convexa.

### T18 · A Hessiana é semidefinida positiva

**Antes:**
```math
v^\top H v
```

**Passo a:** substituir $H$ (T16):
```math
\frac1N\,v^\top\tilde X^\top\tilde Xv
```

**Passo b:** P9, $v^\top\tilde X^\top = (\tilde Xv)^\top$:
```math
\frac1N\,(\tilde Xv)^\top(\tilde Xv)
```

**Depois** (P11):
```math
\boxed{v^\top Hv = \frac1N\lVert\tilde Xv\rVert^2 \ \ge\ 0}
```

**Porquê ≥ 0.** É uma soma de quadrados. Logo $H$ é semidefinida positiva e **$J$ é convexa**, quaisquer que sejam os dados.

### T19 · Quando é que é exatamente 0 (convexidade estrita)

**Antes:**
```math
v^\top Hv = \frac1N\lVert\tilde Xv\rVert^2 = 0
```

**Depois:**
```math
\tilde X v = 0, \quad\text{ou seja,}\quad v_0\,\mathbf 1 + v_1\,x_{\cdot 1} + \dots + v_p\,x_{\cdot p} = 0
```

**Porquê.** P11: uma norma só é 0 no vetor nulo. $\tilde X v$ é uma combinação das colunas de $\tilde X$ com coeficientes $v$.

**Conclusão.** Se as $p+1$ colunas forem linearmente independentes, a única combinação que dá o vetor nulo é $v = 0$:

```math
\boxed{\mathrm{rank}(\tilde X) = p + 1 \;\Longrightarrow\; v^\top Hv > 0\ \text{ para todo } v\ne 0 \;\Longrightarrow\; H \text{ definida positiva} \;\Longrightarrow\; J \text{ estritamente convexa}}
```

**Com valores próprios.** Se $Hv = \lambda v$ com $\lVert v\rVert = 1$, então $`v^\top Hv = \lambda\,v^\top v = \lambda`$. Logo $H$ é semidefinida positiva ⟺ todos os $\lambda \ge 0$, e definida positiva ⟺ todos os $\lambda > 0$.

**No CCPP.** $\mathrm{rank}(\tilde X) = 5$. Os menores valores próprios de $H$ são $2{,}35 \times 10^{-5}$ com dados brutos e $0{,}1021$ com dados padronizados: ambos positivos, logo $J$ é estritamente convexa nos dois casos.

**Quando falha.** Se o AP fosse exatamente constante, igual a 1013, a sua coluna seria $1013\cdot\mathbf 1$, e $v = (1013, 0, 0, -1, 0)$ daria $\tilde X v = 0$. Nessa direção a curvatura seria nula, e $b$ e $w_{AP}$ podiam trocar valor entre si sem mudar $J$: haveria infinitos minimizadores. No CCPP o AP varia pouco, por isso as colunas são independentes mas **quase** dependentes. É isso que dá o $\lambda_{\min}$ minúsculo dos dados brutos.

### T20 · Expansão exata de $J$ à volta de um ponto estacionário (unicidade)

Seja $`\theta^*`$ um ponto com $`\nabla J(\theta^*) = 0`$ e $d$ um desvio qualquer.

**Antes:**
```math
J(\theta^* + d) = \frac1{2N}\lVert\tilde X(\theta^* + d) - y\rVert^2
```

**Passo a:** com $`r^* = \tilde X\theta^* - y`$:
```math
= \frac1{2N}\lVert r^* + \tilde Xd\rVert^2
```

**Passo b:** $\lVert u + v\rVert^2 = \lVert u\rVert^2 + 2u^\top v + \lVert v\rVert^2$ (P11, P12, P10):
```math
= \frac1{2N}\lVert r^*\rVert^2 + \frac1N(r^*)^\top\tilde Xd + \frac1{2N}\lVert\tilde Xd\rVert^2
```

**Passo c:** reconhecer cada parcela:
- $`\frac1{2N}\lVert r^*\rVert^2 = J(\theta^*)`$;
- $`\frac1N(r^*)^\top\tilde Xd = d^\top\left(\frac1N\tilde X^\top r^*\right) = d^\top\nabla J(\theta^*) = 0`$ (P10, P9 e T11);
- $\frac1{2N}\lVert\tilde Xd\rVert^2 = \frac12 d^\top Hd$ (T18).

**Depois:**
```math
\boxed{J(\theta^* + d) = J(\theta^*) + \tfrac12\,d^\top H\,d}
```

**Consequência.** Se $H$ é definida positiva (T19), $d^\top Hd > 0$ para todo $d \ne 0$: qualquer afastamento de $`\theta^*`$ aumenta $`J`$. Logo $`\theta^*`$ é o **único** minimizador. A igualdade é exata, sem aproximações de Taylor, porque $J$ é quadrática.

### ✔ Controlo no exemplo

O ponto estacionário resolve $\nabla J = 0$: $b + 2w = \tfrac53$ e $2b + \tfrac{14}{3}w = \tfrac{11}{3}$, logo $`\theta^* = (\tfrac23, \tfrac12)`$. As previsões são $(\tfrac76, \tfrac53, \tfrac{13}{6})$, os resíduos $`r^* = (\tfrac16, -\tfrac13, \tfrac16)`$ e $`J(\theta^*) = \tfrac{1}{6}\cdot\tfrac{6}{36} = \tfrac{1}{36}`$.

Com $`d = (0, 1) - \theta^* = (-\tfrac23, \tfrac12)`$: $\tfrac12 d^\top H d = \tfrac12\left(\tfrac49 - \tfrac43 + \tfrac76\right) = \tfrac{5}{36}$, e $`J(\theta^*) + \tfrac{5}{36} = \tfrac{6}{36} = \tfrac16`$. Pelo polinómio, $J(0, 1) = \tfrac16(14 - 22 + 9) = \tfrac16$ ✓.

---

## 7. Alínea 5: consequências da convexidade

### T21 · Desigualdade do plano tangente (mínimo local = mínimo global)

Na expansão de T20, mas à volta de um ponto $\theta_0$ **qualquer** (sem exigir gradiente nulo), a parcela do meio fica:

**Antes:**
```math
J(\theta_0 + d) = J(\theta_0) + d^\top\nabla J(\theta_0) + \tfrac12\,d^\top H\,d
```

**Depois:**
```math
\boxed{J(\theta) \ \ge\ J(\theta_0) + \nabla J(\theta_0)^\top(\theta - \theta_0)}
```

**Porquê.** $\tfrac12 d^\top H d \ge 0$ (T18), e $d = \theta - \theta_0$. Uma função convexa nunca fica abaixo dos seus planos tangentes.

**Consequência.** Se $\nabla J(\theta_0) = 0$, fica $J(\theta) \ge J(\theta_0)$ para todo $\theta$: qualquer ponto de gradiente nulo, e portanto qualquer mínimo local, é um **mínimo global**.

### T22 · O gradiente escrito com $`\theta^*`$

**Antes:**
```math
\nabla J(\theta) = \frac1N\tilde X^\top\tilde X\theta - \frac1N\tilde X^\top y
```

**Passo a:** no mínimo, $`\nabla J(\theta^*) = 0`$ dá as equações normais $`\tilde X^\top y = \tilde X^\top\tilde X\theta^*`$:
```math
= \frac1N\tilde X^\top\tilde X\theta - \frac1N\tilde X^\top\tilde X\theta^*
```

**Depois:**
```math
\boxed{\nabla J(\theta) = H\,(\theta - \theta^*)}
```

**Controlo no exemplo:** em $\theta = (0, 1)$, $`H(\theta - \theta^*) = \left(-\tfrac23 + 1,\ -\tfrac43 + \tfrac73\right) = \left(\tfrac13,\ 1\right)`$, igual ao gradiente da secção 2 ✓.

### T23 · Distância ao mínimo limitada pelo gradiente

Seja $`d = \theta - \theta^*`$ e $H = V\Lambda V^\top$ (P14), com $c = V^\top d$, de modo que $\lVert c\rVert = \lVert d\rVert$.

**Antes:**
```math
\lVert\nabla J(\theta)\rVert^2 = \lVert Hd\rVert^2 = d^\top H^2 d
```

**Passo a:** $H^2 = V\Lambda V^\top V\Lambda V^\top = V\Lambda^2V^\top$:
```math
= c^\top\Lambda^2 c = \sum_k\lambda_k^2\,c_k^2
```

**Passo b:** cada $\lambda_k \ge \lambda_{\min} > 0$:
```math
\ge \lambda_{\min}^2\sum_k c_k^2 = \lambda_{\min}^2\lVert d\rVert^2
```

**Depois** (raiz quadrada dos dois lados):
```math
\boxed{\lVert\theta - \theta^*\rVert \le \frac{\lVert\nabla J(\theta)\rVert}{\lambda_{\min}}}
```

### O que isto significa para o gradiente descendente

1. **Não há mínimos locais falsos** onde o algoritmo possa ficar preso (T21).
2. **A inicialização não muda o destino.** O minimizador é único (T20), por isso todas as inicializações levam ao mesmo $`\theta^*`$, se o algoritmo convergir. Só muda o número de iterações.
3. **Gradiente nulo ⇒ chegámos.** Faz sentido parar quando $\lVert\nabla J\rVert < \varepsilon$. Mas gradiente **pequeno** não é gradiente **nulo**: por T23, o critério garante $`\lVert\theta - \theta^*\rVert < \varepsilon/\lambda_{\min}`$. Com dados padronizados, $`1/\lambda_{\min} = 1/0{,}1021 \approx 9{,}8`$. Com dados brutos, $`1/\lambda_{\min} \approx 4{,}3 \times 10^{4}`$: o gradiente pode ser minúsculo com $`\theta`$ ainda longe de $`\theta^*`$.

---

## 8. Resumo

| Resultado | Alínea | Onde |
|---|---|---|
| $\dfrac{\partial J}{\partial b} = \dfrac1N\sum_i r_i$ e $`\nabla_w J = \dfrac1N\sum_i r_i\,x_i`$ | 1 | T4 a T8 |
| $\nabla J(\theta) = \dfrac1N\tilde X^\top(\tilde X\theta - y)$, por duas rotas | 2 | T9 a T14 |
| $\nabla^2 J(\theta) = \dfrac1N\tilde X^\top\tilde X$, constante e simétrica | 3 | T15 a T17 |
| $v^\top H v = \frac1N\lVert\tilde X v\rVert^2 \ge 0$: $J$ é convexa | 4 | T18 |
| $\mathrm{rank}(\tilde X) = p+1$ ⇒ $H$ definida positiva ⇒ minimizador único | 4 | T19, T20 |
| Mínimo local = mínimo global; $`\nabla J = H(\theta - \theta^*)`$; $`\lVert\theta - \theta^*\rVert \le \lVert\nabla J\rVert/\lambda_{\min}`$ | 5 | T21 a T23 |

Fontes: [enunciado](../assignment/assignment.pdf), secção 3.1; Aggarwal [[1]](../../README.pt.md#referências), secções 3.3.8 (matrizes semidefinidas positivas), 4.3 (funções convexas) e 4.6.2 (identidades de cálculo matricial); Bishop [[2]](../../README.pt.md#referências), secção 3.1.1.
