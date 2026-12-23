# Padronização e matriz X̃ · explicação e provas, transformação a transformação

[English](standardisation_derivation.md)

Este documento guarda a construção matemática da secção [Padronização e matriz X̃](../../README.pt.md#padronização-e-matriz-x̃) do README: porque padronizámos, o que a padronização faz, as provas das suas propriedades e o efeito no gradiente descendente.

**Como está escrito.** Cada transformação tem um número (**T1, T2, …**) e três partes:

> **Antes** → **Depois** · **Porquê** (a regra ou propriedade usada, com o número **P** da tabela da secção 0)

Nenhuma transformação junta dois passos. Se te perderes, procura o último **T** que percebeste e continua a partir daí.

**Exemplo de controlo.** Cada resultado geral é testado num exemplo pequeno, o mesmo de [`theory_derivation.pt.md`](theory_derivation.pt.md): uma só variável explicativa com três observações,

```math
x = \begin{bmatrix}1\\2\\3\end{bmatrix},\qquad \tilde X_{\text{bruta}} = \begin{bmatrix}1&1\\1&2\\1&3\end{bmatrix},\qquad N = 3.
```

Os números do CCPP vêm do conjunto de treino ($N = 6698$), calculados com o código do projeto.

---

## 0. Notação e propriedades usadas

### 0.1 Símbolos

| Símbolo | Significado | No CCPP |
|---|---|---|
| $N$ | número de observações de treino | 6698 |
| $p$ | número de variáveis explicativas | 4 (AT, V, AP, RH) |
| $x_{ij}$ | valor da variável $j$ na observação $i$ (unidade original) | ex.: $x_{i1} = AT_i$ |
| $\mu_j$ | média da variável $j$ no treino | $\mu_{AP} = 1013{,}2302$ mbar |
| $\sigma_j$ | desvio-padrão da variável $j$ no treino (divide por $N$) | $\sigma_{AP} = 5{,}9794$ mbar |
| $z_{ij}$ | valor padronizado: $z_{ij} = (x_{ij} - \mu_j)/\sigma_j$ | adimensional |
| $\mathbf{1}$ | vetor coluna de $N$ uns (coluna do termo independente) | |
| $\tilde X_{\text{bruta}}$ | matriz aumentada com as variáveis originais: colunas $(\mathbf 1, x_{\cdot 1}, \dots, x_{\cdot p})$ | $6698 \times 5$ |
| $\tilde X_{\text{pad}}$ | matriz aumentada com as variáveis padronizadas: colunas $(\mathbf 1, z_{\cdot 1}, \dots, z_{\cdot p})$ | $6698 \times 5$ |
| $\theta = (b, w_1, \dots, w_p)$ | parâmetros (termo independente e pesos) | 5 números |
| $H = \frac{1}{N}\tilde X^\top \tilde X$ | Hessiana de $J$ (provada em [`theory_derivation.pt.md`](theory_derivation.pt.md#5-alínea-3-a-hessiana), T15 e T16) | $5 \times 5$ |
| $R$ | matriz de correlações das variáveis explicativas no treino | $4 \times 4$ |
| $\kappa = \lambda_{\max}/\lambda_{\min}$ | número de condição de $H$ | |

### 0.2 Propriedades (a "caixa de ferramentas")

| # | Propriedade | Exemplo pequeno |
|---|---|---|
| **P1** | Uma soma de várias parcelas separa-se: $\sum_i (a_i + c_i) = \sum_i a_i + \sum_i c_i$ | $(1+4)+(2+5) = (1+2)+(4+5)$ |
| **P2** | Uma constante sai da soma: $`\sum_i c\,a_i = c \sum_i a_i`$ e $\sum_{i=1}^{N} c = N c$ | $\sum_{i=1}^{3} 2 = 6$ |
| **P3** | Definição de média: $\sum_i x_{ij} = N \mu_j$ | $1 + 2 + 3 = 3 \cdot 2$ |
| **P4** | Definição de variância (divide por $N$): $\sum_i (x_{ij} - \mu_j)^2 = N \sigma_j^2$ | $1 + 0 + 1 = 3 \cdot \tfrac{2}{3}$ |
| **P5** | Definição de correlação de Pearson: $`\sum_i (x_{ij} - \mu_j)(x_{ik} - \mu_k) = N \sigma_j \sigma_k\, r_{jk}`$ | |
| **P6** | Produto de matrizes por blocos e transposta de um produto: $(AT)^\top = T^\top A^\top$ | |
| **P7** | Se $T$ é invertível, $v \mapsto Tv$ é uma bijeção: cada $v$ tem exatamente um $Tv$ e vice-versa | |
| **P8** | Valores próprios de uma matriz diagonal por blocos $`\begin{bmatrix} A & 0 \\ 0 & B \end{bmatrix}`$ são os de $A$ juntos com os de $B$ | |
| **P9** | Ângulo entre dois vetores: $`\cos\varphi = \dfrac{u^\top v}{\lVert u \rVert\,\lVert v \rVert}`$ | $\cos\varphi = 1 \iff$ vetores paralelos |

---

## 1. O problema: escalas muito diferentes

Antes de padronizar, as quatro variáveis explicativas vivem em escalas muito diferentes:

| Variável | $\mu_j$ (treino) | $\sigma_j$ (treino) | $\sigma_j / \mu_j$ | $\cos\varphi_j$ com $\mathbf 1$ |
|---|---:|---:|---:|---:|
| AT | 19,6451 °C | 7,4629 | 0,3799 | 0,934819 |
| V | 54,2820 cm Hg | 12,7584 | 0,2350 | 0,973472 |
| AP | 1013,2302 mbar | 5,9794 | 0,0059 | 0,999983 |
| RH | 73,3246 % | 14,5105 | 0,1979 | 0,980976 |

A média do AP é 51,56 vezes a do AT, e o AP varia muito pouco em relação à sua média ($\sigma/\mu = 0{,}0059$).

### T1 · Ângulo entre a coluna de uma variável e a coluna de 1s

**Antes:**
```math
\cos\varphi_j = \frac{\mathbf 1^\top x_{\cdot j}}{\lVert \mathbf 1 \rVert\,\lVert x_{\cdot j} \rVert}
```

**Depois:**
```math
\cos\varphi_j = \frac{N\mu_j}{\sqrt{N}\,\sqrt{\sum_i x_{ij}^2}} = \frac{N \mu_j}{\sqrt N \sqrt{N(\mu_j^2 + \sigma_j^2)}} = \frac{\mu_j}{\sqrt{\mu_j^2 + \sigma_j^2}} = \frac{1}{\sqrt{1 + (\sigma_j/\mu_j)^2}}
```

**Porquê.** P9 com $u = \mathbf 1$ e $v = x_{\cdot j}$; $\mathbf 1^\top x_{\cdot j} = \sum_i x_{ij} = N\mu_j$ (P3); $\lVert \mathbf 1 \rVert = \sqrt N$; e $\sum_i x_{ij}^2 = N(\mu_j^2 + \sigma_j^2)$, que se obtém abrindo P4: $\sum_i (x_{ij} - \mu_j)^2 = \sum_i x_{ij}^2 - 2\mu_j \sum_i x_{ij} + N\mu_j^2 = \sum_i x_{ij}^2 - N\mu_j^2$.

**Leitura.** Quanto menor $\sigma_j/\mu_j$, mais a coluna da variável aponta na mesma direção que a coluna de 1s. No AP, $\cos\varphi = 0{,}999983$, ou seja, um ângulo de cerca de $0{,}33°$: as duas colunas são quase paralelas. A matriz $\tilde X_{\text{bruta}}$ fica quase sem posto completo, e é difícil separar o efeito de $b$ do efeito de $w_{AP}$.

**Controlo.** No exemplo, $\mu = 2$, $\sigma^2 = 2/3$: $\cos\varphi = 1/\sqrt{1 + (2/3)/4} = 1/\sqrt{7/6} = 0{,}9258$. Diretamente: $\mathbf 1^\top x = 6$, $\lVert \mathbf 1 \rVert = \sqrt 3$, $\lVert x \rVert = \sqrt{14}$, $6/\sqrt{42} = 0{,}9258$. ✓

---

## 2. A definição

Para cada variável explicativa $j = 1, \dots, p$, com os $N$ exemplos de **treino**:

```math
\mu_j = \frac{1}{N}\sum_{i=1}^{N} x_{ij}, \qquad
\sigma_j = \sqrt{\frac{1}{N}\sum_{i=1}^{N}\left(x_{ij} - \mu_j\right)^2}, \qquad
z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}.
```

O desvio-padrão divide por $N$ (`ddof=0` em NumPy/pandas), porque é a média dos quadrados dos desvios do próprio conjunto, e não uma estimativa da população.

**Leitura de $z$.** $z_{ij}$ diz a quantos desvios-padrão a observação está da média: $z > 0$ acima, $z < 0$ abaixo, $z = 0$ exatamente na média. A primeira observação do treino tem $AT = 13{,}70$ °C:

```math
z = \frac{13{,}70 - 19{,}6451}{7{,}4629} = -0{,}7966,
```

isto é, está 0,80 desvios-padrão abaixo da temperatura média.

**Controlo.** No exemplo, $\mu = 2$, $\sigma = \sqrt{2/3} = 0{,}8165$ e $z = (-1{,}2247;\ 0;\ 1{,}2247)$.

---

## 3. Prova: o treino padronizado tem média 0

### T2 · Escrever a média de $z$

**Antes:**
```math
\bar z_j = \frac{1}{N}\sum_{i=1}^{N} z_{ij}
```

**Depois:**
```math
\bar z_j = \frac{1}{N}\sum_{i=1}^{N} \frac{x_{ij} - \mu_j}{\sigma_j}
```

**Porquê.** Substituir a definição de $z_{ij}$ (secção 2).

### T3 · Tirar $1/\sigma_j$ da soma e separar

**Antes:**
```math
\frac{1}{N}\sum_{i=1}^{N} \frac{x_{ij} - \mu_j}{\sigma_j}
```

**Depois:**
```math
\frac{1}{N\sigma_j}\left(\sum_{i=1}^{N} x_{ij} - \sum_{i=1}^{N} \mu_j\right)
```

**Porquê.** $1/\sigma_j$ é constante em $i$ (P2) e a soma separa-se (P1).

### T4 · Usar a definição de média

**Antes:**
```math
\frac{1}{N\sigma_j}\left(\sum_{i=1}^{N} x_{ij} - \sum_{i=1}^{N} \mu_j\right)
```

**Depois:**
```math
\frac{1}{N\sigma_j}\left(N\mu_j - N\mu_j\right) = 0
```

**Porquê.** $\sum_i x_{ij} = N\mu_j$ (P3) e $\sum_{i=1}^N \mu_j = N\mu_j$ (P2).

```math
\boxed{\bar z_j = 0 \quad \text{para } j = 1, \dots, p}
```

**Controlo.** $(-1{,}2247 + 0 + 1{,}2247)/3 = 0$. ✓

---

## 4. Prova: o treino padronizado tem desvio-padrão 1

### T5 · Escrever a variância de $z$ (a média já é 0)

**Antes:**
```math
\frac{1}{N}\sum_{i=1}^{N} (z_{ij} - \bar z_j)^2
```

**Depois:**
```math
\frac{1}{N}\sum_{i=1}^{N} z_{ij}^2 = \frac{1}{N}\sum_{i=1}^{N} \frac{(x_{ij} - \mu_j)^2}{\sigma_j^2}
```

**Porquê.** $\bar z_j = 0$ (secção 3) e definição de $z_{ij}$.

### T6 · Tirar $1/\sigma_j^2$ e usar a definição de variância

**Antes:**
```math
\frac{1}{N}\sum_{i=1}^{N} \frac{(x_{ij} - \mu_j)^2}{\sigma_j^2}
```

**Depois:**
```math
\frac{1}{N\sigma_j^2}\sum_{i=1}^{N} (x_{ij} - \mu_j)^2 = \frac{1}{N\sigma_j^2}\, N\sigma_j^2 = 1
```

**Porquê.** $1/\sigma_j^2$ é constante (P2) e $\sum_i (x_{ij} - \mu_j)^2 = N\sigma_j^2$ (P4).

```math
\boxed{\sigma(z_{\cdot j}) = 1 \quad \text{para } j = 1, \dots, p}
```

Esta prova só funciona com a divisão por $N$ nos dois lados: é por isso que o código usa `ddof=0` tanto no cálculo de $\sigma_j$ como na verificação.

**Controlo.** $(1{,}5 + 0 + 1{,}5)/3 = 1$, porque $1{,}2247^2 = 1{,}5$. ✓

---

## 5. Validação e teste: os mesmos $\mu$ e $\sigma$ do treino

A validação e o teste são padronizados com $\mu_j$ e $\sigma_j$ **do treino**, e não com os seus próprios:

```math
z^{\text{val}}_{ij} = \frac{x^{\text{val}}_{ij} - \mu_j}{\sigma_j}, \qquad z^{\text{teste}}_{ij} = \frac{x^{\text{teste}}_{ij} - \mu_j}{\sigma_j}.
```

**Porquê.** O modelo só pode usar informação que tem no momento do treino. Calcular $\mu$ e $\sigma$ na validação ou no teste seria uma fuga de informação: o teste deixaria de ser um conjunto realmente novo. É o que exige o enunciado (secção 5.3).

**Consequência.** As provas das secções 3 e 4 só valem para o conjunto onde $\mu$ e $\sigma$ foram calculados. Na validação e no teste, a média e o desvio-padrão ficam **perto** de 0 e 1, mas não iguais:

| Conjunto | Médias de $z$ (AT, V, AP, RH) | Desvios-padrão de $z$ |
|---|---|---|
| Treino | 0; 0; 0; 0 | 1; 1; 1; 1 |
| Validação | −0,0292; −0,0412; 0,0061; 0,0016 | 0,9969; 0,9886; 0,9798; 1,0200 |
| Teste | 0,0347; 0,0536; 0,0261; −0,0088 | 0,9924; 0,9822; 0,9739; 1,0206 |

Os desvios são pequenos (médias entre −0,0412 e 0,0536), o que confirma que a divisão ao acaso deu conjuntos parecidos.

---

## 6. A coluna de 1s não é padronizada

A coluna do termo independente é constante: $\tilde X_{i0} = 1$ para todo $i$. Então

```math
\mu_0 = 1, \qquad \sigma_0 = \sqrt{\frac{1}{N}\sum_i (1 - 1)^2} = 0,
```

e $z_{i0} = (1 - 1)/0$ não está definido. Mesmo que se contornasse a divisão por zero, padronizar a coluna de 1s apagá-la-ia (ficaria uma coluna de zeros), e o modelo perderia o termo independente $b$.

Por isso a coluna de 1s é acrescentada **depois** da padronização:

```math
\tilde X_{\text{pad}} = \begin{bmatrix} 1 & z_{11} & z_{12} & z_{13} & z_{14} \\ \vdots & \vdots & \vdots & \vdots & \vdots \\ 1 & z_{N1} & z_{N2} & z_{N3} & z_{N4} \end{bmatrix} \in \mathbb R^{N \times 5}.
```

A resposta PE também não é padronizada: os pesos e as previsões ficam em MW, a unidade que interessa.

---

## 7. Prova: padronizar não muda o modelo, só a sua parametrização

A pergunta natural é: se mudamos as variáveis, mudamos o problema? Não. Mostramos que as duas matrizes geram exatamente as mesmas previsões possíveis.

### T7 · Escrever a previsão com variáveis padronizadas

**Antes:**
```math
\hat y_i = b' + \sum_{j=1}^{p} w'_j\, z_{ij}
```

**Depois:**
```math
\hat y_i = b' + \sum_{j=1}^{p} w'_j\, \frac{x_{ij} - \mu_j}{\sigma_j}
```

**Porquê.** Definição de $z_{ij}$. As plicas ($b'$, $w'_j$) marcam os parâmetros do modelo padronizado.

### T8 · Separar a parte constante da parte que depende de $x$

**Antes:**
```math
b' + \sum_{j=1}^{p} w'_j\, \frac{x_{ij} - \mu_j}{\sigma_j}
```

**Depois:**
```math
\underbrace{\left(b' - \sum_{j=1}^{p} \frac{w'_j\,\mu_j}{\sigma_j}\right)}_{b} + \sum_{j=1}^{p} \underbrace{\frac{w'_j}{\sigma_j}}_{w_j}\, x_{ij}
```

**Porquê.** Abrir cada fração e juntar os termos sem $x_{ij}$ (P1, P2).

**Leitura.** A previsão padronizada é uma previsão bruta com

```math
\boxed{w_j = \frac{w'_j}{\sigma_j}, \qquad b = b' - \sum_{j=1}^{p} \frac{w'_j\,\mu_j}{\sigma_j}}
```

### T9 · Escrever a mudança como uma matriz

**Antes:** as duas fórmulas da caixa acima.

**Depois:**
```math
\theta_{\text{bruto}} = T\,\theta_{\text{pad}}, \qquad
T = \begin{bmatrix}
1 & -\mu_1/\sigma_1 & -\mu_2/\sigma_2 & -\mu_3/\sigma_3 & -\mu_4/\sigma_4 \\
0 & 1/\sigma_1 & 0 & 0 & 0 \\
0 & 0 & 1/\sigma_2 & 0 & 0 \\
0 & 0 & 0 & 1/\sigma_3 & 0 \\
0 & 0 & 0 & 0 & 1/\sigma_4
\end{bmatrix},
\qquad \tilde X_{\text{pad}} = \tilde X_{\text{bruta}}\, T.
```

**Porquê.** A linha 0 de $T$ dá $b$ e as linhas $1$ a $4$ dão $w_j$ (T8). A igualdade $\tilde X_{\text{pad}} = \tilde X_{\text{bruta}} T$ verifica-se coluna a coluna: a coluna 0 de $\tilde X_{\text{bruta}} T$ é $\mathbf 1$, e a coluna $j$ é $-\frac{\mu_j}{\sigma_j}\mathbf 1 + \frac{1}{\sigma_j} x_{\cdot j} = z_{\cdot j}$.

### T10 · Concluir que as previsões e o custo são os mesmos

**Antes:**
```math
\tilde X_{\text{pad}}\,\theta_{\text{pad}}
```

**Depois:**
```math
\tilde X_{\text{bruta}}\, T\, \theta_{\text{pad}} = \tilde X_{\text{bruta}}\, \theta_{\text{bruto}}
```

**Porquê.** T9. $T$ é triangular superior com diagonal $(1, 1/\sigma_1, \dots, 1/\sigma_4)$, toda diferente de zero, logo é invertível (P7).

**Conclusão.** Cada $\theta_{\text{pad}}$ corresponde a exatamente um $\theta_{\text{bruto}}$ com as mesmas previsões, logo com o mesmo custo $J$. Em particular, o mínimo é o mesmo e

```math
\boxed{\theta^*_{\text{bruto}} = T\,\theta^*_{\text{pad}}}
```

**Verificação no CCPP.** Por QR/mínimos quadrados no treino, $`\theta^*_{\text{pad}} = (454{,}408;\ -14{,}8587;\ -2{,}9385;\ 0{,}2864;\ -2{,}3104)`$. Aplicando $T$:

| | $b$ | $w_{AT}$ | $w_V$ | $w_{AP}$ | $w_{RH}$ |
|---|---:|---:|---:|---:|---:|
| $`T\,\theta^*_{\text{pad}}`$ | 469,167879 | −1,991015 | −0,230320 | 0,047897 | −0,159222 |
| $`\theta^*_{\text{bruto}}`$ (calculado à parte) | 469,167879 | −1,991015 | −0,230320 | 0,047897 | −0,159222 |

As duas linhas coincidem em todas as casas decimais. ✓

**Porque é que, então, padronizar importa?** O mínimo é o mesmo, mas o **caminho** do gradiente descendente até ele não é: depende da forma de $J$ à volta do mínimo, que é dada pela Hessiana. É o que a secção seguinte mostra.

---

## 8. Prova: com dados padronizados, a Hessiana é a matriz de correlações

A Hessiana de $J$ é $H = \frac{1}{N}\tilde X^\top \tilde X$ (provado em [`theory_derivation.pt.md`](theory_derivation.pt.md#5-alínea-3-a-hessiana), T15 e T16). A entrada $(j, k)$ é o produto interno das colunas $j$ e $k$ dividido por $N$.

### T11 · Entrada $(0, 0)$: coluna de 1s com ela própria

**Antes:**
```math
H_{00} = \frac{1}{N}\mathbf 1^\top \mathbf 1
```

**Depois:**
```math
H_{00} = \frac{1}{N} \cdot N = 1
```

**Porquê.** $\mathbf 1^\top \mathbf 1 = \sum_i 1 = N$ (P2).

### T12 · Entradas $(0, j)$: coluna de 1s com uma variável padronizada

**Antes:**
```math
H_{0j} = \frac{1}{N}\mathbf 1^\top z_{\cdot j}
```

**Depois:**
```math
H_{0j} = \frac{1}{N}\sum_i z_{ij} = \bar z_j = 0
```

**Porquê.** $\mathbf 1^\top z_{\cdot j} = \sum_i z_{ij}$, e a média é 0 (secção 3).

### T13 · Entradas $(j, k)$, com $j, k \ge 1$

**Antes:**
```math
H_{jk} = \frac{1}{N}\sum_i z_{ij}\, z_{ik}
```

**Depois:**
```math
H_{jk} = \frac{1}{N \sigma_j \sigma_k}\sum_i (x_{ij} - \mu_j)(x_{ik} - \mu_k) = \frac{N\sigma_j\sigma_k\, r_{jk}}{N\sigma_j\sigma_k} = r_{jk}
```

**Porquê.** Definição de $z$, constantes fora da soma (P2) e definição de correlação (P5). Na diagonal, $r_{jj} = 1$ (secção 4).

### T14 · Juntar as entradas

```math
\boxed{H_{\text{pad}} = \begin{bmatrix} 1 & 0 \\ 0 & R \end{bmatrix}}
```

com $R$ a matriz $4 \times 4$ das correlações no treino. No CCPP:

```math
H_{\text{pad}} = \begin{bmatrix}
1 & 0 & 0 & 0 & 0 \\
0 & 1 & 0{,}8456 & -0{,}5029 & -0{,}5407 \\
0 & 0{,}8456 & 1 & -0{,}4121 & -0{,}3096 \\
0 & -0{,}5029 & -0{,}4121 & 1 & 0{,}1020 \\
0 & -0{,}5407 & -0{,}3096 & 0{,}1020 & 1
\end{bmatrix}.
```

**Leitura.**
- A linha e a coluna 0 só têm zeros fora da diagonal: depois de padronizar, o termo independente $b$ fica **desacoplado** dos pesos. O gradiente em $b$ já não interfere com o gradiente em $w$. Foi exatamente esse acoplamento, quase total no AP ($\cos\varphi = 0{,}999983$), que a padronização eliminou.
- Todas as entradas ficam entre −1 e 1 e a diagonal é toda 1: nenhuma direção é milhares de vezes mais íngreme do que outra por causa das unidades.

**Controlo.** No exemplo com uma variável, $z = (-1{,}2247;\ 0;\ 1{,}2247)$: $H_{00} = 1$, $H_{01} = 0$, $H_{11} = 1{,}5 \cdot 2 / 3 = 1$. Logo $H_{\text{pad}} = I$. ✓

---

## 9. Consequência: o número de condição e a taxa de aprendizagem

### T15 · Valores próprios de $H_{\text{pad}}$

**Antes:**
```math
H_{\text{pad}} = \begin{bmatrix} 1 & 0 \\ 0 & R \end{bmatrix}
```

**Depois:**
```math
\mathrm{eig}(H_{\text{pad}}) = \{1\} \cup \mathrm{eig}(R)
```

**Porquê.** Matriz diagonal por blocos (P8).

Como $R$ é uma matriz de correlações, o traço é $\mathrm{tr}(R) = 4$ e a soma dos seus valores próprios é 4. Os valores próprios não podem ficar arbitrariamente longe uns dos outros por causa das unidades; só a **colinearidade** entre variáveis (por exemplo, AT e V com $r = 0{,}8456$) os afasta.

### Os números no CCPP

| | Valores próprios de $H$ | $\lambda_{\min}$ | $\lambda_{\max}$ | $\kappa$ | Limite $\eta < 2/\lambda_{\max}$ |
|---|---|---:|---:|---:|---:|
| Bruto | $2{,}35 \times 10^{-5}$; 9,07; 135,4; 286,7; $1{,}035 \times 10^{6}$ | $2{,}35 \times 10^{-5}$ | $1{,}035 \times 10^{6}$ | $4{,}41 \times 10^{10}$ | $1{,}93 \times 10^{-6}$ |
| Padronizado | 0,1021; 0,5555; 0,9069; 1; 2,4354 | 0,1021 | 2,4354 | 23,84 | 0,821 |

Os valores próprios de $R$ são 0,1021; 0,5555; 0,9069 e 2,4354 (soma 4,0, como previsto em T15), e o 1 extra é o do termo independente.

### O que isto significa para o gradiente descendente

Na [Implementação de GD, SGD e mini-batch](../../README.pt.md#implementação-de-gd-sgd-e-mini-batch) mostrámos que, no GD, o erro em cada direção própria evolui como $`c_{k+1,\,j} = (1 - \eta\lambda_j)\, c_{k,\,j}`$, e que é preciso $\eta < 2/\lambda_{\max}$ para não divergir.

- **Dados brutos.** O $\lambda_{\max} \approx 10^6$ obriga a $\eta < 1{,}93 \times 10^{-6}$. Com esse $\eta$, a direção mais plana ($\lambda_{\min} = 2{,}35 \times 10^{-5}$) encolhe por passo um fator $1 - \eta\lambda_{\min} \approx 1 - 4{,}5 \times 10^{-11}$, na prática 1: o GD não sai do sítio nessa direção.
- **Dados padronizados.** Pode usar-se $\eta$ até 0,82, e a direção mais lenta encolhe por um fator $1 - \eta\lambda_{\min}$ que, com $\eta = 0{,}5$, é $0{,}949$ por passo. Reduzir o erro por $10^{6}$ nessa direção leva cerca de $\ln(10^{-6}) / \ln(1 - 1/\kappa) \approx 322$ iterações (com $\eta = 1/\lambda_{\max}$).

**Geometria.** As curvas de nível de $J$ são elipses com eixos na razão $\sqrt\kappa$: cerca de $2{,}1 \times 10^{5}$ nos dados brutos (vales estreitíssimos, onde o GD oscila de parede em parede) e cerca de 4,9 nos padronizados (elipses quase redondas, onde o gradiente aponta quase para o mínimo).

**Controlo.** No exemplo, $`H_{\text{bruta}} = \frac{1}{3}\begin{bmatrix} 3 & 6 \\ 6 & 14 \end{bmatrix} = \begin{bmatrix} 1 & 2 \\ 2 & 4{,}667 \end{bmatrix}`$, com valores próprios $0{,}120$ e $5{,}546$, logo $\kappa = 46{,}1$. Depois de padronizar, $H_{\text{pad}} = I$ e $\kappa = 1$: o melhor caso possível. ✓

---

## 10. Resumo

| Resultado | Onde |
|---|---|
| A coluna do AP é quase paralela à coluna de 1s ($\cos\varphi = 0{,}999983$), por isso $b$ e $w_{AP}$ estão quase confundidos | T1 |
| O treino padronizado tem média 0 e desvio-padrão 1 em cada variável (com `ddof=0`) | T2 a T6 |
| Validação e teste usam $\mu$ e $\sigma$ do treino; as médias ficam entre −0,0412 e 0,0536 | secção 5 |
| A coluna de 1s não se padroniza ($\sigma_0 = 0$) e a PE fica em MW | secção 6 |
| Padronizar é só uma mudança de parâmetros, $\theta_{\text{bruto}} = T\theta_{\text{pad}}$: mesmas previsões, mesmo mínimo | T7 a T10 |
| Com dados padronizados, $`H = \begin{bmatrix} 1 & 0 \\ 0 & R \end{bmatrix}`$: $b$ desacopla-se dos pesos | T11 a T14 |
| $\kappa$ passa de $4{,}41 \times 10^{10}$ para 23,84, e o limite de $\eta$ de $1{,}93 \times 10^{-6}$ para 0,82 | T15 e secção 9 |

Fontes: [enunciado](../assignment/assignment.pdf), secções 2 e 5.3; Aggarwal [[1]](../../README.pt.md#referências), secções 2.9 (matrizes mal condicionadas) e 4.5.5; [`theory_derivation.pt.md`](theory_derivation.pt.md) (gradiente e Hessiana de $J$).
