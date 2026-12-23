# Cálculos numéricos, conta a conta

[English](calculations.md)

Contas numéricas que sustentam os resultados do [README](../../README.pt.md), a partir da [Solução de referência θ\*](../../README.pt.md#solução-de-referência-θ). O README apresenta os resultados e as fórmulas; este documento mostra como se chega a cada número. As fórmulas estão no catálogo [`formulas.pt.md`](formulas.pt.md) e são citadas pelo identificador (F16, F21, …).

Todos os valores vêm de uma execução de [`gd_ccpp.pt.py`](../../gd_ccpp.pt.py) (divisão com a semente 42, experiências com as sementes 0 a 4). Os valores intermédios estão arredondados; as contas foram feitas com todas as casas decimais, por isso pode haver diferenças na última casa mostrada. Os tempos de execução mudam de execução para execução e de máquina para máquina; os restantes valores repetem-se.

## Índice

1. [Solução de referência](#1-solução-de-referência)
2. [Hessiana e condicionamento](#2-hessiana-e-condicionamento)
3. [Implementação](#3-implementação)
4. [Taxa de aprendizagem](#4-taxa-de-aprendizagem)
5. [Dimensão do mini-batch](#5-dimensão-do-mini-batch)
6. [Inicialização](#6-inicialização)
7. [Decaimento da taxa de aprendizagem](#7-decaimento-da-taxa-de-aprendizagem)
8. [Comparação experimental](#8-comparação-experimental)
9. [Resíduos no teste](#9-resíduos-no-teste)

## 1. Solução de referência

A ordem dos parâmetros é sempre $\theta = (b,\ w_{AT},\ w_V,\ w_{AP},\ w_{RH})$, e os dados são os do treino padronizado ($N = 6698$).

### 1.1 Matriz R e lado direito

A decomposição `np.linalg.qr` de $\tilde X$ dá:

```math
R = \begin{bmatrix} -81{,}8413 & 0 & 0 & 0 & 0 \\ 0 & 81{,}8413 & 69{,}2066 & -41{,}1562 & -44{,}2545 \\ 0 & 0 & 43{,}6858 & 2{,}0145 & 22{,}6419 \\ 0 & 0 & 0 & 70{,}7115 & -16{,}7431 \\ 0 & 0 & 0 & 0 & 62{,}8216 \end{bmatrix}, \qquad Q^\top y = \begin{bmatrix} -37\,189{,}3497 \\ -1328{,}9613 \\ -180{,}1064 \\ 58{,}9343 \\ -145{,}1419 \end{bmatrix}
```

- $\lvert R_{11}\rvert = 81{,}8413 = \sqrt{6698}$: a primeira coluna de $\tilde X$ só tem 1s, e a sua norma é $\sqrt{N}$.
- O resto da primeira linha de $R$ é 0, porque as colunas padronizadas têm média 0 e são perpendiculares à coluna de 1s.
- $R_{22} = 81{,}8413$ também: a coluna do AT padronizado tem $\sum_i z_i^2 = N$ (variância 1).
- O sinal negativo de $R_{11}$ vem do método de Householder usado pelo NumPy. Trocar o sinal de uma coluna de $Q$ e da linha correspondente de $R$ não muda o produto $QR$ nem $`\theta^*`$.
- $`(Q^\top y)_1 = -\sqrt{N}\,\bar y = -81{,}8413 \times 454{,}408 = -37\,189{,}35`$, porque a primeira coluna de $Q$ é a coluna de 1s normalizada.

### 1.2 Substituição regressiva

O sistema $R\theta = Q^\top y$ resolve-se da última linha para a primeira (F18):

| Linha | Conta | Resultado |
| :---: | --- | --- |
| 5 | $w_{RH} = -145{,}1419 / 62{,}8216$ | $-2{,}3104$ |
| 4 | $w_{AP} = \big(58{,}9343 - (-16{,}7431)(-2{,}3104)\big) / 70{,}7115 = (58{,}9343 - 38{,}6828) / 70{,}7115$ | $0{,}2864$ |
| 3 | $`w_V = \big(-180{,}1064 - [\,2{,}0145 \times 0{,}2864 + 22{,}6419 \times (-2{,}3104)\,]\big) / 43{,}6858 = (-180{,}1064 + 51{,}7344) / 43{,}6858`$ | $-2{,}9385$ |
| 2 | $`w_{AT} = \big(-1328{,}9613 - [\,69{,}2066 \times (-2{,}9385) - 41{,}1562 \times 0{,}2864 - 44{,}2545 \times (-2{,}3104)\,]\big) / 81{,}8413 = (-1328{,}9613 + 112{,}9077) / 81{,}8413`$ | $-14{,}8587$ |
| 1 | $`b = -37\,189{,}3497 / (-81{,}8413)`$ (os outros $R_{1j}$ são 0) | $454{,}408$ |

```math
\theta^* = (454{,}408;\ -14{,}8587;\ -2{,}9385;\ 0{,}2864;\ -2{,}3104)
```

As somas entre parênteses retos foram calculadas com todas as casas decimais; com os valores arredondados da tabela, diferem na quarta casa. O resultado é o mesmo vetor que `np.linalg.solve(R, Qt_y)` e `np.linalg.lstsq` devolvem. Como a primeira linha de $R$ só tem $R_{11}$, $`b^* = (Q^\top y)_1 / R_{11} = \bar y`$: o termo independente é a média da PE no treino.

### 1.3 Previsão da primeira linha do treino

A primeira linha do treino tem AT = 13,70 °C, V = 43,22 cm Hg, AP = 1012,01 mbar, RH = 71,57 % e PE = 463,99 MW.

| Variável | Padronização $z = (x - \mu)/\sigma$ | $z$ | Parcela $`w\,z`$ |
| --- | --- | ---: | ---: |
| AT | $(13{,}70 - 19{,}6451) / 7{,}4629$ | $-0{,}7966$ | $-14{,}8587 \times (-0{,}7966) = 11{,}837$ |
| V | $(43{,}22 - 54{,}2820) / 12{,}7584$ | $-0{,}8670$ | $-2{,}9385 \times (-0{,}8670) = 2{,}548$ |
| AP | $(1012{,}01 - 1013{,}2302) / 5{,}9794$ | $-0{,}2041$ | $0{,}2864 \times (-0{,}2041) = -0{,}058$ |
| RH | $(71{,}57 - 73{,}3246) / 14{,}5105$ | $-0{,}1209$ | $-2{,}3104 \times (-0{,}1209) = 0{,}279$ |

```math
\hat y_1 = 454{,}408 + 11{,}837 + 2{,}548 - 0{,}058 + 0{,}279 = 469{,}01\ \text{MW}, \qquad r_1 = \hat y_1 - y_1 = 469{,}01 - 463{,}99 = 5{,}02\ \text{MW}
```

### 1.4 Pesos em unidades originais

Padronizar não muda o modelo, só a forma de o escrever ([prova](../derivations/standardisation_derivation.pt.md#7-prova-padronizar-não-muda-o-modelo-só-a-sua-parametrização)). Os pesos em unidades originais são os pesos padronizados a dividir pelo desvio-padrão de cada variável:

| Variável | Conta | Peso bruto |
| --- | --- | ---: |
| AT | $-14{,}8587 / 7{,}4629$ | $-1{,}9910$ MW por °C |
| V | $-2{,}9385 / 12{,}7584$ | $-0{,}2303$ MW por cm Hg |
| AP | $0{,}2864 / 5{,}9794$ | $0{,}0479$ MW por mbar |
| RH | $-2{,}3104 / 14{,}5105$ | $-0{,}1592$ MW por ponto de % |

O termo independente bruto é $`b - \sum_j w_j\,\mu_j/\sigma_j = 454{,}408 - (-39{,}114 - 12{,}502 + 48{,}531 - 11{,}675) = 469{,}17`$. Os cinco valores coincidem com o $`\theta^*`$ calculado diretamente nos dados brutos, $(469{,}1679;\ -1{,}9910;\ -0{,}2303;\ 0{,}0479;\ -0{,}1592)$.

### 1.5 Custo e erro no treino

```math
J(\theta^*) = 10{,}2788, \qquad \text{MSE} = 2\,J(\theta^*) = 20{,}5577, \qquad \text{RMSE} = \sqrt{20{,}5577} = 4{,}5341\ \text{MW}
```

O MSE é o dobro de $J$ por causa do fator $\frac{1}{2}$ de $J$. A distância inicial com $\theta_0 = 0$ é $`\lVert\theta^*\rVert = 454{,}67`$, quase toda no termo independente (454,41). Na validação, o RMSE de $`\theta^*`$ é 4,7388 MW, cerca de 1,04 % da PE média do treino ($4{,}7388 / 454{,}41$).

## 2. Hessiana e condicionamento

### 2.1 Número de condição, passo máximo e forma das curvas de nível

Com os valores próprios de $H = \frac{1}{N}\tilde X^\top\tilde X$ (F21):

| | Padronizado | Bruto |
| --- | --- | --- |
| $\lambda_{\min}$ | $0{,}1021$ | $2{,}3466 \times 10^{-5}$ |
| $\lambda_{\max}$ | $2{,}4354$ | $1{,}0354 \times 10^{6}$ |
| $\kappa = \lambda_{\max}/\lambda_{\min}$ | $2{,}4354 / 0{,}1021 = 23{,}84$ | $1{,}0354 \times 10^{6} / 2{,}3466 \times 10^{-5} = 4{,}41 \times 10^{10}$ |
| $\eta_{\max} = 2/\lambda_{\max}$ | $2 / 2{,}4354 = 0{,}821$ | $2 / 1{,}0354 \times 10^{6} = 1{,}93 \times 10^{-6}$ |
| $\sqrt{\kappa}$ (razão entre eixos das elipses) | $4{,}88$ | $2{,}10 \times 10^{5}$ |
| $1/\lambda_{\min}$ (F29) | $9{,}79$ | $4{,}26 \times 10^{4}$ |

$\sqrt{\kappa}$ é também o número de condição de $\tilde X$. Resolver por QR trabalha com $\kappa(\tilde X) = 2{,}10 \times 10^{5}$; formar $\tilde X^\top\tilde X$ trabalharia com $\kappa = 4{,}41 \times 10^{10}$. Com cerca de 16 algarismos significativos, isso pode custar, no pior caso, 5 algarismos com QR e 10 com as equações normais.

### 2.2 Origem dos valores próprios extremos

**$\lambda_{\max}$ bruto.** A entrada da Hessiana bruta ligada ao AP é

```math
H_{44} = \frac{1}{N}\sum_i AP_i^2 = \mu_{AP}^2 + \sigma_{AP}^2 = 1013{,}2302^2 + 5{,}9794^2 = 1\,026\,635 + 36 = 1\,026\,671 \approx 1{,}03 \times 10^{6}
```

O vetor próprio de $\lambda_{\max} = 1{,}0354 \times 10^{6}$ tem 0,996 na componente do AP: a curvatura máxima é quase só a do AP. É um pouco maior do que $H_{44}$ porque o AP também se cruza com as outras colunas.

**$\lambda_{\min}$ bruto.** O vetor próprio é $(1;\ -0{,}0007;\ 0{,}0001;\ -0{,}0010;\ -0{,}0001)$, quase só $b$, com uma pequena componente de sinal contrário em $w_{AP}$. Como o AP vale cerca de 1013 em todas as linhas, subir $b$ e descer $w_{AP}$ na proporção certa deixa as previsões quase iguais. No corte $(b, w_{AP})$ dos gráficos 3D, a Hessiana reduz-se a

```math
H_2 = \begin{bmatrix} 1 & \mu_{AP} \\ \mu_{AP} & \mu_{AP}^2 + \sigma_{AP}^2 \end{bmatrix} = \begin{bmatrix} 1 & 1013{,}23 \\ 1013{,}23 & 1\,026\,671 \end{bmatrix}
```

cujo vetor próprio pequeno tem $w_{AP} / b \approx -1/1013$: é a direção do fundo da ravina, em que subir $b$ em 1013 e descer $w_{AP}$ em 1 quase não muda $J$.

**$\lambda_{\min}$ padronizado.** O vetor próprio é $(0;\ -0{,}768;\ 0{,}574;\ -0{,}138;\ -0{,}249)$: AT e V variam em sentidos opostos. Duas variáveis com correlação $\rho$ formam o bloco $`\begin{bmatrix} 1 & \rho \\ \rho & 1 \end{bmatrix}`$, de valores próprios $1 \pm \rho$. Com $\rho = 0{,}8456$ (AT e V no treino), $1 - \rho = 0{,}154$; as correlações com AP e RH baixam este valor para 0,1021.

**$\lambda_{\max}$ padronizado.** O vetor próprio é $(0;\ 0{,}615;\ 0{,}560;\ -0{,}403;\ -0{,}381)$: AT e V no mesmo sentido, contra AP e RH. Do bloco de AT e V viria $1 + \rho = 1{,}846$; as outras correlações sobem-no para 2,4354.

**$\lambda = 1$.** É a direção de $b$, $(1;\ 0;\ 0;\ 0;\ 0)$, separada das outras porque a coluna de 1s é perpendicular às colunas padronizadas.

### 2.3 Iterações necessárias

Com $\eta = 1/\lambda_{\max}$, o erro na direção mais plana encolhe por $1 - 1/\kappa$ em cada iteração. Reduzi-lo $10^{6}$ vezes exige (F23):

```math
k = \frac{\ln\left(10^{-6}\right)}{\ln\left(1 - 1/\kappa\right)}
```

- **Padronizado:** $\ln(1 - 1/23{,}84) = \ln(0{,}95806) = -0{,}04285$, logo $k = -13{,}8155 / -0{,}04285 = 322{,}5$, cerca de 320 iterações.
- **Bruto:** $1/\kappa = 2{,}27 \times 10^{-11}$ e $\ln(1 - x) \approx -x$ para $x$ pequeno, logo $k \approx 13{,}8155 \times 4{,}41 \times 10^{10} = 6{,}1 \times 10^{11}$ iterações.

Com o maior passo permitido nos dados brutos, $\eta = 1{,}93 \times 10^{-6}$, o fator na direção mais plana é $1 - \eta\lambda_{\min} = 1 - 1{,}93 \times 10^{-6} \times 2{,}35 \times 10^{-5} = 1 - 4{,}5 \times 10^{-11}$.

### 2.4 Valores de J nas janelas dos gráficos 3D

No corte em que só variam $b$ e $w_{AP}$, a expansão exata (F19) dá $`J(\theta^* + d) = J(\theta^*) + \frac{1}{2}\,d^\top H_2\,d`$, com $d = (d_b,\ d_{AP})$.

- **Padronizado:** $H_2 = I$, porque a coluna de 1s e a do AP padronizado são perpendiculares e têm a mesma escala. Fica $`J = J(\theta^*) + \frac{1}{2}(d_b^2 + d_{AP}^2)`$: as curvas de nível são círculos. No canto da janela, $d = (20;\ 20)$: $J = 10{,}28 + \frac{1}{2}(400 + 400) = 410{,}28$, o máximo calculado na grelha.
- **Bruto:** no canto $d = (300;\ 0{,}3)$,
  ```math
  \tfrac{1}{2}\left(300^2 + 2 \times 1013{,}23 \times 300 \times 0{,}3 + 1\,026\,671 \times 0{,}3^2\right) = \tfrac{1}{2}\left(90\,000 + 182\,381 + 92\,400\right) = 182\,391,
  ```
  logo $`J = 182\,401`$, o máximo da grelha. No canto oposto, $d = (300;\ -0{,}3)$, os dois termos grandes quase se anulam: $`\frac{1}{2}(90\,000 - 182\,381 + 92\,400) = 9{,}5`$ e $J \approx 19{,}8$, quase o mínimo. É ao longo dessa diagonal que corre o fundo da ravina.

## 3. Implementação

### 3.1 Cortes de J em θ = 0

Em $\theta = 0$, o gradiente é $\nabla J(0) = (-454{,}41;\ 16{,}24;\ 14{,}91;\ -8{,}73;\ -6{,}66)$. Nos dados padronizados, $H_{kk} = 1$, por isso o corte do parâmetro $k$ é $`\Delta J(t) = g_k\,t + \frac{1}{2}t^2`$, com mínimo em $t = -g_k$ e profundidade $-g_k^2/2$:

| Parâmetro | $g_k$ | Mínimo do corte | Profundidade | Valor em $`\theta^*`$ |
| --- | ---: | ---: | ---: | ---: |
| $b$ | $-454{,}41$ | $454{,}41$ | $`-103\,243`$ | $454{,}41$ |
| $w_{AT}$ | $16{,}24$ | $-16{,}24$ | $-131{,}8$ | $-14{,}86$ |
| $w_V$ | $14{,}91$ | $-14{,}91$ | $-111{,}1$ | $-2{,}94$ |
| $w_{AP}$ | $-8{,}73$ | $8{,}73$ | $-38{,}1$ | $0{,}29$ |
| $w_{RH}$ | $-6{,}66$ | $6{,}66$ | $-22{,}2$ | $-2{,}31$ |

A componente de $b$ é $454{,}41 / 16{,}24 = 28$ vezes a maior das outras, e o seu corte é $`103\,243 / 131{,}8 = 783`$ vezes mais profundo. Nos pesos, $`g_k = -\frac{1}{N}\sum_i y_i z_{ik} = -\sigma_{PE}\, r_k`$, em que $\sigma_{PE} = 17{,}11$ MW e $r_k$ é a correlação da variável com a PE no treino. Cada mínimo de corte é, por isso, o declive de uma regressão com uma só variável; $`\theta^*`$ difere porque as variáveis estão correlacionadas entre si.

### 3.2 Primeiro teste do GD

Com $\eta = 0{,}5$, os fatores $1 - \eta\lambda_j$ (F26) para $\lambda = (0{,}1021;\ 0{,}5555;\ 0{,}9069;\ 1;\ 2{,}4354)$ são $(0{,}9489;\ 0{,}7222;\ 0{,}5466;\ 0{,}5;\ -0{,}2177)$. O erro inicial $`e_0 = \theta_0 - \theta^* = -\theta^*`$, escrito nas direções próprias, é $c_0 = V^\top e_0 = (-10{,}26;\ 5{,}20;\ 1{,}47;\ 454{,}41;\ 10{,}02)$.

- **Direção de $b$** ($\lambda = 1$, fator 0,5): $454{,}41 \times 0{,}5^{40} = 4{,}1 \times 10^{-10}$ ao fim de 40 épocas.
- **Direção de $\lambda_{\max}$** (fator $-0{,}2177$): a componente troca de sinal em cada época e encolhe.
- **Direção de $\lambda_{\min}$** (fator 0,9489): $0{,}9489^{200} = 2{,}8 \times 10^{-5}$, logo $10{,}26 \times 2{,}8 \times 10^{-5} = 2{,}87 \times 10^{-4}$ ao fim de 200 épocas.

A recursão prevê $`\lVert\theta_{200} - \theta^*\rVert = 2{,}8698 \times 10^{-4}`$, e o valor medido é o mesmo em dez algarismos significativos. O custo que falta é $`\frac{1}{2}\lambda_{\min}c^2 = \frac{1}{2} \times 0{,}1021 \times (2{,}87 \times 10^{-4})^2 = 4{,}2 \times 10^{-9}`$, a diferença medida entre $`J(\theta_{200}) = 10{,}278831673`$ e $`J(\theta^*) = 10{,}278831669`$.

### 3.3 Teste com mini-batches

Com $\eta = 0{,}01$ e 20 épocas:

- **GD:** os fatores são $1 - 0{,}01\lambda = (0{,}99898;\ 0{,}99444;\ 0{,}99093;\ 0{,}99;\ 0{,}97565)$. Quase todo o erro inicial está na direção de $b$ (454,41 de 454,67), onde cada passo o reduz 1 %: $454{,}41 \times 0{,}99^{20} = 371{,}7$. As outras direções encolhem mais devagar e somam o resto: a recursão dá $\lVert e_{20}\rVert = 371{,}88$ e $`J = 69\,134{,}6`$, os valores medidos.
- **Atualizações:** GD $20 \times 1 = 20$; mini-batch $20 \times \lceil 6698/32\rceil = 20 \times 210 = 4200$; SGD $`20 \times 6698 = 133\,960`$, cerca de 32 vezes as do mini-batch.
- **Distância do SGD a $`\theta^*`$, época a época:** 0,82; 0,80; 1,18; 0,31; 0,26; 1,28; 0,88; 0,70; 0,80; 0,67; 0,48; 0,27; 0,57; 0,32; 0,60; 0,90; 0,61; 0,99; 0,44; 1,17. Depois da primeira época, a distância oscila entre 0,26 e 1,28 sem tendência para descer.

### 3.4 Critérios de paragem

- **Ligação entre os dois critérios.** Num passo de GD, $`\theta_{k+1} - \theta_k = -\eta\,\nabla J(\theta_k)`$, e a expansão de Taylor de primeira ordem dá $`J(\theta_k) - J(\theta_{k+1}) \approx \eta\,\lVert\nabla J(\theta_k)\rVert^2`$. Logo, $\Delta J < \varepsilon_J$ corresponde a $\lVert\nabla J\rVert \lesssim \sqrt{\varepsilon_J/\eta} = \sqrt{10^{-6}/0{,}5} = 1{,}41 \times 10^{-3}$.
- **Distância garantida pelo gradiente** (F29): $`\lVert\theta - \theta^*\rVert \le \varepsilon_g / \lambda_{\min} = 10^{-3} / 0{,}1021 = 0{,}0098`$. A distância medida, na época 133, foi 0,00962.
- **Risco do critério de J com passos pequenos:** com $\eta = 10^{-4}$, $\lVert\nabla J\rVert \approx \sqrt{10^{-6}/10^{-4}} = 0{,}1$ quando o treino para, e a distância a $`\theta^*`$ pode chegar a $0{,}1 / 0{,}1021 = 0{,}98$.
- **Escala de $\varepsilon_J$:** perto do mínimo, $10^{-6} / 10{,}28 \approx 10^{-7}$ do valor de $J$.

### 3.5 Divergência nos dados brutos

Com $\eta = 0{,}01$, o fator na direção de $\lambda_{\max}$ é $`1 - 0{,}01 \times 1\,035\,379 = -10\,352{,}8`$. Como a parte de $J$ que vem dessa direção é $\frac{1}{2}\lambda_{\max}c^2$, $J$ é multiplicado pelo quadrado do fator, $`10\,352{,}8^2 = 1{,}0718 \times 10^{8}`$, em cada época. As razões medidas foram $J_1 / J_0 = 1{,}0705 \times 10^{8}$ e $J_2 / J_1 = 1{,}0718 \times 10^{8}$.

## 4. Taxa de aprendizagem

### 4.1 Fator de contração por direção

No GD com dados padronizados, o erro em cada direção própria é multiplicado por $1 - \eta\lambda$ em cada época (F26). O maior valor absoluto decide a convergência:

| $\eta$ | $1 - \eta\lambda_{\min}$ | $1 - \eta\lambda_{\max}$ | Maior $\lvert 1 - \eta\lambda\rvert$ | Leitura |
| ---: | ---: | ---: | ---: | --- |
| $0{,}001$ | $0{,}99990$ | $0{,}99756$ | $0{,}99990$ | quase parado |
| $0{,}01$ | $0{,}99898$ | $0{,}97565$ | $0{,}99898$ | lento |
| $0{,}1$ | $0{,}98979$ | $0{,}75646$ | $0{,}98979$ | converge |
| $0{,}5$ | $0{,}94893$ | $-0{,}21772$ | $0{,}94893$ | converge depressa |
| $0{,}8$ | $0{,}91829$ | $-0{,}94835$ | $0{,}94835$ | converge, a trocar de sinal na direção de $\lambda_{\max}$ |
| $1{,}0$ | $0{,}89786$ | $-1{,}43543$ | $1{,}43543$ | diverge |

O $\eta$ que torna o maior fator o mais pequeno possível é $2/(\lambda_{\min} + \lambda_{\max}) = 2 / 2{,}5375 = 0{,}788$, com fator $(\kappa - 1)/(\kappa + 1) = 22{,}84 / 24{,}84 = 0{,}920$. O $\eta = 0{,}8$ da grelha está muito perto deste ótimo.

Com $\eta = 0{,}001$, a direção de $b$ (fator 0,999) domina: ao fim de 300 épocas sobra $454{,}41 \times 0{,}999^{300} = 336{,}6$. Como este erro está todo no termo independente, as previsões ficam desviadas cerca de 337 MW em todas as linhas, e o RMSE de validação, 336,8 MW, é praticamente a distância a $`\theta^*`$.

### 4.2 Crescimento de J quando o GD diverge

Com $\eta = 1{,}0$, a componente do erro na direção de $\lambda_{\max}$ é multiplicada por $-1{,}4354$ em cada época, e a parte de $J$ que lhe corresponde por $1{,}4354^2 = 2{,}0605$. Essa parte começa em $\frac{1}{2}\lambda_{\max}c_0^2 = \frac{1}{2} \times 2{,}4354 \times 10{,}018^2 = 122{,}2$. Ao fim de 300 épocas:

```math
122{,}2 \times 2{,}0605^{300} = 122{,}2 \times 10^{300 \times 0{,}31397} = 122{,}2 \times 1{,}55 \times 10^{94} = 1{,}9 \times 10^{96}
```

O valor medido foi $1{,}89 \times 10^{96}$.

### 4.3 Dados brutos

- **Limite:** $\eta < 1{,}93 \times 10^{-6}$. Com $\eta = 2 \times 10^{-6}$, o fator na direção de $\lambda_{\max}$ é $1 - 2 \times 10^{-6} \times 1{,}0354 \times 10^{6} = -1{,}071$, de módulo maior do que 1: as três variantes divergem.
- **Porque é que $b$ não sai de 0:** a direção de $\lambda_{\min}$ é praticamente a de $b$. Com $\eta = 10^{-6}$, o fator por época é $1 - 10^{-6} \times 2{,}35 \times 10^{-5} = 1 - 2{,}35 \times 10^{-11}$. Em 300 épocas, a componente do erro nessa direção diminui só cerca de $7 \times 10^{-9}$ em termos relativos. O GD termina com $b = 0{,}0004$ e a distância a $`\theta^*`$ passa de 469,1722 para 469,1718.
- **Porque é que $J$ desce na mesma:** a direção de $\lambda_{\max}$ é quase só a do AP e converge depressa (fator $1 - 10^{-6} \times 1{,}0354 \times 10^{6} = -0{,}035$). O GD termina com $w_{AP} = 0{,}4464$, e $0{,}4464 \times 1013{,}23 = 452{,}3$ MW, quase a média da PE: o AP, que vale cerca de 1013 em todas as linhas, faz o papel do termo independente. $J$ desce de 103 390 para 114, mas $\theta$ fica longe de $`\theta^*`$.

## 5. Dimensão do mini-batch

Com $E = 100$ épocas e $N_{\text{treino}} = 6698$, o número de atualizações é $`U = E\,\lceil N/B\rceil`$ (F33):

| $B$ | $\lceil 6698/B\rceil$ | $U$ | Tempo médio (s) | Tempo por atualização |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6698 | 669 800 | 2,114 | 3,2 µs |
| 8 | 838 | 83 800 | 0,277 | 3,3 µs |
| 32 | 210 | 21 000 | 0,073 | 3,5 µs |
| 128 | 53 | 5300 | 0,025 | 4,7 µs |
| 6698 | 1 | 100 | 0,0094 | 94 µs |

Até $B = 128$, uma atualização custa quase o mesmo, porque o tempo vai sobretudo para o ciclo em Python e não para as contas. Uma atualização do GD usa 6698 vezes mais linhas e custa só cerca de 30 vezes mais, porque as contas são vetorizadas.

## 6. Inicialização

Para o GD com $\eta = 0{,}5$, o número de épocas até parar depende do erro inicial na direção de $\lambda_{\min}$, a mais lenta (F35). As componentes do erro inicial nessa direção são:

| Inicialização | $`\lVert\theta_0 - \theta^*\rVert`$ | Componente na direção de $\lambda_{\min}$ | $J(\theta_0)$ | Épocas até parar |
| --- | ---: | ---: | ---: | ---: |
| zeros | 454,67 | $-10{,}258$ | 103 389,71 | 127 |
| pequena | 454,67 | $-10{,}253$ | 103 389,24 | 127 |
| grande | 449,93 | $48{,}515$ | 102 088,07 | 157 |

Como o fator nessa direção é 0,94893, cada época reduz o erro por $-\ln(0{,}94893) = 0{,}05242$ em escala logarítmica. A inicialização grande parte com um erro $48{,}515 / 10{,}258 = 4{,}73$ vezes maior nessa direção e precisa de mais

```math
\frac{\ln(48{,}515 / 10{,}258)}{0{,}05242} = \frac{1{,}5538}{0{,}05242} = 29{,}6 \approx 30\ \text{épocas},
```

que são exatamente as 30 medidas ($157 - 127$). A inicialização pequena tem quase o mesmo erro do que a de zeros nessa direção e para na mesma época.

A inicialização grande parte de um $J$ mais baixo porque $`J(\theta_0) = J(\theta^*) + \frac{1}{2}\sum_j \lambda_j c_{0,j}^2`$ é dominado pela direção de $b$, e o seu $b_0 = 12{,}57$ reduz essa componente de 454,41 para 441,84: $`\frac{1}{2} \times 454{,}41^2 = 103\,243`$ desce para $`\frac{1}{2} \times 441{,}84^2 = 97\,609`$, mais do que o aumento nas outras direções.

No mini-batch, para cada semente, as três inicializações terminam com $\theta$ que diferem no máximo $1{,}2 \times 10^{-4}$ em cada componente. No SGD, as três terminam exatamente no mesmo $\theta$, em vírgula flutuante: ao fim de 40 épocas, a diferença inicial desapareceu por completo.

## 7. Decaimento da taxa de aprendizagem

Com $\eta_k = \eta_0 / (1 + \gamma k)$ e $\eta_0 = 0{,}01$, nas épocas $k = 0, \dots, 39$ (F37):

| $\gamma$ | $\eta_1$ | $\eta_{39}$ (última época) | $J$ final (média ± desvio) | $`\lVert\theta - \theta^*\rVert`$ |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0,01 | 0,01 | 10,5587 ± 0,1938 | 0,618 |
| 0,1 | 0,00909 | 0,00204 | 10,3131 ± 0,0162 | 0,248 |
| 0,5 | 0,00667 | 0,00049 | 10,2839 ± 0,0027 | 0,085 |

Na época 0, os três usam $\eta = 0{,}01$, por isso a descida inicial é igual. Na última época, o passo é 4,9 vezes ($\gamma = 0{,}1$) e 20,5 vezes ($\gamma = 0{,}5$) menor, e a distância a $`\theta^*`$ é 2,5 e 7,3 vezes menor do que com $\eta$ constante. A soma $\sum_k \eta_k = \eta_0 \sum_k 1/(1 + \gamma k)$ cresce como a série harmónica e não tem limite, por isso o passo acumulado nunca se esgota.

## 8. Comparação experimental

| Variante | Épocas | Atualizações por época | $U$ | Tempo médio (s) | Tempo por atualização |
| --- | ---: | ---: | ---: | ---: | ---: |
| GD | 127 | 1 | 127 | 0,012 | 94 µs |
| Mini-batch ($B = 32$) | 150 | 210 | 31 500 | 0,114 | 3,6 µs |
| SGD ($B = 1$) | 60 | 6698 | 401 880 | 1,339 | 3,3 µs |

O SGD demorou $1{,}339 / 0{,}012 \approx 112$ vezes o tempo do GD e o mini-batch $0{,}114 / 0{,}012 \approx 9{,}6$ vezes. Uma atualização do GD custa cerca de 28 vezes uma do SGD. Os tempos variam alguns por cento entre execuções, mas a ordem de grandeza mantém-se.

## 9. Resíduos no teste

Com $n = 1435$ e $e_i = \hat y_i - y_i$ (F39):

| Estatística | Valor |
| --- | ---: |
| Média $\bar e$ | 0,0063 MW |
| Desvio-padrão $s_e$ (a dividir por $n$) | 4,4831 MW |
| Desvio-padrão (a dividir por $n - 1$, o do boxplot) | 4,4847 MW |
| Mediana | 0,25 MW |
| Q1 e Q3 | −3,18 e 3,03 MW |
| Mínimo e máximo | −16,75 e 23,25 MW |
| Assimetria | −0,06 |
| Curtose em excesso | 0,37 |
| Resíduos a menos de $2s_e$ da média | 96,2 % (95,4 % numa normal) |
| Resíduos a menos de $3s_e$ da média | 99,5 % (99,7 % numa normal) |

Como $\text{RMSE}^2 = \bar e^2 + s_e^2$, o RMSE de teste é $\sqrt{0{,}0063^2 + 4{,}4831^2} = 4{,}4831$ MW: com média quase nula, o desvio-padrão dos resíduos e o RMSE coincidem.

**Resíduo médio por intervalo de previsão.** Agrupando os resíduos pelo valor previsto:

| Previsão $\hat y$ (MW) | Observações | Resíduo médio (MW) |
| --- | ---: | ---: |
| abaixo de 435 | 210 | −2,22 |
| 435 a 445 | 319 | 1,02 |
| 445 a 455 | 280 | 1,11 |
| 455 a 465 | 174 | 0,75 |
| 465 a 475 | 276 | −0,03 |
| 475 ou mais | 176 | −1,60 |

O modelo subestima a PE nos extremos ($\hat y < y$, resíduo negativo) e sobrestima-a no meio. Uma parábola ajustada aos resíduos em função de $\hat y$ tem coeficiente de segundo grau negativo ($-0{,}0051$), o que confirma a curvatura.

**Observado vs previsto.** A correlação entre $y$ e $\hat y$ no teste é 0,9643, e $0{,}9643^2 = 0{,}930$ coincide com o $R^2$ de teste, 0,9298.
