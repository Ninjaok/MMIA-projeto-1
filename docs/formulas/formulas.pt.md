# Fórmulas do projeto

[English](formulas.md)

Fórmulas usadas no [README](../../README.pt.md) do projeto MMIA-projeto-1, numeradas pela ordem em que aparecem. Cada entrada tem um identificador (F01, F02, …), a fórmula e a secção do README onde é usada.

## Índice

| ID | Fórmula | Secção do README |
| :---: | --- | --- |
| [F01](#f01-coeficiente-de-correlação-de-pearson) | Coeficiente de correlação de Pearson | [Correlações](../../README.pt.md#correlações) |
| [F02](#f02-banda-de-predição-de-95-) | Banda de predição de 95 % | [Correlação com a PE](../../README.pt.md#correlação-com-a-pe) |
| [F03](#f03-tamanhos-dos-conjuntos-de-treino-validação-e-teste) | Tamanhos dos conjuntos de treino, validação e teste | [Divisão do dataset](../../README.pt.md#divisão-do-dataset) |
| [F04](#f04-padronização-com-a-média-e-o-desvio-padrão-do-treino) | Padronização com a média e o desvio-padrão do treino | [Padronização e matriz X̃](../../README.pt.md#padronização-e-matriz-x̃) |
| [F05](#f05-matriz-x̃-e-vetor-de-parâmetros-θ) | Matriz X̃ e vetor de parâmetros θ | [Padronização e matriz X̃](../../README.pt.md#padronização-e-matriz-x̃) |
| [F06](#f06-função-de-custo-jw-b) | Função de custo J(w, b) | [Fundamentação teórica](../../README.pt.md#fundamentação-teórica) |
| [F07](#f07-função-de-custo-na-forma-matricial) | Função de custo na forma matricial | [Fundamentação teórica](../../README.pt.md#fundamentação-teórica) |
| [F08](#f08-derivadas-parciais-de-j) | Derivadas parciais de J | [Fundamentação teórica](../../README.pt.md#fundamentação-teórica) |
| [F09](#f09-gradiente-de-j-em-relação-a-w-e-b) | Gradiente de J em relação a w e b | [Fundamentação teórica](../../README.pt.md#fundamentação-teórica) |
| [F10](#f10-expansão-do-quadrado-do-resíduo) | Expansão do quadrado do resíduo | [Fundamentação teórica](../../README.pt.md#fundamentação-teórica) |
| [F11](#f11-gradiente-na-forma-matricial) | Gradiente na forma matricial | [Fundamentação teórica](../../README.pt.md#fundamentação-teórica) |
| [F12](#f12-hessiana-de-j) | Hessiana de J | [Fundamentação teórica](../../README.pt.md#fundamentação-teórica) |
| [F13](#f13-hessiana-semidefinida-positiva) | Hessiana semidefinida positiva | [Fundamentação teórica](../../README.pt.md#fundamentação-teórica) |
| [F14](#f14-convexidade-estrita-e-unicidade-do-mínimo) | Convexidade estrita e unicidade do mínimo | [Fundamentação teórica](../../README.pt.md#fundamentação-teórica) |
| [F15](#f15-desigualdade-de-convexidade) | Desigualdade de convexidade | [Fundamentação teórica](../../README.pt.md#fundamentação-teórica) |
| [F16](#f16-equações-normais) | Equações normais | [Solução de referência θ\*](../../README.pt.md#solução-de-referência-θ) |
| [F17](#f17-resolução-por-decomposição-qr) | Resolução por decomposição QR | [Solução de referência θ\*](../../README.pt.md#solução-de-referência-θ) |
| [F18](#f18-substituição-regressiva) | Substituição regressiva | [Solução de referência θ\*](../../README.pt.md#solução-de-referência-θ) |
| [F19](#f19-expansão-de-j-em-torno-de-θ) | Expansão de J em torno de θ* | [Solução de referência θ\*](../../README.pt.md#solução-de-referência-θ) |
| [F20](#f20-gradiente-em-função-de-θ--θ) | Gradiente em função de θ − θ* | [Solução de referência θ\*](../../README.pt.md#solução-de-referência-θ) |
| [F21](#f21-número-de-condição-e-limite-da-taxa-de-aprendizagem) | Número de condição e limite da taxa de aprendizagem | [Solução de referência θ\*](../../README.pt.md#solução-de-referência-θ) |
| [F22](#f22-hessiana-com-dados-padronizados) | Hessiana com dados padronizados | [Solução de referência θ\*](../../README.pt.md#solução-de-referência-θ) |
| [F23](#f23-iterações-necessárias-em-função-de-κ) | Iterações necessárias em função de κ | [Conclusões da solução de referência e do condicionamento](../../README.pt.md#conclusões-da-solução-de-referência-e-do-condicionamento) |
| [F24](#f24-gradiente-de-um-mini-batch) | Gradiente de um mini-batch | [Implementação de GD, SGD e mini-batch](../../README.pt.md#implementação-de-gd-sgd-e-mini-batch) |
| [F25](#f25-erro-do-gd-a-cada-iteração) | Erro do GD a cada iteração | [Implementação de GD, SGD e mini-batch](../../README.pt.md#implementação-de-gd-sgd-e-mini-batch) |
| [F26](#f26-erro-nas-direções-próprias-da-hessiana) | Erro nas direções próprias da Hessiana | [Implementação de GD, SGD e mini-batch](../../README.pt.md#implementação-de-gd-sgd-e-mini-batch) |
| [F27](#f27-condição-de-convergência-do-gd) | Condição de convergência do GD | [Implementação de GD, SGD e mini-batch](../../README.pt.md#implementação-de-gd-sgd-e-mini-batch) |
| [F28](#f28-critérios-de-paragem) | Critérios de paragem | [Critérios de paragem e métricas](../../README.pt.md#critérios-de-paragem-e-métricas) |
| [F29](#f29-distância-a-θ-a-partir-da-norma-do-gradiente) | Distância a θ* a partir da norma do gradiente | [Critérios de paragem e métricas](../../README.pt.md#critérios-de-paragem-e-métricas) |
| [F30](#f30-decaimento-da-taxa-de-aprendizagem) | Decaimento da taxa de aprendizagem | [Registos e decaimento da taxa de aprendizagem](../../README.pt.md#registos-e-decaimento-da-taxa-de-aprendizagem) |
| [F31](#f31-métricas-mse-rmse-e-r²) | Métricas MSE, RMSE e R² | [Métricas de avaliação](../../README.pt.md#métricas-de-avaliação) |
| [F32](#f32-gradiente-do-mini-batch-não-enviesado) | Gradiente do mini-batch não enviesado | [Dimensão do mini-batch](../../README.pt.md#dimensão-do-mini-batch) |
| [F33](#f33-número-de-atualizações) | Número de atualizações | [Dimensão do mini-batch](../../README.pt.md#dimensão-do-mini-batch) |
| [F34](#f34-inicializações-de-θ₀) | Inicializações de θ₀ | [Inicialização](../../README.pt.md#inicialização) |
| [F35](#f35-iterações-em-função-da-inicialização) | Iterações em função da inicialização | [Inicialização](../../README.pt.md#inicialização) |
| [F36](#f36-gradientes-individuais-no-mínimo) | Gradientes individuais no mínimo | [Decaimento da taxa de aprendizagem](../../README.pt.md#decaimento-da-taxa-de-aprendizagem) |
| [F37](#f37-decaimento-usado-nas-experiências) | Decaimento usado nas experiências | [Decaimento da taxa de aprendizagem](../../README.pt.md#decaimento-da-taxa-de-aprendizagem) |
| [F38](#f38-unidades-de-comparação-épocas-atualizações-e-tempo) | Unidades de comparação: épocas, atualizações e tempo | [Comparação experimental](../../README.pt.md#comparação-experimental) |
| [F39](#f39-estatísticas-dos-resíduos) | Estatísticas dos resíduos | [Resultados obrigatórios](../../README.pt.md#resultados-obrigatórios) |


## Correlações

### F01: Coeficiente de correlação de Pearson

```math
r_{xy} = \frac{\sum_i (x_i - \bar x)(y_i - \bar y)}{\sqrt{\sum_i (x_i - \bar x)^2}\,\sqrt{\sum_i (y_i - \bar y)^2}}, \qquad -1 \le r_{xy} \le 1.
```

Usada em: [Correlações](../../README.pt.md#correlações).


## Correlação com a PE

### F02: Banda de predição de 95 %

```math
\hat y(x) \pm t_{0{,}975;\,n-2}\; s\, \sqrt{1 + \frac{1}{n} + \frac{(x - \bar x)^2}{S_{xx}}}, \qquad s = \sqrt{\frac{\sum_i (y_i - \hat y_i)^2}{n - 2}}, \qquad S_{xx} = \sum_i (x_i - \bar x)^2,
```

Usada em: [Correlação com a PE](../../README.pt.md#correlação-com-a-pe).


## Divisão do dataset

### F03: Tamanhos dos conjuntos de treino, validação e teste

```math
n_{\text{treino}} = \mathrm{round}(0{,}70\, n) = 6698, \qquad n_{\text{validação}} = \mathrm{round}(0{,}15\, n) = 1435, \qquad n_{\text{teste}} = n - n_{\text{treino}} - n_{\text{validação}} = 1435.
```

Usada em: [Divisão do dataset](../../README.pt.md#divisão-do-dataset).


## Padronização e matriz X̃

### F04: Padronização com a média e o desvio-padrão do treino

```math
\mu_j = \frac{1}{N}\sum_{i=1}^{N} x_{ij}, \qquad \sigma_j = \sqrt{\frac{1}{N}\sum_{i=1}^{N}\left(x_{ij} - \mu_j\right)^2}, \qquad x_{ij}^{\text{pad}} = \frac{x_{ij} - \mu_j}{\sigma_j}
```

Usada em: [Padronização e matriz X̃](../../README.pt.md#padronização-e-matriz-x̃).

### F05: Matriz X̃ e vetor de parâmetros θ

```math
\tilde X = \begin{bmatrix} 1 & AT_1 & V_1 & AP_1 & RH_1 \\ \vdots & \vdots & \vdots & \vdots & \vdots \\ 1 & AT_N & V_N & AP_N & RH_N \end{bmatrix} \in \mathbb{R}^{N \times 5}, \qquad \theta = \begin{bmatrix} b \\ w_1 \\ w_2 \\ w_3 \\ w_4 \end{bmatrix} \in \mathbb{R}^{5}
```

Usada em: [Padronização e matriz X̃](../../README.pt.md#padronização-e-matriz-x̃).


## Fundamentação teórica

### F06: Função de custo J(w, b)

```math
J(w, b) = \frac{1}{2N}\sum_{i=1}^{N}\left(w^\top x_i + b - y_i\right)^2 = \frac{1}{2N}\sum_{i=1}^{N} r_i^2, \qquad r_i = w^\top x_i + b - y_i
```

Usada em: [Fundamentação teórica](../../README.pt.md#fundamentação-teórica).

### F07: Função de custo na forma matricial

```math
J(\theta) = \frac{1}{2N}\left\lVert \tilde X\theta - y \right\rVert_2^2
```

Usada em: [Fundamentação teórica](../../README.pt.md#fundamentação-teórica).

### F08: Derivadas parciais de J

```math
\frac{\partial J}{\partial w_j} = \frac{1}{2N}\sum_{i=1}^{N} 2\, r_i\, x_{ij} = \frac{1}{N}\sum_{i=1}^{N} r_i\, x_{ij}, \qquad \frac{\partial J}{\partial b} = \frac{1}{2N}\sum_{i=1}^{N} 2\, r_i = \frac{1}{N}\sum_{i=1}^{N} r_i
```

Usada em: [Fundamentação teórica](../../README.pt.md#fundamentação-teórica).

### F09: Gradiente de J em relação a w e b

```math
\boxed{\nabla_w J(w, b) = \frac{1}{N}\sum_{i=1}^{N} r_i\, x_i, \qquad \frac{\partial J}{\partial b} = \frac{1}{N}\sum_{i=1}^{N} r_i}
```

Usada em: [Fundamentação teórica](../../README.pt.md#fundamentação-teórica).

### F10: Expansão do quadrado do resíduo

```math
\left\lVert \tilde X\theta - y \right\rVert^2 = \theta^\top \tilde X^\top \tilde X\, \theta - 2\, y^\top \tilde X\, \theta + y^\top y
```

Usada em: [Fundamentação teórica](../../README.pt.md#fundamentação-teórica).

### F11: Gradiente na forma matricial

```math
\nabla \left\lVert \tilde X\theta - y \right\rVert^2 = 2\tilde X^\top \tilde X\,\theta - 2\tilde X^\top y \qquad\Longrightarrow\qquad \boxed{\nabla J(\theta) = \frac{1}{N}\tilde X^\top\left(\tilde X\theta - y\right)}
```

Usada em: [Fundamentação teórica](../../README.pt.md#fundamentação-teórica).

### F12: Hessiana de J

```math
\boxed{H = \nabla^2 J(\theta) = \frac{1}{N}\tilde X^\top \tilde X}, \qquad H_{jk} = \frac{\partial^2 J}{\partial\theta_j\,\partial\theta_k} = \frac{1}{N}\sum_{i=1}^{N}\tilde x_{ij}\,\tilde x_{ik}
```

Usada em: [Fundamentação teórica](../../README.pt.md#fundamentação-teórica).

### F13: Hessiana semidefinida positiva

```math
v^\top H\, v = \frac{1}{N}\, v^\top\tilde X^\top\tilde X\, v = \frac{1}{N}\,(\tilde X v)^\top(\tilde X v) = \frac{1}{N}\left\lVert \tilde X v \right\rVert_2^2 \;\ge\; 0
```

Usada em: [Fundamentação teórica](../../README.pt.md#fundamentação-teórica).

### F14: Convexidade estrita e unicidade do mínimo

```math
\mathrm{rank}(\tilde X) = 5 \;\Longrightarrow\; v^\top H v > 0 \ \ \forall\, v \ne 0 \;\Longrightarrow\; H \text{ definida positiva} \;\Longrightarrow\; J \text{ estritamente convexa} \;\Longrightarrow\; \theta^* \text{ único}
```

Usada em: [Fundamentação teórica](../../README.pt.md#fundamentação-teórica).

### F15: Desigualdade de convexidade

```math
J(\theta) \ge J(\theta_0) + \nabla J(\theta_0)^\top (\theta - \theta_0) \quad \text{para quaisquer } \theta, \theta_0.
```

Usada em: [Fundamentação teórica](../../README.pt.md#fundamentação-teórica).


## Solução de referência θ\*

### F16: Equações normais

```math
\nabla J(\theta^*) = \frac{1}{N}\tilde X^\top\left(\tilde X\theta^* - y\right) = 0 \;\Longrightarrow\; \tilde X^\top\tilde X\theta^* - \tilde X^\top y = 0 \;\Longrightarrow\; \boxed{\tilde X^\top\tilde X\,\theta^* = \tilde X^\top y}
```

Usada em: [Solução de referência θ\*](../../README.pt.md#solução-de-referência-θ).

### F17: Resolução por decomposição QR

```math
(QR)^\top(QR)\,\theta^* = (QR)^\top y \;\Longrightarrow\; R^\top \underbrace{Q^\top Q}_{=\,I} R\,\theta^* = R^\top Q^\top y \;\Longrightarrow\; R^\top\left(R\theta^* - Q^\top y\right) = 0 \;\Longrightarrow\; \boxed{R\,\theta^* = Q^\top y}
```

Usada em: [Solução de referência θ\*](../../README.pt.md#solução-de-referência-θ).

### F18: Substituição regressiva

```math
\theta_k = \frac{\left(Q^\top y\right)_k - \sum_{l > k} R_{kl}\,\theta_l}{R_{kk}}, \qquad k = 5, 4, \dots, 1
```

Usada em: [Solução de referência θ\*](../../README.pt.md#solução-de-referência-θ).

### F19: Expansão de J em torno de θ*

```math
J(\theta^* + d) = \frac{1}{2N}\left\lVert r^* + \tilde X d \right\rVert^2 = \underbrace{\frac{1}{2N}\lVert r^*\rVert^2}_{J(\theta^*)} + \underbrace{d^\top\left(\tfrac{1}{N}\tilde X^\top r^*\right)}_{=\,0} + \frac{1}{2N}\lVert\tilde X d\rVert^2 \;\Longrightarrow\; \boxed{J(\theta^* + d) = J(\theta^*) + \tfrac{1}{2}\, d^\top H\, d}
```

Usada em: [Solução de referência θ\*](../../README.pt.md#solução-de-referência-θ).

### F20: Gradiente em função de θ − θ*

```math
\boxed{\nabla J(\theta) = H\,(\theta - \theta^*)}
```

Usada em: [Solução de referência θ\*](../../README.pt.md#solução-de-referência-θ).

### F21: Número de condição e limite da taxa de aprendizagem

```math
\kappa = \frac{\lambda_{\max}}{\lambda_{\min}}, \qquad 0 < \eta < \frac{2}{\lambda_{\max}}, \qquad \frac{\text{eixo maior}}{\text{eixo menor}} = \sqrt{\kappa}
```

Usada em: [Solução de referência θ\*](../../README.pt.md#solução-de-referência-θ).

### F22: Hessiana com dados padronizados

```math
H_{\text{pad}} \approx \begin{bmatrix} 1 & 0 & 0 & 0 & 0 \\ 0 & 1 & 0{,}8456 & -0{,}5029 & -0{,}5407 \\ 0 & 0{,}8456 & 1 & -0{,}4121 & -0{,}3096 \\ 0 & -0{,}5029 & -0{,}4121 & 1 & 0{,}1020 \\ 0 & -0{,}5407 & -0{,}3096 & 0{,}1020 & 1 \end{bmatrix}
```

Usada em: [Solução de referência θ\*](../../README.pt.md#solução-de-referência-θ).


## Conclusões da solução de referência e do condicionamento

### F23: Iterações necessárias em função de κ

```math
k = \frac{\ln\left(10^{-6}\right)}{\ln\left(1 - 1/\kappa\right)}: \qquad k_{\text{pad}} = \frac{-13{,}82}{\ln(1 - 1/23{,}84)} = \frac{-13{,}82}{-0{,}0429} \approx 322, \qquad k_{\text{bruto}} \approx 4{,}41 \times 10^{10} \times 13{,}82 \approx 6 \times 10^{11}
```

Usada em: [Conclusões da solução de referência e do condicionamento](../../README.pt.md#conclusões-da-solução-de-referência-e-do-condicionamento).


## Implementação de GD, SGD e mini-batch

### F24: Gradiente de um mini-batch

```math
g_{\mathcal{B}}(\theta) = \frac{1}{B}\sum_{i \in \mathcal{B}} \tilde x_i\left(\tilde x_i^\top\theta - y_i\right) = \frac{1}{B}\,\tilde X_{\mathcal{B}}^\top\left(\tilde X_{\mathcal{B}}\theta - y_{\mathcal{B}}\right)
```

Usada em: [Implementação de GD, SGD e mini-batch](../../README.pt.md#implementação-de-gd-sgd-e-mini-batch).

### F25: Erro do GD a cada iteração

```math
e_{k+1} = \theta_k - \eta\, H e_k - \theta^* = (I - \eta H)\, e_k
```

Usada em: [Implementação de GD, SGD e mini-batch](../../README.pt.md#implementação-de-gd-sgd-e-mini-batch).

### F26: Erro nas direções próprias da Hessiana

```math
\boxed{c_{k+1,\,j} = (1 - \eta\lambda_j)\, c_{k,\,j}} \qquad\Longrightarrow\qquad c_{k,\,j} = (1 - \eta\lambda_j)^k\, c_{0,\,j}
```

Usada em: [Implementação de GD, SGD e mini-batch](../../README.pt.md#implementação-de-gd-sgd-e-mini-batch).

### F27: Condição de convergência do GD

```math
\boxed{0 < \eta < \frac{2}{\lambda_{\max}}}
```

Usada em: [Implementação de GD, SGD e mini-batch](../../README.pt.md#implementação-de-gd-sgd-e-mini-batch).


## Critérios de paragem e métricas

### F28: Critérios de paragem

```math
\left\lvert J(\theta_k) - J(\theta_{k-1}) \right\rvert < \varepsilon_J, \qquad \left\lVert \nabla J(\theta_k) \right\rVert_2 < \varepsilon_g, \qquad k = k_{\max}
```

Usada em: [Critérios de paragem e métricas](../../README.pt.md#critérios-de-paragem-e-métricas).

### F29: Distância a θ* a partir da norma do gradiente

```math
\lVert\nabla J(\theta)\rVert^2 = \lVert H d\rVert^2 = d^\top H^2 d = d^\top V\Lambda^2 V^\top d = \sum_k \lambda_k^2\, c_k^2 \;\ge\; \lambda_{\min}^2\,\lVert d\rVert^2 \qquad\Longrightarrow\qquad \boxed{\lVert\theta - \theta^*\rVert \le \frac{\lVert\nabla J(\theta)\rVert}{\lambda_{\min}}}
```

Usada em: [Critérios de paragem e métricas](../../README.pt.md#critérios-de-paragem-e-métricas).


## Registos e decaimento da taxa de aprendizagem

### F30: Decaimento da taxa de aprendizagem

```math
\eta_k = \frac{\eta_0}{1 + \gamma k}
```

Usada em: [Registos e decaimento da taxa de aprendizagem](../../README.pt.md#registos-e-decaimento-da-taxa-de-aprendizagem).


## Métricas de avaliação

### F31: Métricas MSE, RMSE e R²

```math
\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}\left(y_i - \hat y_i\right)^2, \qquad \text{RMSE} = \sqrt{\text{MSE}}, \qquad R^2 = 1 - \frac{\sum_i\left(y_i - \hat y_i\right)^2}{\sum_i\left(y_i - \bar y\right)^2}, \qquad \left\lVert\theta - \theta^*\right\rVert_2
```

Usada em: [Métricas de avaliação](../../README.pt.md#métricas-de-avaliação).


## Dimensão do mini-batch

### F32: Gradiente do mini-batch não enviesado

```math
g_{\mathcal{B}}(\theta) = \frac{1}{B}\sum_{i \in \mathcal{B}} \nabla J_i(\theta), \qquad \mathbb{E}\left[g_{\mathcal{B}}(\theta)\right] = \nabla J(\theta)
```

Usada em: [Dimensão do mini-batch](../../README.pt.md#dimensão-do-mini-batch).

### F33: Número de atualizações

```math
U = E \cdot \left\lceil \frac{N_{\text{treino}}}{B} \right\rceil
```

Usada em: [Dimensão do mini-batch](../../README.pt.md#dimensão-do-mini-batch).


## Inicialização

### F34: Inicializações de θ₀

```math
\theta_0 = 0, \qquad \theta_0 \sim \mathcal{N}\left(0;\ 0{,}01^2\, I\right), \qquad \theta_0 \sim \mathcal{N}\left(0;\ 100^2\, I\right)
```

Usada em: [Inicialização](../../README.pt.md#inicialização).

### F35: Iterações em função da inicialização

```math
k \approx \frac{\ln\left(\varepsilon / \lvert c_{0,\min}\rvert\right)}{\ln\left\lvert 1 - \eta\lambda_{\min}\right\rvert}
```

Usada em: [Inicialização](../../README.pt.md#inicialização).


## Decaimento da taxa de aprendizagem

### F36: Gradientes individuais no mínimo

```math
\nabla J(\theta^*) = \frac{1}{N}\sum_{i=1}^{N}\nabla J_i(\theta^*) = 0, \qquad \nabla J_i(\theta^*) = \tilde x_i\, r_i^* \ne 0
```

Usada em: [Decaimento da taxa de aprendizagem](../../README.pt.md#decaimento-da-taxa-de-aprendizagem).

### F37: Decaimento usado nas experiências

```math
\eta_k = \frac{\eta_0}{1 + \gamma k}, \qquad \eta_0 = 0{,}01, \qquad \gamma \in \lbrace 0;\ 0{,}1;\ 0{,}5 \rbrace
```

Usada em: [Decaimento da taxa de aprendizagem](../../README.pt.md#decaimento-da-taxa-de-aprendizagem).


## Comparação experimental

### F38: Unidades de comparação: épocas, atualizações e tempo

```math
\text{épocas } E, \qquad \text{atualizações } U = E\left\lceil N/B \right\rceil, \qquad \text{tempo } t \approx U \cdot c(B)
```

Usada em: [Comparação experimental](../../README.pt.md#comparação-experimental).


## Resultados obrigatórios

### F39: Estatísticas dos resíduos

```math
e_i = \hat y_i - y_i, \qquad \bar e = \frac{1}{n}\sum_{i=1}^{n} e_i, \qquad s_e = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(e_i - \bar e\right)^2}
```

Usada em: [Resultados obrigatórios](../../README.pt.md#resultados-obrigatórios).
