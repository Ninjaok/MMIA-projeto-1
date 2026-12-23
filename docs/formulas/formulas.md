# Formulas of the project

[Português](formulas.pt.md)

Formulas used in the [README](../../README.md) of the MMIA-projeto-1 project, numbered in order of appearance. Each entry has an identifier (F01, F02, …), the formula and the README section where it is used.

## Contents

| ID | Formula | README section |
| :---: | --- | --- |
| [F01](#F01) | Pearson correlation coefficient | [Correlations](../../README.md#correlations) |
| [F02](#F02) | 95% prediction band | [Correlation with PE](../../README.md#correlation-with-pe) |
| [F03](#F03) | Sizes of the training, validation and test sets | [Dataset split](../../README.md#dataset-split) |
| [F04](#F04) | Standardisation with the training mean and standard deviation | [Standardisation and matrix X̃](../../README.md#standardisation-and-matrix-x̃) |
| [F05](#F05) | Matrix X̃ and parameter vector θ | [Standardisation and matrix X̃](../../README.md#standardisation-and-matrix-x̃) |
| [F06](#F06) | Cost function J(w, b) | [Theoretical background](../../README.md#theoretical-background) |
| [F07](#F07) | Cost function in matrix form | [Theoretical background](../../README.md#theoretical-background) |
| [F08](#F08) | Partial derivatives of J | [Theoretical background](../../README.md#theoretical-background) |
| [F09](#F09) | Gradient of J with respect to w and b | [Theoretical background](../../README.md#theoretical-background) |
| [F10](#F10) | Expansion of the squared residual | [Theoretical background](../../README.md#theoretical-background) |
| [F11](#F11) | Gradient in matrix form | [Theoretical background](../../README.md#theoretical-background) |
| [F12](#F12) | Hessian of J | [Theoretical background](../../README.md#theoretical-background) |
| [F13](#F13) | Positive semidefinite Hessian | [Theoretical background](../../README.md#theoretical-background) |
| [F14](#F14) | Strict convexity and uniqueness of the minimum | [Theoretical background](../../README.md#theoretical-background) |
| [F15](#F15) | Convexity inequality | [Theoretical background](../../README.md#theoretical-background) |
| [F16](#F16) | Normal equations | [Reference solution θ\*](../../README.md#reference-solution-θ) |
| [F17](#F17) | Solution by QR decomposition | [Reference solution θ\*](../../README.md#reference-solution-θ) |
| [F18](#F18) | Back substitution | [Reference solution θ\*](../../README.md#reference-solution-θ) |
| [F19](#F19) | Expansion of J around θ* | [Reference solution θ\*](../../README.md#reference-solution-θ) |
| [F20](#F20) | Gradient in terms of θ − θ* | [Reference solution θ\*](../../README.md#reference-solution-θ) |
| [F21](#F21) | Condition number and limit of the learning rate | [Reference solution θ\*](../../README.md#reference-solution-θ) |
| [F22](#F22) | Hessian with standardised data | [Reference solution θ\*](../../README.md#reference-solution-θ) |
| [F23](#F23) | Iterations needed as a function of κ | [Conclusions on the reference solution and the conditioning](../../README.md#conclusions-on-the-reference-solution-and-the-conditioning) |
| [F24](#F24) | Gradient of a mini-batch | [Implementation of GD, SGD and mini-batch](../../README.md#implementation-of-gd-sgd-and-mini-batch) |
| [F25](#F25) | Error of GD at each iteration | [Implementation of GD, SGD and mini-batch](../../README.md#implementation-of-gd-sgd-and-mini-batch) |
| [F26](#F26) | Error along the eigendirections of the Hessian | [Implementation of GD, SGD and mini-batch](../../README.md#implementation-of-gd-sgd-and-mini-batch) |
| [F27](#F27) | Convergence condition of GD | [Implementation of GD, SGD and mini-batch](../../README.md#implementation-of-gd-sgd-and-mini-batch) |
| [F28](#F28) | Stopping criteria | [Stopping criteria and metrics](../../README.md#stopping-criteria-and-metrics) |
| [F29](#F29) | Distance to θ* from the gradient norm | [Stopping criteria and metrics](../../README.md#stopping-criteria-and-metrics) |
| [F30](#F30) | Learning rate decay | [Logs and learning rate decay](../../README.md#logs-and-learning-rate-decay) |
| [F31](#F31) | MSE, RMSE and R² metrics | [Evaluation metrics](../../README.md#evaluation-metrics) |
| [F32](#F32) | Unbiased mini-batch gradient | [Mini-batch size](../../README.md#mini-batch-size) |
| [F33](#F33) | Number of updates | [Mini-batch size](../../README.md#mini-batch-size) |
| [F34](#F34) | Initialisations of θ₀ | [Initialisation](../../README.md#initialisation) |
| [F35](#F35) | Iterations as a function of the initialisation | [Initialisation](../../README.md#initialisation) |
| [F36](#F36) | Individual gradients at the minimum | [Learning rate decay](../../README.md#learning-rate-decay) |
| [F37](#F37) | Decay used in the experiments | [Learning rate decay](../../README.md#learning-rate-decay) |
| [F38](#F38) | Units of comparison: epochs, updates and time | [Experimental comparison](../../README.md#experimental-comparison) |
| [F39](#F39) | Statistics of the residuals | [Required results](../../README.md#required-results) |


## Correlations

<a id="F01"></a>

### F01: Pearson correlation coefficient

```math
r_{xy} = \frac{\sum_i (x_i - \bar x)(y_i - \bar y)}{\sqrt{\sum_i (x_i - \bar x)^2}\,\sqrt{\sum_i (y_i - \bar y)^2}}, \qquad -1 \le r_{xy} \le 1.
```

Used in: [Correlations](../../README.md#correlations).


## Correlation with PE

<a id="F02"></a>

### F02: 95% prediction band

```math
\hat y(x) \pm t_{0.975;\,n-2}\; s\, \sqrt{1 + \frac{1}{n} + \frac{(x - \bar x)^2}{S_{xx}}}, \qquad s = \sqrt{\frac{\sum_i (y_i - \hat y_i)^2}{n - 2}}, \qquad S_{xx} = \sum_i (x_i - \bar x)^2,
```

Used in: [Correlation with PE](../../README.md#correlation-with-pe).


## Dataset split

<a id="F03"></a>

### F03: Sizes of the training, validation and test sets

```math
n_{\text{train}} = \mathrm{round}(0.70\, n) = 6698, \qquad n_{\text{val}} = \mathrm{round}(0.15\, n) = 1435, \qquad n_{\text{test}} = n - n_{\text{train}} - n_{\text{val}} = 1435.
```

Used in: [Dataset split](../../README.md#dataset-split).


## Standardisation and matrix X̃

<a id="F04"></a>

### F04: Standardisation with the training mean and standard deviation

```math
\mu_j = \frac{1}{N}\sum_{i=1}^{N} x_{ij}, \qquad \sigma_j = \sqrt{\frac{1}{N}\sum_{i=1}^{N}\left(x_{ij} - \mu_j\right)^2}, \qquad x_{ij}^{\text{std}} = \frac{x_{ij} - \mu_j}{\sigma_j}
```

Used in: [Standardisation and matrix X̃](../../README.md#standardisation-and-matrix-x̃).

<a id="F05"></a>

### F05: Matrix X̃ and parameter vector θ

```math
\tilde X = \begin{bmatrix} 1 & AT_1 & V_1 & AP_1 & RH_1 \\ \vdots & \vdots & \vdots & \vdots & \vdots \\ 1 & AT_N & V_N & AP_N & RH_N \end{bmatrix} \in \mathbb{R}^{N \times 5}, \qquad \theta = \begin{bmatrix} b \\ w_1 \\ w_2 \\ w_3 \\ w_4 \end{bmatrix} \in \mathbb{R}^{5}
```

Used in: [Standardisation and matrix X̃](../../README.md#standardisation-and-matrix-x̃).


## Theoretical background

<a id="F06"></a>

### F06: Cost function J(w, b)

```math
J(w, b) = \frac{1}{2N}\sum_{i=1}^{N}\left(w^\top x_i + b - y_i\right)^2 = \frac{1}{2N}\sum_{i=1}^{N} r_i^2, \qquad r_i = w^\top x_i + b - y_i
```

Used in: [Theoretical background](../../README.md#theoretical-background).

<a id="F07"></a>

### F07: Cost function in matrix form

```math
J(\theta) = \frac{1}{2N}\left\lVert \tilde X\theta - y \right\rVert_2^2
```

Used in: [Theoretical background](../../README.md#theoretical-background).

<a id="F08"></a>

### F08: Partial derivatives of J

```math
\frac{\partial J}{\partial w_j} = \frac{1}{2N}\sum_{i=1}^{N} 2\, r_i\, x_{ij} = \frac{1}{N}\sum_{i=1}^{N} r_i\, x_{ij}, \qquad \frac{\partial J}{\partial b} = \frac{1}{2N}\sum_{i=1}^{N} 2\, r_i = \frac{1}{N}\sum_{i=1}^{N} r_i
```

Used in: [Theoretical background](../../README.md#theoretical-background).

<a id="F09"></a>

### F09: Gradient of J with respect to w and b

```math
\boxed{\nabla_w J(w, b) = \frac{1}{N}\sum_{i=1}^{N} r_i\, x_i, \qquad \frac{\partial J}{\partial b} = \frac{1}{N}\sum_{i=1}^{N} r_i}
```

Used in: [Theoretical background](../../README.md#theoretical-background).

<a id="F10"></a>

### F10: Expansion of the squared residual

```math
\left\lVert \tilde X\theta - y \right\rVert^2 = \theta^\top \tilde X^\top \tilde X\, \theta - 2\, y^\top \tilde X\, \theta + y^\top y
```

Used in: [Theoretical background](../../README.md#theoretical-background).

<a id="F11"></a>

### F11: Gradient in matrix form

```math
\nabla \left\lVert \tilde X\theta - y \right\rVert^2 = 2\tilde X^\top \tilde X\,\theta - 2\tilde X^\top y \qquad\Longrightarrow\qquad \boxed{\nabla J(\theta) = \frac{1}{N}\tilde X^\top\left(\tilde X\theta - y\right)}
```

Used in: [Theoretical background](../../README.md#theoretical-background).

<a id="F12"></a>

### F12: Hessian of J

```math
\boxed{H = \nabla^2 J(\theta) = \frac{1}{N}\tilde X^\top \tilde X}, \qquad H_{jk} = \frac{\partial^2 J}{\partial\theta_j\,\partial\theta_k} = \frac{1}{N}\sum_{i=1}^{N}\tilde x_{ij}\,\tilde x_{ik}
```

Used in: [Theoretical background](../../README.md#theoretical-background).

<a id="F13"></a>

### F13: Positive semidefinite Hessian

```math
v^\top H\, v = \frac{1}{N}\, v^\top\tilde X^\top\tilde X\, v = \frac{1}{N}\,(\tilde X v)^\top(\tilde X v) = \frac{1}{N}\left\lVert \tilde X v \right\rVert_2^2 \;\ge\; 0
```

Used in: [Theoretical background](../../README.md#theoretical-background).

<a id="F14"></a>

### F14: Strict convexity and uniqueness of the minimum

```math
\mathrm{rank}(\tilde X) = 5 \;\Longrightarrow\; v^\top H v > 0 \ \ \forall\, v \ne 0 \;\Longrightarrow\; H \text{ positive definite} \;\Longrightarrow\; J \text{ strictly convex} \;\Longrightarrow\; \theta^* \text{ unique}
```

Used in: [Theoretical background](../../README.md#theoretical-background).

<a id="F15"></a>

### F15: Convexity inequality

```math
J(\theta) \ge J(\theta_0) + \nabla J(\theta_0)^\top (\theta - \theta_0) \quad \text{for any } \theta, \theta_0.
```

Used in: [Theoretical background](../../README.md#theoretical-background).


## Reference solution θ\*

<a id="F16"></a>

### F16: Normal equations

```math
\nabla J(\theta^*) = \frac{1}{N}\tilde X^\top\left(\tilde X\theta^* - y\right) = 0 \;\Longrightarrow\; \tilde X^\top\tilde X\theta^* - \tilde X^\top y = 0 \;\Longrightarrow\; \boxed{\tilde X^\top\tilde X\,\theta^* = \tilde X^\top y}
```

Used in: [Reference solution θ\*](../../README.md#reference-solution-θ).

<a id="F17"></a>

### F17: Solution by QR decomposition

```math
(QR)^\top(QR)\,\theta^* = (QR)^\top y \;\Longrightarrow\; R^\top \underbrace{Q^\top Q}_{=\,I} R\,\theta^* = R^\top Q^\top y \;\Longrightarrow\; R^\top\left(R\theta^* - Q^\top y\right) = 0 \;\Longrightarrow\; \boxed{R\,\theta^* = Q^\top y}
```

Used in: [Reference solution θ\*](../../README.md#reference-solution-θ).

<a id="F18"></a>

### F18: Back substitution

```math
\theta_k = \frac{\left(Q^\top y\right)_k - \sum_{l > k} R_{kl}\,\theta_l}{R_{kk}}, \qquad k = 5, 4, \dots, 1
```

Used in: [Reference solution θ\*](../../README.md#reference-solution-θ).

<a id="F19"></a>

### F19: Expansion of J around θ*

```math
J(\theta^* + d) = \frac{1}{2N}\left\lVert r^* + \tilde X d \right\rVert^2 = \underbrace{\frac{1}{2N}\lVert r^*\rVert^2}_{J(\theta^*)} + \underbrace{d^\top\left(\tfrac{1}{N}\tilde X^\top r^*\right)}_{=\,0} + \frac{1}{2N}\lVert\tilde X d\rVert^2 \;\Longrightarrow\; \boxed{J(\theta^* + d) = J(\theta^*) + \tfrac{1}{2}\, d^\top H\, d}
```

Used in: [Reference solution θ\*](../../README.md#reference-solution-θ).

<a id="F20"></a>

### F20: Gradient in terms of θ − θ*

```math
\boxed{\nabla J(\theta) = H\,(\theta - \theta^*)}
```

Used in: [Reference solution θ\*](../../README.md#reference-solution-θ).

<a id="F21"></a>

### F21: Condition number and limit of the learning rate

```math
\kappa = \frac{\lambda_{\max}}{\lambda_{\min}}, \qquad 0 < \eta < \frac{2}{\lambda_{\max}}, \qquad \frac{\text{major axis}}{\text{minor axis}} = \sqrt{\kappa}
```

Used in: [Reference solution θ\*](../../README.md#reference-solution-θ).

<a id="F22"></a>

### F22: Hessian with standardised data

```math
H_{\text{std}} \approx \begin{bmatrix} 1 & 0 & 0 & 0 & 0 \\ 0 & 1 & 0.8456 & -0.5029 & -0.5407 \\ 0 & 0.8456 & 1 & -0.4121 & -0.3096 \\ 0 & -0.5029 & -0.4121 & 1 & 0.1020 \\ 0 & -0.5407 & -0.3096 & 0.1020 & 1 \end{bmatrix}
```

Used in: [Reference solution θ\*](../../README.md#reference-solution-θ).


## Conclusions on the reference solution and the conditioning

<a id="F23"></a>

### F23: Iterations needed as a function of κ

```math
k = \frac{\ln\left(10^{-6}\right)}{\ln\left(1 - 1/\kappa\right)}: \qquad k_{\text{std}} = \frac{-13.82}{\ln(1 - 1/23.84)} = \frac{-13.82}{-0.0429} \approx 322, \qquad k_{\text{raw}} \approx 4.41 \times 10^{10} \times 13.82 \approx 6 \times 10^{11}
```

Used in: [Conclusions on the reference solution and the conditioning](../../README.md#conclusions-on-the-reference-solution-and-the-conditioning).


## Implementation of GD, SGD and mini-batch

<a id="F24"></a>

### F24: Gradient of a mini-batch

```math
g_{\mathcal{B}}(\theta) = \frac{1}{B}\sum_{i \in \mathcal{B}} \tilde x_i\left(\tilde x_i^\top\theta - y_i\right) = \frac{1}{B}\,\tilde X_{\mathcal{B}}^\top\left(\tilde X_{\mathcal{B}}\theta - y_{\mathcal{B}}\right)
```

Used in: [Implementation of GD, SGD and mini-batch](../../README.md#implementation-of-gd-sgd-and-mini-batch).

<a id="F25"></a>

### F25: Error of GD at each iteration

```math
e_{k+1} = \theta_k - \eta\, H e_k - \theta^* = (I - \eta H)\, e_k
```

Used in: [Implementation of GD, SGD and mini-batch](../../README.md#implementation-of-gd-sgd-and-mini-batch).

<a id="F26"></a>

### F26: Error along the eigendirections of the Hessian

```math
\boxed{c_{k+1,\,j} = (1 - \eta\lambda_j)\, c_{k,\,j}} \qquad\Longrightarrow\qquad c_{k,\,j} = (1 - \eta\lambda_j)^k\, c_{0,\,j}
```

Used in: [Implementation of GD, SGD and mini-batch](../../README.md#implementation-of-gd-sgd-and-mini-batch).

<a id="F27"></a>

### F27: Convergence condition of GD

```math
\boxed{0 < \eta < \frac{2}{\lambda_{\max}}}
```

Used in: [Implementation of GD, SGD and mini-batch](../../README.md#implementation-of-gd-sgd-and-mini-batch).


## Stopping criteria and metrics

<a id="F28"></a>

### F28: Stopping criteria

```math
\left\lvert J(\theta_k) - J(\theta_{k-1}) \right\rvert < \varepsilon_J, \qquad \left\lVert \nabla J(\theta_k) \right\rVert_2 < \varepsilon_g, \qquad k = k_{\max}
```

Used in: [Stopping criteria and metrics](../../README.md#stopping-criteria-and-metrics).

<a id="F29"></a>

### F29: Distance to θ* from the gradient norm

```math
\lVert\nabla J(\theta)\rVert^2 = \lVert H d\rVert^2 = d^\top H^2 d = d^\top V\Lambda^2 V^\top d = \sum_k \lambda_k^2\, c_k^2 \;\ge\; \lambda_{\min}^2\,\lVert d\rVert^2 \qquad\Longrightarrow\qquad \boxed{\lVert\theta - \theta^*\rVert \le \frac{\lVert\nabla J(\theta)\rVert}{\lambda_{\min}}}
```

Used in: [Stopping criteria and metrics](../../README.md#stopping-criteria-and-metrics).


## Logs and learning rate decay

<a id="F30"></a>

### F30: Learning rate decay

```math
\eta_k = \frac{\eta_0}{1 + \gamma k}
```

Used in: [Logs and learning rate decay](../../README.md#logs-and-learning-rate-decay).


## Evaluation metrics

<a id="F31"></a>

### F31: MSE, RMSE and R² metrics

```math
\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}\left(y_i - \hat y_i\right)^2, \qquad \text{RMSE} = \sqrt{\text{MSE}}, \qquad R^2 = 1 - \frac{\sum_i\left(y_i - \hat y_i\right)^2}{\sum_i\left(y_i - \bar y\right)^2}, \qquad \left\lVert\theta - \theta^*\right\rVert_2
```

Used in: [Evaluation metrics](../../README.md#evaluation-metrics).


## Mini-batch size

<a id="F32"></a>

### F32: Unbiased mini-batch gradient

```math
g_{\mathcal{B}}(\theta) = \frac{1}{B}\sum_{i \in \mathcal{B}} \nabla J_i(\theta), \qquad \mathbb{E}\left[g_{\mathcal{B}}(\theta)\right] = \nabla J(\theta)
```

Used in: [Mini-batch size](../../README.md#mini-batch-size).

<a id="F33"></a>

### F33: Number of updates

```math
U = E \cdot \left\lceil \frac{N_{\text{train}}}{B} \right\rceil
```

Used in: [Mini-batch size](../../README.md#mini-batch-size).


## Initialisation

<a id="F34"></a>

### F34: Initialisations of θ₀

```math
\theta_0 = 0, \qquad \theta_0 \sim \mathcal{N}\left(0;\ 0.01^2\, I\right), \qquad \theta_0 \sim \mathcal{N}\left(0;\ 100^2\, I\right)
```

Used in: [Initialisation](../../README.md#initialisation).

<a id="F35"></a>

### F35: Iterations as a function of the initialisation

```math
k \approx \frac{\ln\left(\varepsilon / \lvert c_{0,\min}\rvert\right)}{\ln\left\lvert 1 - \eta\lambda_{\min}\right\rvert}
```

Used in: [Initialisation](../../README.md#initialisation).


## Learning rate decay

<a id="F36"></a>

### F36: Individual gradients at the minimum

```math
\nabla J(\theta^*) = \frac{1}{N}\sum_{i=1}^{N}\nabla J_i(\theta^*) = 0, \qquad \nabla J_i(\theta^*) = \tilde x_i\, r_i^* \ne 0
```

Used in: [Learning rate decay](../../README.md#learning-rate-decay).

<a id="F37"></a>

### F37: Decay used in the experiments

```math
\eta_k = \frac{\eta_0}{1 + \gamma k}, \qquad \eta_0 = 0.01, \qquad \gamma \in \lbrace 0;\ 0.1;\ 0.5 \rbrace
```

Used in: [Learning rate decay](../../README.md#learning-rate-decay).


## Experimental comparison

<a id="F38"></a>

### F38: Units of comparison: epochs, updates and time

```math
\text{epochs } E, \qquad \text{updates } U = E\left\lceil N/B \right\rceil, \qquad \text{time } t \approx U \cdot c(B)
```

Used in: [Experimental comparison](../../README.md#experimental-comparison).


## Required results

<a id="F39"></a>

### F39: Statistics of the residuals

```math
e_i = \hat y_i - y_i, \qquad \bar e = \frac{1}{n}\sum_{i=1}^{n} e_i, \qquad s_e = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(e_i - \bar e\right)^2}
```

Used in: [Required results](../../README.md#required-results).
