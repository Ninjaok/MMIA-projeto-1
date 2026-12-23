# Numerical calculations, step by step

[Português](calculations.pt.md)

Numerical calculations behind the results of the [README](../../README.md), from the [Reference solution θ\*](../../README.md#reference-solution-θ) onwards. The README presents the results and the formulas; this document shows how each number is obtained. The formulas are in the catalogue [`formulas.md`](formulas.md) and are cited by identifier (F16, F21, …). All values come from a run of [`gd_ccpp.py`](../../gd_ccpp.py) (split with seed 42, experiments with seeds 0 to 4). Intermediate values are rounded; the calculations were made with all decimal places, so the last digit shown may differ. Running times change from run to run and from machine to machine; the other values repeat.

## Contents

1. [Reference solution](#1-reference-solution)
2. [Hessian and conditioning](#2-hessian-and-conditioning)
3. [Implementation](#3-implementation)
4. [Learning rate](#4-learning-rate)
5. [Mini-batch size](#5-mini-batch-size)
6. [Initialisation](#6-initialisation)
7. [Learning rate decay](#7-learning-rate-decay)
8. [Experimental comparison](#8-experimental-comparison)
9. [Test residuals](#9-test-residuals)

## 1. Reference solution

The order of the parameters is always $\theta = (b,\ w_{AT},\ w_V,\ w_{AP},\ w_{RH})$, and the data is the standardised training set ($N = 6698$).

### 1.1 Matrix R and right-hand side

The decomposition `np.linalg.qr` of $\tilde X$ gives:

```math
R = \begin{bmatrix} -81.8413 & 0 & 0 & 0 & 0 \\ 0 & 81.8413 & 69.2066 & -41.1562 & -44.2545 \\ 0 & 0 & 43.6858 & 2.0145 & 22.6419 \\ 0 & 0 & 0 & 70.7115 & -16.7431 \\ 0 & 0 & 0 & 0 & 62.8216 \end{bmatrix}, \qquad Q^\top y = \begin{bmatrix} -37,189.3497 \\ -1328.9613 \\ -180.1064 \\ 58.9343 \\ -145.1419 \end{bmatrix}
```

- $\lvert R_{11}\rvert = 81.8413 = \sqrt{6698}$: the first column of $\tilde X$ holds only 1s, and its norm is $\sqrt{N}$.
- The rest of the first row of $R$ is 0, because the standardised columns have mean 0 and are perpendicular to the column of 1s.
- $R_{22} = 81.8413$ too: the column of standardised AT has $\sum_i z_i^2 = N$ (variance 1).
- The negative sign of $R_{11}$ comes from the Householder method used by NumPy. Flipping the sign of a column of $Q$ and of the matching row of $R$ changes neither the product $QR$ nor $`\theta^*`$.
- $`(Q^\top y)_1 = -\sqrt{N}\,\bar y = -81.8413 \times 454.408 = -37{,}189.35`$, because the first column of $Q$ is the normalised column of 1s.

### 1.2 Back substitution

The system $R\theta = Q^\top y$ is solved from the last row to the first (F18):

| Row | Calculation | Result |
| :---: | --- | --- |
| 5 | $w_{RH} = -145.1419 / 62.8216$ | $-2.3104$ |
| 4 | $w_{AP} = \big(58.9343 - (-16.7431)(-2.3104)\big) / 70.7115 = (58.9343 - 38.6828) / 70.7115$ | $0.2864$ |
| 3 | $`w_V = \big(-180.1064 - [\,2.0145 \times 0.2864 + 22.6419 \times (-2.3104)\,]\big) / 43.6858 = (-180.1064 + 51.7344) / 43.6858`$ | $-2.9385$ |
| 2 | $`w_{AT} = \big(-1328.9613 - [\,69.2066 \times (-2.9385) - 41.1562 \times 0.2864 - 44.2545 \times (-2.3104)\,]\big) / 81.8413 = (-1328.9613 + 112.9077) / 81.8413`$ | $-14.8587$ |
| 1 | $`b = -37{,}189.3497 / (-81.8413)`$ (the other $R_{1j}$ are 0) | $454.408$ |

```math
\theta^* = (454.408;\ -14.8587;\ -2.9385;\ 0.2864;\ -2.3104)
```

The sums inside square brackets were computed with all decimal places; with the rounded values of the table they differ in the fourth place. The result is the same vector that `np.linalg.solve(R, Qt_y)` and `np.linalg.lstsq` return. Since the first row of $R$ only has $R_{11}$, $`b^* = (Q^\top y)_1 / R_{11} = \bar y`$: the intercept is the mean of PE in the training set.

### 1.3 Prediction for the first training row

The first training row has AT = 13.70 °C, V = 43.22 cm Hg, AP = 1012.01 mbar, RH = 71.57% and PE = 463.99 MW.

| Variable | Standardisation $z = (x - \mu)/\sigma$ | $z$ | Term $`w\,z`$ |
| --- | --- | ---: | ---: |
| AT | $(13.70 - 19.6451) / 7.4629$ | $-0.7966$ | $-14.8587 \times (-0.7966) = 11.837$ |
| V | $(43.22 - 54.2820) / 12.7584$ | $-0.8670$ | $-2.9385 \times (-0.8670) = 2.548$ |
| AP | $(1012.01 - 1013.2302) / 5.9794$ | $-0.2041$ | $0.2864 \times (-0.2041) = -0.058$ |
| RH | $(71.57 - 73.3246) / 14.5105$ | $-0.1209$ | $-2.3104 \times (-0.1209) = 0.279$ |

```math
\hat y_1 = 454.408 + 11.837 + 2.548 - 0.058 + 0.279 = 469.01\ \text{MW}, \qquad r_1 = \hat y_1 - y_1 = 469.01 - 463.99 = 5.02\ \text{MW}
```

### 1.4 Weights in original units

Standardising does not change the model, only the way it is written ([proof](../derivations/standardisation_derivation.md#7-proof-standardising-does-not-change-the-model-only-its-parametrisation)). The weights in original units are the standardised weights divided by the standard deviation of each variable:

| Variable | Calculation | Raw weight |
| --- | --- | ---: |
| AT | $-14.8587 / 7.4629$ | $-1.9910$ MW per °C |
| V | $-2.9385 / 12.7584$ | $-0.2303$ MW per cm Hg |
| AP | $0.2864 / 5.9794$ | $0.0479$ MW per mbar |
| RH | $-2.3104 / 14.5105$ | $-0.1592$ MW per % point |

The raw intercept is $`b - \sum_j w_j\,\mu_j/\sigma_j = 454.408 - (-39.114 - 12.502 + 48.531 - 11.675) = 469.17`$. The five values match the $`\theta^*`$ computed directly on the raw data, $(469.1679;\ -1.9910;\ -0.2303;\ 0.0479;\ -0.1592)$.

### 1.5 Cost and error on training

```math
J(\theta^*) = 10.2788, \qquad \text{MSE} = 2\,J(\theta^*) = 20.5577, \qquad \text{RMSE} = \sqrt{20.5577} = 4.5341\ \text{MW}
```

The MSE is twice $J$ because of the factor $\frac{1}{2}$ in $J$. The initial distance with $\theta_0 = 0$ is $`\lVert\theta^*\rVert = 454.67`$, almost all in the intercept (454.41). On validation, the RMSE of $`\theta^*`$ is 4.7388 MW, about 1.04% of the mean PE in training ($4.7388 / 454.41$).

## 2. Hessian and conditioning

### 2.1 Condition number, maximum step and shape of the level curves

With the eigenvalues of $H = \frac{1}{N}\tilde X^\top\tilde X$ (F21):

| | Standardised | Raw |
| --- | --- | --- |
| $\lambda_{\min}$ | $0.1021$ | $2.3466 \times 10^{-5}$ |
| $\lambda_{\max}$ | $2.4354$ | $1.0354 \times 10^{6}$ |
| $\kappa = \lambda_{\max}/\lambda_{\min}$ | $2.4354 / 0.1021 = 23.84$ | $1.0354 \times 10^{6} / 2.3466 \times 10^{-5} = 4.41 \times 10^{10}$ |
| $\eta_{\max} = 2/\lambda_{\max}$ | $2 / 2.4354 = 0.821$ | $2 / 1.0354 \times 10^{6} = 1.93 \times 10^{-6}$ |
| $\sqrt{\kappa}$ (ratio between the ellipse axes) | $4.88$ | $2.10 \times 10^{5}$ |
| $1/\lambda_{\min}$ (F29) | $9.79$ | $4.26 \times 10^{4}$ |

$\sqrt{\kappa}$ is also the condition number of $\tilde X$. Solving by QR works with $\kappa(\tilde X) = 2.10 \times 10^{5}$; forming $\tilde X^\top\tilde X$ would work with $\kappa = 4.41 \times 10^{10}$. With about 16 significant digits, this may cost, in the worst case, 5 digits with QR and 10 with the normal equations.

### 2.2 Origin of the extreme eigenvalues

**Raw $\lambda_{\max}$.** The entry of the raw Hessian linked to AP is

```math
H_{44} = \frac{1}{N}\sum_i AP_i^2 = \mu_{AP}^2 + \sigma_{AP}^2 = 1013.2302^2 + 5.9794^2 = 1,026,635 + 36 = 1,026,671 \approx 1.03 \times 10^{6}
```

The eigenvector of $\lambda_{\max} = 1.0354 \times 10^{6}$ has 0.996 in the AP component: the maximum curvature is almost only that of AP. It is a little larger than $H_{44}$ because AP also crosses with the other columns.

**Raw $\lambda_{\min}$.** The eigenvector is $(1;\ -0.0007;\ 0.0001;\ -0.0010;\ -0.0001)$, almost only $b$, with a small component of opposite sign in $w_{AP}$. Since AP is about 1013 in every row, raising $b$ and lowering $w_{AP}$ in the right proportion leaves the predictions almost equal. In the $(b, w_{AP})$ cut of the 3D plots, the Hessian reduces to

```math
H_2 = \begin{bmatrix} 1 & \mu_{AP} \\ \mu_{AP} & \mu_{AP}^2 + \sigma_{AP}^2 \end{bmatrix} = \begin{bmatrix} 1 & 1013.23 \\ 1013.23 & 1,026,671 \end{bmatrix}
```

whose small eigenvector has $w_{AP} / b \approx -1/1013$: it is the direction of the bottom of the ravine, where raising $b$ by 1013 and lowering $w_{AP}$ by 1 hardly changes $J$.

**Standardised $\lambda_{\min}$.** The eigenvector is $(0;\ -0.768;\ 0.574;\ -0.138;\ -0.249)$: AT and V move in opposite directions. Two variables with correlation $\rho$ form the block $`\begin{bmatrix} 1 & \rho \\ \rho & 1 \end{bmatrix}`$, with eigenvalues $1 \pm \rho$. With $\rho = 0.8456$ (AT and V in training), $1 - \rho = 0.154$; the correlations with AP and RH lower this value to 0.1021.

**Standardised $\lambda_{\max}$.** The eigenvector is $(0;\ 0.615;\ 0.560;\ -0.403;\ -0.381)$: AT and V in the same direction, against AP and RH. The AT and V block would give $1 + \rho = 1.846$; the other correlations raise it to 2.4354.

**$\lambda = 1$.** It is the direction of $b$, $(1;\ 0;\ 0;\ 0;\ 0)$, separate from the others because the column of 1s is perpendicular to the standardised columns.

### 2.3 Iterations needed

With $\eta = 1/\lambda_{\max}$, the error in the flattest direction shrinks by $1 - 1/\kappa$ at each iteration. Reducing it $10^{6}$ times requires (F23):

```math
k = \frac{\ln\left(10^{-6}\right)}{\ln\left(1 - 1/\kappa\right)}
```

- **Standardised:** $\ln(1 - 1/23.84) = \ln(0.95806) = -0.04285$, so $k = -13.8155 / -0.04285 = 322.5$, about 320 iterations.
- **Raw:** $1/\kappa = 2.27 \times 10^{-11}$ and $\ln(1 - x) \approx -x$ for small $x$, so $k \approx 13.8155 \times 4.41 \times 10^{10} = 6.1 \times 10^{11}$ iterations.

With the largest step allowed on raw data, $\eta = 1.93 \times 10^{-6}$, the factor in the flattest direction is $1 - \eta\lambda_{\min} = 1 - 1.93 \times 10^{-6} \times 2.35 \times 10^{-5} = 1 - 4.5 \times 10^{-11}$.

### 2.4 Values of J in the windows of the 3D plots

In the cut where only $b$ and $w_{AP}$ vary, the exact expansion (F19) gives $`J(\theta^* + d) = J(\theta^*) + \frac{1}{2}\,d^\top H_2\,d`$, with $d = (d_b,\ d_{AP})$.

- **Standardised:** $H_2 = I$, because the column of 1s and that of standardised AP are perpendicular and have the same scale. So $`J = J(\theta^*) + \frac{1}{2}(d_b^2 + d_{AP}^2)`$: the level curves are circles. At the corner of the window, $d = (20;\ 20)$: $J = 10.28 + \frac{1}{2}(400 + 400) = 410.28$, the maximum computed on the grid.
- **Raw:** at the corner $d = (300;\ 0.3)$,
  ```math
  \tfrac{1}{2}\left(300^2 + 2 \times 1013.23 \times 300 \times 0.3 + 1,026,671 \times 0.3^2\right) = \tfrac{1}{2}\left(90,000 + 182,381 + 92,400\right) = 182,391,
  ```
  so $`J = 182{,}401`$, the maximum of the grid. At the opposite corner, $d = (300;\ -0.3)$, the two large terms almost cancel: $`\frac{1}{2}(90{,}000 - 182{,}381 + 92{,}400) = 9.5`$ and $J \approx 19.8$, almost the minimum. The bottom of the ravine runs along that diagonal.

## 3. Implementation

### 3.1 Cuts of J at θ = 0

At $\theta = 0$, the gradient is $\nabla J(0) = (-454.41;\ 16.24;\ 14.91;\ -8.73;\ -6.66)$. On standardised data, $H_{kk} = 1$, so the cut of parameter $k$ is $`\Delta J(t) = g_k\,t + \frac{1}{2}t^2`$, with minimum at $t = -g_k$ and depth $-g_k^2/2$:

| Parameter | $g_k$ | Minimum of the cut | Depth | Value in $`\theta^*`$ |
| --- | ---: | ---: | ---: | ---: |
| $b$ | $-454.41$ | $454.41$ | $`-103,243`$ | $454.41$ |
| $w_{AT}$ | $16.24$ | $-16.24$ | $-131.8$ | $-14.86$ |
| $w_V$ | $14.91$ | $-14.91$ | $-111.1$ | $-2.94$ |
| $w_{AP}$ | $-8.73$ | $8.73$ | $-38.1$ | $0.29$ |
| $w_{RH}$ | $-6.66$ | $6.66$ | $-22.2$ | $-2.31$ |

The $b$ component is $454.41 / 16.24 = 28$ times the largest of the others, and its cut is $`103{,}243 / 131.8 = 783`$ times deeper. In the weights, $`g_k = -\frac{1}{N}\sum_i y_i z_{ik} = -\sigma_{PE}\, r_k`$, where $\sigma_{PE} = 17.11$ MW and $r_k$ is the correlation of the variable with PE in training. Each cut minimum is therefore the slope of a regression with a single variable; $`\theta^*`$ differs because the variables are correlated with each other.

### 3.2 First test of GD

With $\eta = 0.5$, the factors $1 - \eta\lambda_j$ (F26) for $\lambda = (0.1021;\ 0.5555;\ 0.9069;\ 1;\ 2.4354)$ are $(0.9489;\ 0.7222;\ 0.5466;\ 0.5;\ -0.2177)$. The initial error $`e_0 = \theta_0 - \theta^* = -\theta^*`$, written in the eigendirections, is $c_0 = V^\top e_0 = (-10.26;\ 5.20;\ 1.47;\ 454.41;\ 10.02)$.

- **Direction of $b$** ($\lambda = 1$, factor 0.5): $454.41 \times 0.5^{40} = 4.1 \times 10^{-10}$ after 40 epochs.
- **Direction of $\lambda_{\max}$** (factor $-0.2177$): the component changes sign at every epoch and shrinks.
- **Direction of $\lambda_{\min}$** (factor 0.9489): $0.9489^{200} = 2.8 \times 10^{-5}$, so $10.26 \times 2.8 \times 10^{-5} = 2.87 \times 10^{-4}$ after 200 epochs.

The recursion predicts $`\lVert\theta_{200} - \theta^*\rVert = 2.8698 \times 10^{-4}`$, and the measured value is the same to ten significant digits. The missing cost is $`\frac{1}{2}\lambda_{\min}c^2 = \frac{1}{2} \times 0.1021 \times (2.87 \times 10^{-4})^2 = 4.2 \times 10^{-9}`$, the measured difference between $`J(\theta_{200}) = 10.278831673`$ and $`J(\theta^*) = 10.278831669`$.

### 3.3 Test with mini-batches

With $\eta = 0.01$ and 20 epochs:

- **GD:** the factors are $1 - 0.01\lambda = (0.99898;\ 0.99444;\ 0.99093;\ 0.99;\ 0.97565)$. Almost all the initial error is in the direction of $b$ (454.41 of 454.67), where each step reduces it by 1%: $454.41 \times 0.99^{20} = 371.7$. The other directions shrink more slowly and add the rest: the recursion gives $\lVert e_{20}\rVert = 371.88$ and $`J = 69{,}134.6`$, the measured values.
- **Updates:** GD $20 \times 1 = 20$; mini-batch $20 \times \lceil 6698/32\rceil = 20 \times 210 = 4200$; SGD $`20 \times 6698 = 133{,}960`$, about 32 times those of mini-batch.
- **Distance of SGD to $`\theta^*`$, epoch by epoch:** 0.82, 0.80, 1.18, 0.31, 0.26, 1.28, 0.88, 0.70, 0.80, 0.67, 0.48, 0.27, 0.57, 0.32, 0.60, 0.90, 0.61, 0.99, 0.44, 1.17. After the first epoch, the distance oscillates between 0.26 and 1.28 with no downward trend.

### 3.4 Stopping criteria

- **Link between the two criteria.** In a GD step, $`\theta_{k+1} - \theta_k = -\eta\,\nabla J(\theta_k)`$, and the first-order Taylor expansion gives $`J(\theta_k) - J(\theta_{k+1}) \approx \eta\,\lVert\nabla J(\theta_k)\rVert^2`$. So $\Delta J < \varepsilon_J$ corresponds to $\lVert\nabla J\rVert \lesssim \sqrt{\varepsilon_J/\eta} = \sqrt{10^{-6}/0.5} = 1.41 \times 10^{-3}$.
- **Distance guaranteed by the gradient** (F29): $`\lVert\theta - \theta^*\rVert \le \varepsilon_g / \lambda_{\min} = 10^{-3} / 0.1021 = 0.0098`$. The distance measured, at epoch 133, was 0.00962.
- **Risk of the J criterion with small steps:** with $\eta = 10^{-4}$, $\lVert\nabla J\rVert \approx \sqrt{10^{-6}/10^{-4}} = 0.1$ when training stops, and the distance to $`\theta^*`$ may reach $0.1 / 0.1021 = 0.98$.
- **Scale of $\varepsilon_J$:** near the minimum, $10^{-6} / 10.28 \approx 10^{-7}$ of the value of $J$.

### 3.5 Divergence on raw data

With $\eta = 0.01$, the factor in the direction of $\lambda_{\max}$ is $`1 - 0.01 \times 1{,}035{,}379 = -10{,}352.8`$. Since the part of $J$ coming from that direction is $\frac{1}{2}\lambda_{\max}c^2$, $J$ is multiplied by the square of the factor, $`10{,}352.8^2 = 1.0718 \times 10^{8}`$, at each epoch. The measured ratios were $J_1 / J_0 = 1.0705 \times 10^{8}$ and $J_2 / J_1 = 1.0718 \times 10^{8}$.

## 4. Learning rate

### 4.1 Contraction factor per direction

In GD with standardised data, the error in each eigendirection is multiplied by $1 - \eta\lambda$ at each epoch (F26). The largest absolute value decides convergence:

| $\eta$ | $1 - \eta\lambda_{\min}$ | $1 - \eta\lambda_{\max}$ | Largest $\lvert 1 - \eta\lambda\rvert$ | Reading |
| ---: | ---: | ---: | ---: | --- |
| $0.001$ | $0.99990$ | $0.99756$ | $0.99990$ | almost still |
| $0.01$ | $0.99898$ | $0.97565$ | $0.99898$ | slow |
| $0.1$ | $0.98979$ | $0.75646$ | $0.98979$ | converges |
| $0.5$ | $0.94893$ | $-0.21772$ | $0.94893$ | converges fast |
| $0.8$ | $0.91829$ | $-0.94835$ | $0.94835$ | converges, flipping sign in the direction of $\lambda_{\max}$ |
| $1.0$ | $0.89786$ | $-1.43543$ | $1.43543$ | diverges |

The $\eta$ that makes the largest factor as small as possible is $2/(\lambda_{\min} + \lambda_{\max}) = 2 / 2.5375 = 0.788$, with factor $(\kappa - 1)/(\kappa + 1) = 22.84 / 24.84 = 0.920$. The $\eta = 0.8$ of the grid is very close to this optimum.

With $\eta = 0.001$, the direction of $b$ (factor 0.999) dominates: after 300 epochs $454.41 \times 0.999^{300} = 336.6$ remains. Since this error is all in the intercept, the predictions are off by about 337 MW in every row, and the validation RMSE, 336.8 MW, is practically the distance to $`\theta^*`$.

### 4.2 Growth of J when GD diverges

With $\eta = 1.0$, the component of the error in the direction of $\lambda_{\max}$ is multiplied by $-1.4354$ at each epoch, and the matching part of $J$ by $1.4354^2 = 2.0605$. That part starts at $\frac{1}{2}\lambda_{\max}c_0^2 = \frac{1}{2} \times 2.4354 \times 10.018^2 = 122.2$. After 300 epochs:

```math
122.2 \times 2.0605^{300} = 122.2 \times 10^{300 \times 0.31397} = 122.2 \times 1.55 \times 10^{94} = 1.9 \times 10^{96}
```

The measured value was $1.89 \times 10^{96}$.

### 4.3 Raw data

- **Limit:** $\eta < 1.93 \times 10^{-6}$. With $\eta = 2 \times 10^{-6}$, the factor in the direction of $\lambda_{\max}$ is $1 - 2 \times 10^{-6} \times 1.0354 \times 10^{6} = -1.071$, with modulus larger than 1: the three variants diverge.
- **Why $b$ does not leave 0:** the direction of $\lambda_{\min}$ is practically that of $b$. With $\eta = 10^{-6}$, the factor per epoch is $1 - 10^{-6} \times 2.35 \times 10^{-5} = 1 - 2.35 \times 10^{-11}$. In 300 epochs, the component of the error in that direction decreases by only about $7 \times 10^{-9}$ in relative terms. GD ends with $b = 0.0004$ and the distance to $`\theta^*`$ goes from 469.1722 to 469.1718.
- **Why $J$ goes down anyway:** the direction of $\lambda_{\max}$ is almost only that of AP and converges fast (factor $1 - 10^{-6} \times 1.0354 \times 10^{6} = -0.035$). GD ends with $w_{AP} = 0.4464$, and $0.4464 \times 1013.23 = 452.3$ MW, almost the mean of PE: AP, which is about 1013 in every row, takes over the role of the intercept. $J$ goes down from 103,390 to 114, but $\theta$ stays far from $`\theta^*`$.

## 5. Mini-batch size

With $E = 100$ epochs and $N_{\text{train}} = 6698$, the number of updates is $`U = E\,\lceil N/B\rceil`$ (F33):

| $B$ | $\lceil 6698/B\rceil$ | $U$ | Mean time (s) | Time per update |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6698 | 669,800 | 2.114 | 3.2 µs |
| 8 | 838 | 83,800 | 0.277 | 3.3 µs |
| 32 | 210 | 21,000 | 0.073 | 3.5 µs |
| 128 | 53 | 5300 | 0.025 | 4.7 µs |
| 6698 | 1 | 100 | 0.0094 | 94 µs |

Up to $B = 128$, an update costs almost the same, because the time goes mostly into the Python loop and not into the arithmetic. A GD update uses 6698 times more rows and costs only about 30 times more, because the arithmetic is vectorised.

## 6. Initialisation

For GD with $\eta = 0.5$, the number of epochs until it stops depends on the initial error in the direction of $\lambda_{\min}$, the slowest (F35). The components of the initial error in that direction are:

| Initialisation | $`\lVert\theta_0 - \theta^*\rVert`$ | Component in the direction of $\lambda_{\min}$ | $J(\theta_0)$ | Epochs until it stops |
| --- | ---: | ---: | ---: | ---: |
| zeros | 454.67 | $-10.258$ | 103,389.71 | 127 |
| small | 454.67 | $-10.253$ | 103,389.24 | 127 |
| large | 449.93 | $48.515$ | 102,088.07 | 157 |

Since the factor in that direction is 0.94893, each epoch reduces the error by $-\ln(0.94893) = 0.05242$ on a logarithmic scale. The large initialisation starts with an error $48.515 / 10.258 = 4.73$ times larger in that direction and needs

```math
\frac{\ln(48.515 / 10.258)}{0.05242} = \frac{1.5538}{0.05242} = 29.6 \approx 30\ \text{more epochs},
```

which are exactly the 30 measured ($157 - 127$). The small initialisation has almost the same error as the zero one in that direction and stops at the same epoch.

The large initialisation starts from a lower $J$ because $`J(\theta_0) = J(\theta^*) + \frac{1}{2}\sum_j \lambda_j c_{0,j}^2`$ is dominated by the direction of $b$, and its $b_0 = 12.57$ reduces that component from 454.41 to 441.84: $`\frac{1}{2} \times 454.41^2 = 103{,}243`$ drops to $`\frac{1}{2} \times 441.84^2 = 97{,}609`$, more than the increase in the other directions.

In mini-batch, for each seed, the three initialisations end with $\theta$ differing by at most $1.2 \times 10^{-4}$ in each component. In SGD, the three end at exactly the same $\theta$, in floating point: after 40 epochs, the initial difference has vanished completely.

## 7. Learning rate decay

With $\eta_k = \eta_0 / (1 + \gamma k)$ and $\eta_0 = 0.01$, in the epochs $k = 0, \dots, 39$ (F37):

| $\gamma$ | $\eta_1$ | $\eta_{39}$ (last epoch) | Final $J$ (mean ± std) | $`\lVert\theta - \theta^*\rVert`$ |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.01 | 0.01 | 10.5587 ± 0.1938 | 0.618 |
| 0.1 | 0.00909 | 0.00204 | 10.3131 ± 0.0162 | 0.248 |
| 0.5 | 0.00667 | 0.00049 | 10.2839 ± 0.0027 | 0.085 |

In epoch 0, the three use $\eta = 0.01$, so the initial descent is equal. In the last epoch, the step is 4.9 times ($\gamma = 0.1$) and 20.5 times ($\gamma = 0.5$) smaller, and the distance to $`\theta^*`$ is 2.5 and 7.3 times smaller than with constant $\eta$. The sum $\sum_k \eta_k = \eta_0 \sum_k 1/(1 + \gamma k)$ grows like the harmonic series and is unbounded, so the accumulated step never runs out.

## 8. Experimental comparison

| Variant | Epochs | Updates per epoch | $U$ | Mean time (s) | Time per update |
| --- | ---: | ---: | ---: | ---: | ---: |
| GD | 127 | 1 | 127 | 0.012 | 94 µs |
| Mini-batch ($B = 32$) | 150 | 210 | 31,500 | 0.114 | 3.6 µs |
| SGD ($B = 1$) | 60 | 6698 | 401,880 | 1.339 | 3.3 µs |

SGD took $1.339 / 0.012 \approx 112$ times the time of GD and mini-batch $0.114 / 0.012 \approx 9.6$ times. A GD update costs about 28 times one of SGD. The times vary by a few percent between runs, but the order of magnitude holds.

## 9. Test residuals

With $n = 1435$ and $e_i = \hat y_i - y_i$ (F39):

| Statistic | Value |
| --- | ---: |
| Mean $\bar e$ | 0.0063 MW |
| Standard deviation $s_e$ (dividing by $n$) | 4.4831 MW |
| Standard deviation (dividing by $n - 1$, that of the boxplot) | 4.4847 MW |
| Median | 0.25 MW |
| Q1 and Q3 | −3.18 and 3.03 MW |
| Minimum and maximum | −16.75 and 23.25 MW |
| Skewness | −0.06 |
| Excess kurtosis | 0.37 |
| Residuals within $2s_e$ of the mean | 96.2% (95.4% in a normal) |
| Residuals within $3s_e$ of the mean | 99.5% (99.7% in a normal) |

Since $\text{RMSE}^2 = \bar e^2 + s_e^2$, the test RMSE is $\sqrt{0.0063^2 + 4.4831^2} = 4.4831$ MW: with an almost zero mean, the standard deviation of the residuals and the RMSE coincide.

**Mean residual per prediction interval.** Grouping the residuals by predicted value:

| Prediction $\hat y$ (MW) | Observations | Mean residual (MW) |
| --- | ---: | ---: |
| below 435 | 210 | −2.22 |
| 435 to 445 | 319 | 1.02 |
| 445 to 455 | 280 | 1.11 |
| 455 to 465 | 174 | 0.75 |
| 465 to 475 | 276 | −0.03 |
| 475 or more | 176 | −1.60 |

The model underestimates PE at the extremes ($\hat y < y$, negative residual) and overestimates it in the middle. A parabola fitted to the residuals as a function of $\hat y$ has a negative quadratic coefficient ($-0.0051$), which confirms the curvature.

**Observed vs predicted.** The correlation between $y$ and $\hat y$ on the test set is 0.9643, and $0.9643^2 = 0.930$ matches the test $R^2$, 0.9298.
