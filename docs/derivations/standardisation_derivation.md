# Standardisation and matrix X̃ · explanation and proofs, one transformation at a time

[Português](standardisation_derivation.pt.md)

This document holds the mathematical construction of the section [Standardisation and matrix X̃](../../README.md#standardisation-and-matrix-x̃) of the README: why we standardised, what standardisation does, the proofs of its properties and the effect on gradient descent. Each transformation has a number (**T1, T2, …**) and three parts:

> **Before** → **After** · **Why** (the rule or property used, with the number **P** of the table in section 0)

No transformation joins two steps. If you get lost, find the last **T** you understood and carry on from there.

**Control example.** Each general result is tested on a small example, the same as in [`theory_derivation.md`](theory_derivation.md): a single explanatory variable with three observations,

```math
x = \begin{bmatrix}1\\2\\3\end{bmatrix},\qquad \tilde X_{\text{raw}} = \begin{bmatrix}1&1\\1&2\\1&3\end{bmatrix},\qquad N = 3.
```

The CCPP numbers come from the training set ($N = 6698$), computed with the code of the project.

---

## 0. Notation and properties used

### 0.1 Symbols

| Symbol | Meaning | In CCPP |
|---|---|---|
| $N$ | number of training observations | 6698 |
| $p$ | number of explanatory variables | 4 (AT, V, AP, RH) |
| $x_{ij}$ | value of variable $j$ in observation $i$ (original unit) | e.g. $x_{i1} = AT_i$ |
| $\mu_j$ | mean of variable $j$ in training | $\mu_{AP} = 1013.2302$ mbar |
| $\sigma_j$ | standard deviation of variable $j$ in training (divides by $N$) | $\sigma_{AP} = 5.9794$ mbar |
| $z_{ij}$ | standardised value: $z_{ij} = (x_{ij} - \mu_j)/\sigma_j$ | dimensionless |
| $\mathbf{1}$ | column vector of $N$ ones (column of the intercept) | |
| $\tilde X_{\text{raw}}$ | augmented matrix with the original variables: columns $(\mathbf 1, x_{\cdot 1}, \dots, x_{\cdot p})$ | $6698 \times 5$ |
| $\tilde X_{\text{std}}$ | augmented matrix with the standardised variables: columns $(\mathbf 1, z_{\cdot 1}, \dots, z_{\cdot p})$ | $6698 \times 5$ |
| $\theta = (b, w_1, \dots, w_p)$ | parameters (intercept and weights) | 5 numbers |
| $H = \frac{1}{N}\tilde X^\top \tilde X$ | Hessian of $J$ (proved in [`theory_derivation.md`](theory_derivation.md#5-item-3-the-hessian), T15 and T16) | $5 \times 5$ |
| $R$ | correlation matrix of the explanatory variables in training | $4 \times 4$ |
| $\kappa = \lambda_{\max}/\lambda_{\min}$ | condition number of $H$ | |

### 0.2 Properties (the "toolbox")

| # | Property | Small example |
|---|---|---|
| **P1** | A sum of several terms splits: $\sum_i (a_i + c_i) = \sum_i a_i + \sum_i c_i$ | $(1+4)+(2+5) = (1+2)+(4+5)$ |
| **P2** | A constant comes out of the sum: $`\sum_i c\,a_i = c \sum_i a_i`$ and $\sum_{i=1}^{N} c = N c$ | $\sum_{i=1}^{3} 2 = 6$ |
| **P3** | Definition of mean: $\sum_i x_{ij} = N \mu_j$ | $1 + 2 + 3 = 3 \cdot 2$ |
| **P4** | Definition of variance (divides by $N$): $\sum_i (x_{ij} - \mu_j)^2 = N \sigma_j^2$ | $1 + 0 + 1 = 3 \cdot \tfrac{2}{3}$ |
| **P5** | Definition of Pearson correlation: $`\sum_i (x_{ij} - \mu_j)(x_{ik} - \mu_k) = N \sigma_j \sigma_k\, r_{jk}`$ | |
| **P6** | Block matrix product and transpose of a product: $(AT)^\top = T^\top A^\top$ | |
| **P7** | If $T$ is invertible, $v \mapsto Tv$ is a bijection: each $v$ has exactly one $Tv$ and vice versa | |
| **P8** | The eigenvalues of a block diagonal matrix $`\begin{bmatrix} A & 0 \\ 0 & B \end{bmatrix}`$ are those of $A$ together with those of $B$ | |
| **P9** | Angle between two vectors: $`\cos\varphi = \dfrac{u^\top v}{\lVert u \rVert\,\lVert v \rVert}`$ | $\cos\varphi = 1 \iff$ parallel vectors |

---

## 1. The problem: very different scales

Before standardising, the four explanatory variables live on very different scales:

| Variable | $\mu_j$ (training) | $\sigma_j$ (training) | $\sigma_j / \mu_j$ | $\cos\varphi_j$ with $\mathbf 1$ |
|---|---:|---:|---:|---:|
| AT | 19.6451 °C | 7.4629 | 0.3799 | 0.934819 |
| V | 54.2820 cm Hg | 12.7584 | 0.2350 | 0.973472 |
| AP | 1013.2302 mbar | 5.9794 | 0.0059 | 0.999983 |
| RH | 73.3246 % | 14.5105 | 0.1979 | 0.980976 |

The mean of AP is 51.56 times that of AT, and AP varies very little compared with its mean ($\sigma/\mu = 0.0059$).

### T1 · Angle between the column of a variable and the column of 1s

**Before:**
```math
\cos\varphi_j = \frac{\mathbf 1^\top x_{\cdot j}}{\lVert \mathbf 1 \rVert\,\lVert x_{\cdot j} \rVert}
```

**After:**
```math
\cos\varphi_j = \frac{N\mu_j}{\sqrt{N}\,\sqrt{\sum_i x_{ij}^2}} = \frac{N \mu_j}{\sqrt N \sqrt{N(\mu_j^2 + \sigma_j^2)}} = \frac{\mu_j}{\sqrt{\mu_j^2 + \sigma_j^2}} = \frac{1}{\sqrt{1 + (\sigma_j/\mu_j)^2}}
```

**Why.** P9 with $u = \mathbf 1$ and $v = x_{\cdot j}$; $\mathbf 1^\top x_{\cdot j} = \sum_i x_{ij} = N\mu_j$ (P3); $\lVert \mathbf 1 \rVert = \sqrt N$; and $\sum_i x_{ij}^2 = N(\mu_j^2 + \sigma_j^2)$, obtained by expanding P4: $\sum_i (x_{ij} - \mu_j)^2 = \sum_i x_{ij}^2 - 2\mu_j \sum_i x_{ij} + N\mu_j^2 = \sum_i x_{ij}^2 - N\mu_j^2$.

**Reading.** The smaller $\sigma_j/\mu_j$, the more the column of the variable points in the same direction as the column of 1s. For AP, $\cos\varphi = 0.999983$, that is, an angle of about $0.33°$: the two columns are almost parallel. The matrix $\tilde X_{\text{raw}}$ is almost rank deficient, and it is hard to separate the effect of $b$ from that of $w_{AP}$.

**Check.** In the example, $\mu = 2$, $\sigma^2 = 2/3$: $\cos\varphi = 1/\sqrt{1 + (2/3)/4} = 1/\sqrt{7/6} = 0.9258$. Directly: $\mathbf 1^\top x = 6$, $\lVert \mathbf 1 \rVert = \sqrt 3$, $\lVert x \rVert = \sqrt{14}$, $6/\sqrt{42} = 0.9258$. ✓

---

## 2. The definition

For each explanatory variable $j = 1, \dots, p$, with the $N$ **training** examples:

```math
\mu_j = \frac{1}{N}\sum_{i=1}^{N} x_{ij}, \qquad
\sigma_j = \sqrt{\frac{1}{N}\sum_{i=1}^{N}\left(x_{ij} - \mu_j\right)^2}, \qquad
z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}.
```

The standard deviation divides by $N$ (`ddof=0` in NumPy/pandas), because it is the mean of the squared deviations of the set itself, not an estimate of the population.

**Reading $z$.** $z_{ij}$ says how many standard deviations the observation is from the mean: $z > 0$ above, $z < 0$ below, $z = 0$ exactly at the mean. The first training observation has $AT = 13.70$ °C:

```math
z = \frac{13.70 - 19.6451}{7.4629} = -0.7966,
```

that is, it is 0.80 standard deviations below the mean temperature.

**Check.** In the example, $\mu = 2$, $\sigma = \sqrt{2/3} = 0.8165$ and $z = (-1.2247;\ 0;\ 1.2247)$.

---

## 3. Proof: the standardised training set has mean 0

### T2 · Write the mean of $z$

**Before:**
```math
\bar z_j = \frac{1}{N}\sum_{i=1}^{N} z_{ij}
```

**After:**
```math
\bar z_j = \frac{1}{N}\sum_{i=1}^{N} \frac{x_{ij} - \mu_j}{\sigma_j}
```

**Why.** Substitute the definition of $z_{ij}$ (section 2).

### T3 · Take $1/\sigma_j$ out of the sum and split

**Before:**
```math
\frac{1}{N}\sum_{i=1}^{N} \frac{x_{ij} - \mu_j}{\sigma_j}
```

**After:**
```math
\frac{1}{N\sigma_j}\left(\sum_{i=1}^{N} x_{ij} - \sum_{i=1}^{N} \mu_j\right)
```

**Why.** $1/\sigma_j$ is constant in $i$ (P2) and the sum splits (P1).

### T4 · Use the definition of mean

**Before:**
```math
\frac{1}{N\sigma_j}\left(\sum_{i=1}^{N} x_{ij} - \sum_{i=1}^{N} \mu_j\right)
```

**After:**
```math
\frac{1}{N\sigma_j}\left(N\mu_j - N\mu_j\right) = 0
```

**Why.** $\sum_i x_{ij} = N\mu_j$ (P3) and $\sum_{i=1}^N \mu_j = N\mu_j$ (P2).

```math
\boxed{\bar z_j = 0 \quad \text{for } j = 1, \dots, p}
```

**Check.** $(-1.2247 + 0 + 1.2247)/3 = 0$. ✓

---

## 4. Proof: the standardised training set has standard deviation 1

### T5 · Write the variance of $z$ (the mean is already 0)

**Before:**
```math
\frac{1}{N}\sum_{i=1}^{N} (z_{ij} - \bar z_j)^2
```

**After:**
```math
\frac{1}{N}\sum_{i=1}^{N} z_{ij}^2 = \frac{1}{N}\sum_{i=1}^{N} \frac{(x_{ij} - \mu_j)^2}{\sigma_j^2}
```

**Why.** $\bar z_j = 0$ (section 3) and the definition of $z_{ij}$.

### T6 · Take $1/\sigma_j^2$ out and use the definition of variance

**Before:**
```math
\frac{1}{N}\sum_{i=1}^{N} \frac{(x_{ij} - \mu_j)^2}{\sigma_j^2}
```

**After:**
```math
\frac{1}{N\sigma_j^2}\sum_{i=1}^{N} (x_{ij} - \mu_j)^2 = \frac{1}{N\sigma_j^2}\, N\sigma_j^2 = 1
```

**Why.** $1/\sigma_j^2$ is constant (P2) and $\sum_i (x_{ij} - \mu_j)^2 = N\sigma_j^2$ (P4).

```math
\boxed{\sigma(z_{\cdot j}) = 1 \quad \text{for } j = 1, \dots, p}
```

This proof only works with division by $N$ on both sides: that is why the code uses `ddof=0` both to compute $\sigma_j$ and to check it.

**Check.** $(1.5 + 0 + 1.5)/3 = 1$, because $1.2247^2 = 1.5$. ✓

---

## 5. Validation and test: the same $\mu$ and $\sigma$ as training

Validation and test are standardised with the **training** $\mu_j$ and $\sigma_j$, not with their own:

```math
z^{\text{val}}_{ij} = \frac{x^{\text{val}}_{ij} - \mu_j}{\sigma_j}, \qquad z^{\text{test}}_{ij} = \frac{x^{\text{test}}_{ij} - \mu_j}{\sigma_j}.
```

**Why.** The model can only use information it has at training time. Computing $\mu$ and $\sigma$ on validation or test would be information leakage: the test set would no longer be truly new. The assignment requires this (section 5.3).

**Consequence.** The proofs of sections 3 and 4 only hold for the set where $\mu$ and $\sigma$ were computed. On validation and test, the mean and standard deviation are **close** to 0 and 1, but not equal:

| Set | Means of $z$ (AT, V, AP, RH) | Standard deviations of $z$ |
|---|---|---|
| Training | 0, 0, 0, 0 | 1, 1, 1, 1 |
| Validation | −0.0292; −0.0412; 0.0061; 0.0016 | 0.9969; 0.9886; 0.9798; 1.0200 |
| Test | 0.0347; 0.0536; 0.0261; −0.0088 | 0.9924; 0.9822; 0.9739; 1.0206 |

The deviations are small (means between −0.0412 and 0.0536), which confirms that the random split gave similar sets.

---

## 6. The column of 1s is not standardised

The column of the intercept is constant: $\tilde X_{i0} = 1$ for every $i$. Then

```math
\mu_0 = 1, \qquad \sigma_0 = \sqrt{\frac{1}{N}\sum_i (1 - 1)^2} = 0,
```

and $z_{i0} = (1 - 1)/0$ is undefined. Even if the division by zero were avoided, standardising the column of 1s would erase it (it would become a column of zeros), and the model would lose the intercept $b$.

So the column of 1s is added **after** standardisation:

```math
\tilde X_{\text{std}} = \begin{bmatrix} 1 & z_{11} & z_{12} & z_{13} & z_{14} \\ \vdots & \vdots & \vdots & \vdots & \vdots \\ 1 & z_{N1} & z_{N2} & z_{N3} & z_{N4} \end{bmatrix} \in \mathbb R^{N \times 5}.
```

The response PE is not standardised either: weights and predictions stay in MW, the unit of interest.

---

## 7. Proof: standardising does not change the model, only its parametrisation

The natural question is: if we change the variables, do we change the problem? No. We show that the two matrices generate exactly the same possible predictions.

### T7 · Write the prediction with standardised variables

**Before:**
```math
\hat y_i = b' + \sum_{j=1}^{p} w'_j\, z_{ij}
```

**After:**
```math
\hat y_i = b' + \sum_{j=1}^{p} w'_j\, \frac{x_{ij} - \mu_j}{\sigma_j}
```

**Why.** Definition of $z_{ij}$. The primes ($b'$, $w'_j$) mark the parameters of the standardised model.

### T8 · Separate the constant part from the part that depends on $x$

**Before:**
```math
b' + \sum_{j=1}^{p} w'_j\, \frac{x_{ij} - \mu_j}{\sigma_j}
```

**After:**
```math
\underbrace{\left(b' - \sum_{j=1}^{p} \frac{w'_j\,\mu_j}{\sigma_j}\right)}_{b} + \sum_{j=1}^{p} \underbrace{\frac{w'_j}{\sigma_j}}_{w_j}\, x_{ij}
```

**Why.** Expand each fraction and gather the terms without $x_{ij}$ (P1, P2).

**Reading.** The standardised prediction is a raw prediction with

```math
\boxed{w_j = \frac{w'_j}{\sigma_j}, \qquad b = b' - \sum_{j=1}^{p} \frac{w'_j\,\mu_j}{\sigma_j}}
```

### T9 · Write the change as a matrix

**Before:** the two formulas in the box above.

**After:**
```math
\theta_{\text{raw}} = T\,\theta_{\text{std}}, \qquad
T = \begin{bmatrix}
1 & -\mu_1/\sigma_1 & -\mu_2/\sigma_2 & -\mu_3/\sigma_3 & -\mu_4/\sigma_4 \\
0 & 1/\sigma_1 & 0 & 0 & 0 \\
0 & 0 & 1/\sigma_2 & 0 & 0 \\
0 & 0 & 0 & 1/\sigma_3 & 0 \\
0 & 0 & 0 & 0 & 1/\sigma_4
\end{bmatrix},
\qquad \tilde X_{\text{std}} = \tilde X_{\text{raw}}\, T.
```

**Why.** Row 0 of $T$ gives $b$ and rows $1$ to $4$ give $w_j$ (T8). The equality $\tilde X_{\text{std}} = \tilde X_{\text{raw}} T$ is checked column by column: column 0 of $\tilde X_{\text{raw}} T$ is $\mathbf 1$, and column $j$ is $-\frac{\mu_j}{\sigma_j}\mathbf 1 + \frac{1}{\sigma_j} x_{\cdot j} = z_{\cdot j}$.

### T10 · Conclude that predictions and cost are the same

**Before:**
```math
\tilde X_{\text{std}}\,\theta_{\text{std}}
```

**After:**
```math
\tilde X_{\text{raw}}\, T\, \theta_{\text{std}} = \tilde X_{\text{raw}}\, \theta_{\text{raw}}
```

**Why.** T9. $T$ is upper triangular with diagonal $(1, 1/\sigma_1, \dots, 1/\sigma_4)$, all nonzero, so it is invertible (P7).

**Conclusion.** Each $\theta_{\text{std}}$ corresponds to exactly one $\theta_{\text{raw}}$ with the same predictions, hence the same cost $J$. In particular, the minimum is the same and

```math
\boxed{\theta^*_{\text{raw}} = T\,\theta^*_{\text{std}}}
```

**Check in CCPP.** By QR/least squares on training, $`\theta^*_{\text{std}} = (454.408;\ -14.8587;\ -2.9385;\ 0.2864;\ -2.3104)`$. Applying $T$:

| | $b$ | $w_{AT}$ | $w_V$ | $w_{AP}$ | $w_{RH}$ |
|---|---:|---:|---:|---:|---:|
| $`T\,\theta^*_{\text{std}}`$ | 469.167879 | −1.991015 | −0.230320 | 0.047897 | −0.159222 |
| $`\theta^*_{\text{raw}}`$ (computed separately) | 469.167879 | −1.991015 | −0.230320 | 0.047897 | −0.159222 |

The two rows coincide in every decimal place. ✓

**Why, then, does standardising matter?** The minimum is the same, but the **path** of gradient descent to it is not: it depends on the shape of $J$ around the minimum, given by the Hessian. That is what the next section shows.

---

## 8. Proof: with standardised data, the Hessian is the correlation matrix

The Hessian of $J$ is $H = \frac{1}{N}\tilde X^\top \tilde X$ (proved in [`theory_derivation.md`](theory_derivation.md#5-item-3-the-hessian), T15 and T16). Entry $(j, k)$ is the inner product of columns $j$ and $k$ divided by $N$.

### T11 · Entry $(0, 0)$: column of 1s with itself

**Before:**
```math
H_{00} = \frac{1}{N}\mathbf 1^\top \mathbf 1
```

**After:**
```math
H_{00} = \frac{1}{N} \cdot N = 1
```

**Why.** $\mathbf 1^\top \mathbf 1 = \sum_i 1 = N$ (P2).

### T12 · Entries $(0, j)$: column of 1s with a standardised variable

**Before:**
```math
H_{0j} = \frac{1}{N}\mathbf 1^\top z_{\cdot j}
```

**After:**
```math
H_{0j} = \frac{1}{N}\sum_i z_{ij} = \bar z_j = 0
```

**Why.** $\mathbf 1^\top z_{\cdot j} = \sum_i z_{ij}$, and the mean is 0 (section 3).

### T13 · Entries $(j, k)$, with $j, k \ge 1$

**Before:**
```math
H_{jk} = \frac{1}{N}\sum_i z_{ij}\, z_{ik}
```

**After:**
```math
H_{jk} = \frac{1}{N \sigma_j \sigma_k}\sum_i (x_{ij} - \mu_j)(x_{ik} - \mu_k) = \frac{N\sigma_j\sigma_k\, r_{jk}}{N\sigma_j\sigma_k} = r_{jk}
```

**Why.** Definition of $z$, constants out of the sum (P2) and definition of correlation (P5). On the diagonal, $r_{jj} = 1$ (section 4).

### T14 · Join the entries

```math
\boxed{H_{\text{std}} = \begin{bmatrix} 1 & 0 \\ 0 & R \end{bmatrix}}
```

with $R$ the $4 \times 4$ matrix of correlations in training. In CCPP:

```math
H_{\text{std}} = \begin{bmatrix}
1 & 0 & 0 & 0 & 0 \\
0 & 1 & 0.8456 & -0.5029 & -0.5407 \\
0 & 0.8456 & 1 & -0.4121 & -0.3096 \\
0 & -0.5029 & -0.4121 & 1 & 0.1020 \\
0 & -0.5407 & -0.3096 & 0.1020 & 1
\end{bmatrix}.
```

**Reading.**
- Row and column 0 only have zeros off the diagonal: after standardising, the intercept $b$ is **decoupled** from the weights. The gradient in $b$ no longer interferes with the gradient in $w$. It was exactly this coupling, almost total for AP ($\cos\varphi = 0.999983$), that standardisation removed.
- All entries are between −1 and 1 and the diagonal is all 1: no direction is thousands of times steeper than another because of the units.

**Check.** In the example with one variable, $z = (-1.2247;\ 0;\ 1.2247)$: $H_{00} = 1$, $H_{01} = 0$, $H_{11} = 1.5 \cdot 2 / 3 = 1$. So $H_{\text{std}} = I$. ✓

---

## 9. Consequence: the condition number and the learning rate

### T15 · Eigenvalues of $H_{\text{std}}$

**Before:**
```math
H_{\text{std}} = \begin{bmatrix} 1 & 0 \\ 0 & R \end{bmatrix}
```

**After:**
```math
\mathrm{eig}(H_{\text{std}}) = \{1\} \cup \mathrm{eig}(R)
```

**Why.** Block diagonal matrix (P8).

Since $R$ is a correlation matrix, its trace is $\mathrm{tr}(R) = 4$ and the sum of its eigenvalues is 4. The eigenvalues cannot be arbitrarily far apart because of the units; only the **collinearity** between variables (for example, AT and V with $r = 0.8456$) spreads them.

### The numbers in CCPP

| | Eigenvalues of $H$ | $\lambda_{\min}$ | $\lambda_{\max}$ | $\kappa$ | Limit $\eta < 2/\lambda_{\max}$ |
|---|---|---:|---:|---:|---:|
| Raw | $2.35 \times 10^{-5}$; 9.07; 135.4; 286.7; $1.035 \times 10^{6}$ | $2.35 \times 10^{-5}$ | $1.035 \times 10^{6}$ | $4.41 \times 10^{10}$ | $1.93 \times 10^{-6}$ |
| Standardised | 0.1021; 0.5555; 0.9069; 1; 2.4354 | 0.1021 | 2.4354 | 23.84 | 0.821 |

The eigenvalues of $R$ are 0.1021, 0.5555, 0.9069 and 2.4354 (sum 4.0, as predicted in T15), and the extra 1 is that of the intercept.

### What this means for gradient descent

In [Implementation of GD, SGD and mini-batch](../../README.md#implementation-of-gd-sgd-and-mini-batch) we showed that, in GD, the error in each eigendirection evolves as $`c_{k+1,\,j} = (1 - \eta\lambda_j)\, c_{k,\,j}`$, and that $\eta < 2/\lambda_{\max}$ is needed not to diverge.

- **Raw data.** $\lambda_{\max} \approx 10^6$ forces $\eta < 1.93 \times 10^{-6}$. With that $\eta$, the flattest direction ($\lambda_{\min} = 2.35 \times 10^{-5}$) shrinks per step by a factor $1 - \eta\lambda_{\min} \approx 1 - 4.5 \times 10^{-11}$, in practice 1: GD does not move in that direction.
- **Standardised data.** $\eta$ can go up to 0.82, and the slowest direction shrinks by a factor $1 - \eta\lambda_{\min}$ which, with $\eta = 0.5$, is $0.949$ per step. Reducing the error by $10^{6}$ in that direction takes about $\ln(10^{-6}) / \ln(1 - 1/\kappa) \approx 322$ iterations (with $\eta = 1/\lambda_{\max}$).

**Geometry.** The level curves of $J$ are ellipses with axes in the ratio $\sqrt\kappa$: about $2.1 \times 10^{5}$ on raw data (very narrow valleys, where GD oscillates from wall to wall) and about 4.9 on standardised data (almost round ellipses, where the gradient points nearly at the minimum).

**Check.** In the example, $`H_{\text{raw}} = \frac{1}{3}\begin{bmatrix} 3 & 6 \\ 6 & 14 \end{bmatrix} = \begin{bmatrix} 1 & 2 \\ 2 & 4.667 \end{bmatrix}`$, with eigenvalues $0.120$ and $5.546$, so $\kappa = 46.1$. After standardising, $H_{\text{std}} = I$ and $\kappa = 1$: the best possible case. ✓

---

## 10. Summary

| Result | Where |
|---|---|
| The column of AP is almost parallel to the column of 1s ($\cos\varphi = 0.999983$), so $b$ and $w_{AP}$ are almost confounded | T1 |
| The standardised training set has mean 0 and standard deviation 1 in every variable (with `ddof=0`) | T2 to T6 |
| Validation and test use the training $\mu$ and $\sigma$; the means are between −0.0412 and 0.0536 | section 5 |
| The column of 1s is not standardised ($\sigma_0 = 0$) and PE stays in MW | section 6 |
| Standardising is only a change of parameters, $\theta_{\text{raw}} = T\theta_{\text{std}}$: same predictions, same minimum | T7 to T10 |
| With standardised data, $`H = \begin{bmatrix} 1 & 0 \\ 0 & R \end{bmatrix}`$: $b$ decouples from the weights | T11 to T14 |
| $\kappa$ goes from $4.41 \times 10^{10}$ to 23.84, and the limit of $\eta$ from $1.93 \times 10^{-6}$ to 0.82 | T15 and section 9 |

Sources: [assignment](../assignment/assignment.md), sections 2 and 5.3; Aggarwal [[1]](../../README.md#references), sections 2.9 (ill-conditioned matrices) and 4.5.5; [`theory_derivation.md`](theory_derivation.md) (gradient and Hessian of $J$).
