# Theoretical background · gradient, Hessian and convexity, one transformation at a time

[Português](theory_derivation.pt.md)

This document holds the full proofs of the section [Theoretical background](../../README.md#theoretical-background) of the README. It answers the five items of section 3.1 of the assignment:
1. $\nabla_w J(w,b)$ and $\partial J/\partial b$ → section 2; 2. $\nabla J(\theta)$ in matrix form → sections 3 and 4;
3. the Hessian $\nabla^2 J(\theta)$ → section 5;
4. convexity, strict convexity and uniqueness of the minimiser → section 6;
5. consequences of convexity → section 7.

**How it is written.** Each transformation has a number (**T1, T2, …**) and three parts:

> **Before** → **After** · **Why** (the rule or property used, with the number **P** of the table in section 0)

No transformation joins two steps. If you get lost, find the last **T** you understood and carry on from there.

**Control example.** Each general result is tested on a small example, with one explanatory variable and three observations:

```math
\tilde X = \begin{bmatrix}1&1\\1&2\\1&3\end{bmatrix},\qquad y = \begin{bmatrix}1\\2\\2\end{bmatrix},\qquad \theta = \begin{bmatrix}b\\w\end{bmatrix},\qquad N = 3.
```

---

## 0. Notation and properties used

### 0.1 Symbols

| Symbol | Meaning | In CCPP |
|---|---|---|
| $N$ | number of observations (rows) | 6698 (training) |
| $p$ | number of explanatory variables | 4 (AT, V, AP, RH) |
| $x_{ij}$ | value of variable $j$ in observation $i$ | e.g. $x_{i1} = AT_i$ |
| $y_i$ | actual target value in observation $i$ | $PE_i$ (MW) |
| $w = (w_1,\dots,w_p)$ | weights | 4 numbers |
| $b$ | intercept | 1 number |
| $\theta = (\theta_0,\theta_1,\dots,\theta_p)$ | all parameters: $\theta_0 = b$, $\theta_j = w_j$ | 5 numbers |
| $\tilde X_{ij}$ | entry $(i,j)$ of the augmented matrix: $\tilde X_{i0} = 1$, $\tilde X_{ij} = x_{ij}$ for $j \ge 1$ | $N\times 5$ |
| $r_i$ | residual of observation $i$: prediction − actual | MW |
| $H$ | Hessian of $J$ | $5\times 5$ |
| $j, k, l$ | parameter indices, from $0$ to $p$ | |
| $i$ | observation index, from $1$ to $N$ | |

### 0.2 Properties (the "toolbox")

| # | Property | Small example |
|---|---|---|
| **P1** | Derivative of a sum = sum of derivatives: $\dfrac{\partial}{\partial t}\sum_i f_i = \sum_i \dfrac{\partial f_i}{\partial t}$ | $(t^2 + 3t)' = 2t + 3$ |
| **P2** | Constants come out of the derivative and the sum: $`\dfrac{\partial}{\partial t}(c\,f) = c\,\dfrac{\partial f}{\partial t}`$ | $(5t^2)' = 5\cdot 2t$ |
| **P3** | Chain rule for a square: $`\dfrac{\partial}{\partial t}\big(g(t)\big)^2 = 2\,g(t)\,\dfrac{\partial g}{\partial t}`$ | $\big((3t-6)^2\big)' = 2(3t-6)\cdot 3$ |
| **P4** | Partial derivative: differentiate in one variable with the others frozen | $\dfrac{\partial}{\partial w}(b + 2w) = 2$ |
| **P5** | Kronecker delta: $\dfrac{\partial\theta_j}{\partial\theta_k} = \delta_{jk}$ (1 if $j = k$, 0 if not) | $\partial b/\partial b = 1$, $\partial w/\partial b = 0$ |
| **P6** | "Sifting" of the delta: $`\sum_j a_j\,\delta_{jk} = a_k`$ | $a_0\cdot 0 + a_1\cdot 1 + a_2\cdot 0 = a_1$ |
| **P7** | Matrix × vector product: $`(A v)_i = \sum_j A_{ij}\,v_j`$ | |
| **P8** | Transpose: $`(A^\top)_{ij} = A_{ji}`$ | |
| **P9** | Transpose of a product: $(AB)^\top = B^\top A^\top$ | $(Av)^\top = v^\top A^\top$ |
| **P10** | A number equals its transpose: $s^\top = s$ | $y^\top \tilde X\theta = \theta^\top\tilde X^\top y$ |
| **P11** | Squared norm: $\lVert v\rVert^2 = \sum_i v_i^2 = v^\top v \ge 0$, and it is 0 only if $v = 0$ | $\lVert(3,4)\rVert^2 = 25$ |
| **P12** | Distributivity: $(a - b)^\top(c - d) = a^\top c - a^\top d - b^\top c + b^\top d$ | |
| **P13** | $A^\top A$ is always symmetric: $(A^\top A)^\top = A^\top A$ | uses P9 |
| **P14** | Spectral theorem: a symmetric matrix can be written $H = V\Lambda V^\top$, with $V^\top V = I$ and $\Lambda$ diagonal | |

---

## 1. The cost function and its rewriting

Starting point, as the assignment defines the objective function:

```math
J(w,b) = \frac{1}{2N}\sum_{i=1}^{N}\left(w^\top x_i + b - y_i\right)^2
```

### T1 · Expand the inner product and treat $b$ as the "weight of the column of 1s"

**Before:**
```math
w^\top x_i + b - y_i
```

**After:**
```math
\theta_0\cdot 1 + \theta_1x_{i1} + \dots + \theta_px_{ip} - y_i = \sum_{j=0}^{p}\tilde X_{ij}\,\theta_j - y_i
```

**Why.** $w^\top x_i = \sum_j w_jx_{ij}$ (P7 with one row); $\theta_0 = b$ multiplies the column of 1s ($\tilde X_{i0} = 1$).

### T2 · Name the residual

```math
\boxed{r_i(\theta) = \sum_{j=0}^{p}\tilde X_{ij}\,\theta_j - y_i}
\qquad\Longrightarrow\qquad
\boxed{J(\theta) = \frac{1}{2N}\sum_{i=1}^{N} r_i(\theta)^2}
```

**Why.** It is only a name. $r_i$ depends on $\theta$; the $\tilde X_{ij}$ and $y_i$ are data, that is, constants.

### T3 · Matrix form of $J$

**Before:**
```math
J = \frac{1}{2N}\sum_{i=1}^{N} r_i^2
```

**After:**
```math
\boxed{J(\theta) = \frac{1}{2N}\,\lVert\tilde X\theta - y\rVert^2}
```

**Why.** $\sum_i r_i^2 = \lVert r\rVert^2$ (P11), and by P7 entry $i$ of $\tilde X\theta$ is $\sum_j\tilde X_{ij}\theta_j$, so $r = \tilde X\theta - y$.

### ✔ Check in the example: $J$ as a polynomial

With $`r_i = b + w\,x_i - y_i`$ and $x = (1, 2, 3)$, $y = (1, 2, 2)$, expand each square and add:

| Term | Sum | Value |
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

Everything derived in general has to agree with this polynomial.

---

## 2. Item 1: $\nabla_w J$ and $\partial J/\partial b$ (route through sums)

Goal: compute $\dfrac{\partial J}{\partial\theta_k}$ for any $k$, from $0$ to $p$.

### T4 · Take the constant out and move the derivative inside the sum

**Before:**
```math
\frac{\partial J}{\partial\theta_k} = \frac{\partial}{\partial\theta_k}\left[\frac{1}{2N}\sum_{i=1}^{N} r_i^2\right]
```

**After:**
```math
\frac{\partial J}{\partial\theta_k} = \frac{1}{2N}\sum_{i=1}^{N}\frac{\partial\,(r_i^2)}{\partial\theta_k}
```

**Why.** $\frac{1}{2N}$ is constant (P2) and the derivative of a sum is the sum of the derivatives (P1).

### T5 · Chain rule on the square

**Before:**
```math
\frac{\partial\,(r_i^2)}{\partial\theta_k}
```

**After:**
```math
2\,r_i\,\frac{\partial r_i}{\partial\theta_k}
```

**Why.** P3, with $g = r_i$.

### T6 · Derivative of the residual

**Before:**
```math
\frac{\partial r_i}{\partial\theta_k} = \frac{\partial}{\partial\theta_k}\left(\sum_{j=0}^{p}\tilde X_{ij}\theta_j - y_i\right)
```

**Step a:** term by term (P1), with $y_i$ constant:
```math
= \sum_{j=0}^{p}\tilde X_{ij}\,\frac{\partial\theta_j}{\partial\theta_k}
```

**Step b:** Kronecker delta (P5):
```math
= \sum_{j=0}^{p}\tilde X_{ij}\,\delta_{jk}
```

**After** (sifting of the delta, P6):
```math
\boxed{\frac{\partial r_i}{\partial\theta_k} = \tilde X_{ik}}
```

**In words.** Moving only $\theta_k$, the residual changes at the rate of the value that multiplies $\theta_k$. For $b$ it is 1; for $w_{AT}$ it is $AT_i$.

### T7 · Join T4, T5 and T6 and cancel the 2 with the ½

**Before:**
```math
\frac{1}{2N}\sum_{i=1}^{N} 2\,r_i\,\tilde X_{ik}
```

**After:**
```math
\boxed{\frac{\partial J}{\partial\theta_k} = \frac{1}{N}\sum_{i=1}^{N}\tilde X_{ik}\,r_i}
```

**Why.** The 2 is constant and comes out of the sum (P2); $\tfrac{2}{2N} = \tfrac1N$. This is why the ½ is in the definition of $J$.

### T8 · The two forms the assignment asks for

With $k = 0$ ($\tilde X_{i0} = 1$) and $k = j \ge 1$ ($\tilde X_{ij} = x_{ij}$):

```math
\boxed{\frac{\partial J}{\partial b} = \frac{1}{N}\sum_{i=1}^{N} r_i
\qquad\qquad
\nabla_w J = \frac{1}{N}\sum_{i=1}^{N} r_i\,x_i}
```

where component $j$ of $\nabla_w J$ is $`\frac{1}{N}\sum_i x_{ij}\,r_i`$.

**Reading.** For $b$: the mean of the residuals. For $w_j$: the mean of the residuals weighted by variable $j$.

### ✔ Check in the example

Differentiating the polynomial directly (P1, P2, P4):

```math
\frac{\partial J}{\partial b} = b + 2w - \frac53, \qquad \frac{\partial J}{\partial w} = 2b + \frac{14}{3}w - \frac{11}{3}.
```

At the point $\theta = (0, 1)$:
- from the polynomial: $\partial J/\partial b = \tfrac13$ and $\partial J/\partial w = 1$;
- from formula T8: the residuals are $r = (0, 0, 1)$, so $\partial J/\partial b = \tfrac13(0 + 0 + 1) = \tfrac13$ ✓ and $\partial J/\partial w = \tfrac13(1\cdot0 + 2\cdot0 + 3\cdot1) = 1$ ✓.

---

## 3. Item 2: the gradient in matrix form

### T9 · Stack the derivatives

**Before:** $p + 1$ separate derivatives, $\dfrac{\partial J}{\partial\theta_0}, \dots, \dfrac{\partial J}{\partial\theta_p}$.

**After:**
```math
\nabla J(\theta) =
\frac{1}{N}
\begin{bmatrix}\sum_i\tilde X_{i0}\,r_i\\ \vdots\\ \sum_i\tilde X_{ip}\,r_i\end{bmatrix}
```

**Why.** The gradient is the vector of partial derivatives, in the order of the parameters.

### T10 · Recognise a matrix × vector product

**Before:** entry $k$ $`= \sum_{i=1}^{N}\tilde X_{ik}\,r_i`$.

**After:**
```math
\sum_{i=1}^{N}(\tilde X^\top)_{ki}\,r_i = \left(\tilde X^\top r\right)_k
```

**Why.** P8 and then P7, with $A = \tilde X^\top$ ($(p+1)\times N$) and $v = r$ ($N\times 1$).

### T11 · Final form

```math
\boxed{\nabla J(\theta) = \frac{1}{N}\,\tilde X^\top\left(\tilde X\theta - y\right)}
```

**Why.** $r = \tilde X\theta - y$ (T3).

**Dimensions:** $(5 \times N)(N \times 1) = 5 \times 1$, one component per parameter. The first row of $\tilde X^\top$ (only 1s) gives $\partial J/\partial b$, and the others give $\nabla_w J$, as in T8. In the code: `Xtil.T @ (Xtil @ theta - y) / N`.

---

## 4. The same calculation through the matrix route (independent check)

Now we differentiate without expanding the sums, only with matrix rules. If the result is the same, the two routes confirm each other.

### T12 · Expand the squared norm

**Before:**
```math
\lVert\tilde X\theta - y\rVert^2
```

**Step a:** P11:
```math
(\tilde X\theta - y)^\top(\tilde X\theta - y)
```

**Step b:** P12 and P9:
```math
\theta^\top\tilde X^\top\tilde X\theta - \theta^\top\tilde X^\top y - y^\top\tilde X\theta + y^\top y
```

**Step c:** $y^\top\tilde X\theta$ is a number, equal to its transpose $\theta^\top\tilde X^\top y$ (P10, P9).

**After:**
```math
\boxed{\lVert\tilde X\theta - y\rVert^2 = \theta^\top\underbrace{\tilde X^\top\tilde X}_{A}\theta \;-\; 2\,\underbrace{(\tilde X^\top y)}_{c}{}^\top\theta \;+\; y^\top y}
```

It is the matrix version of $(a - b)^2 = a^2 - 2ab + b^2$. $A$ is symmetric (P13).

### T13 · Two differentiation rules, proved entry by entry

**R1:** $\nabla_\theta(c^\top\theta) = c$.

```math
\frac{\partial}{\partial\theta_k}\sum_j c_j\theta_j = \sum_j c_j\,\delta_{jk} = c_k
```

(P1, P2, P5 e P6.)

**R2:** $\nabla_\theta(\theta^\top A\theta) = 2A\theta$, for symmetric $A$.

**Step a:** with sums (P7 twice), $`\theta^\top A\theta = \sum_j\sum_l \theta_j\,A_{jl}\,\theta_l`$.

**Step b:** product rule, $(uv)' = u'v + uv'$:
```math
\frac{\partial}{\partial\theta_k}\theta^\top A\theta = \sum_j\sum_l\left(\delta_{jk}A_{jl}\theta_l + \theta_jA_{jl}\delta_{lk}\right) = \sum_l A_{kl}\theta_l + \sum_j\theta_jA_{jk}
```

**Step c:** $A_{jk} = A_{kj}$ (symmetry), so the two sums are equal:
```math
= 2\sum_l A_{kl}\theta_l = 2\,(A\theta)_k
```

It is the analogue of $(a x^2)' = 2ax$.

### T14 · Apply the rules and multiply by $\tfrac{1}{2N}$

**Before:**
```math
\nabla J = \frac{1}{2N}\,\nabla\left[\theta^\top A\theta - 2\,c^\top\theta + y^\top y\right]
```

**Step a:** R2 on the 1st term, R1 on the 2nd, and $y^\top y$ does not depend on $\theta$:
```math
\frac{1}{2N}\left(2\tilde X^\top\tilde X\theta - 2\tilde X^\top y\right)
```

**After:**
```math
\boxed{\nabla J(\theta) = \frac1N\tilde X^\top(\tilde X\theta - y)}
```

Equal to T11 ✓. The two routes confirm each other.

---

## 5. Item 3: the Hessian

### T15 · Differentiate the derivative

```math
H_{kl} = \frac{\partial^2 J}{\partial\theta_l\,\partial\theta_k} = \frac{\partial}{\partial\theta_l}\left(\frac1N\sum_{i=1}^{N}\tilde X_{ik}\,r_i\right)
```

**Step a:** P1 and P2 ($\tilde X_{ik}$ is constant):
```math
\frac1N\sum_{i=1}^{N}\tilde X_{ik}\,\frac{\partial r_i}{\partial\theta_l}
```

**After** (T6 with $l$ in place of $k$):
```math
\boxed{H_{kl} = \frac1N\sum_{i=1}^{N}\tilde X_{ik}\,\tilde X_{il}}
```

**There is no $\theta$ in the result.** The Hessian is constant: the curvature of $J$ is the same at every point, as in $f(x) = 3x^2$, which has $f''(x) = 6$ everywhere.

### T16 · Matrix form

**Before:** entry $(k,l)$ $`= \frac1N\sum_i(\tilde X^\top)_{ki}\,\tilde X_{il}`$ (P8).

**After:**
```math
\boxed{H = \nabla^2 J(\theta) = \frac1N\,\tilde X^\top\tilde X}
```

**Why.** It is entry $(k,l)$ of the product $\tilde X^\top\tilde X$. Through the matrix route: differentiating $\nabla J = \frac1N\tilde X^\top\tilde X\theta - \frac1N\tilde X^\top y$ gives $\frac1N\tilde X^\top\tilde X$ (the derivative of $A\theta$ is $A$) and the constant term gives zero ✓.

$H$ is $5\times 5$ and symmetric, because $\tilde X_{ik}\tilde X_{il} = \tilde X_{il}\tilde X_{ik}$ (or P13).

### T17 · Reading the entries

| Entry | Formula | Meaning | Standardised data |
|---|---|---|---|
| $H_{00}$ | $\frac1N\sum_i 1\cdot 1$ | always 1 | 1 |
| $H_{0j}$ | $\frac1N\sum_i x_{ij}$ | mean of variable $j$ | 0 |
| $H_{jj}$ | $\frac1N\sum_i x_{ij}^2$ | mean of the squares | 1 |
| $H_{jl}$ | $\frac1N\sum_i x_{ij}x_{il}$ | "overlap" of variables $j$ and $l$ | correlation $r_{jl}$ |

The right-hand column is proved in [`standardisation_derivation.md`](standardisation_derivation.md#8-proof-with-standardised-data-the-hessian-is-the-correlation-matrix), T11 to T14.

### ✔ Check in the example

Differentiating the derivatives of the polynomial again:

| | $\partial/\partial b$ | $\partial/\partial w$ |
|---|---|---|
| $\partial J/\partial b = b + 2w - \tfrac53$ | $1$ | $2$ |
| $\partial J/\partial w = 2b + \tfrac{14}{3}w - \tfrac{11}{3}$ | $2$ | $\tfrac{14}{3}$ |

From formula T16:

```math
H = \frac13\begin{bmatrix}1+1+1 & 1+2+3\\1+2+3 & 1+4+9\end{bmatrix} = \begin{bmatrix}1&2\\2&\tfrac{14}{3}\end{bmatrix}\ ✓
```

---

## 6. Item 4: convexity, strict convexity and uniqueness

**Criterion.** A twice differentiable function is convex if the Hessian is positive semidefinite everywhere, that is, if $v^\top H v \ge 0$ for every $v$. If $v^\top H v > 0$ for every $v \ne 0$ (positive definite), the function is strictly convex.

### T18 · The Hessian is positive semidefinite

**Before:**
```math
v^\top H v
```

**Step a:** substitute $H$ (T16):
```math
\frac1N\,v^\top\tilde X^\top\tilde Xv
```

**Step b:** P9, $v^\top\tilde X^\top = (\tilde Xv)^\top$:
```math
\frac1N\,(\tilde Xv)^\top(\tilde Xv)
```

**After** (P11):
```math
\boxed{v^\top Hv = \frac1N\lVert\tilde Xv\rVert^2 \ \ge\ 0}
```

**Why ≥ 0.** It is a sum of squares. So $H$ is positive semidefinite and **$J$ is convex**, whatever the data.

### T19 · When it is exactly 0 (strict convexity)

**Before:**
```math
v^\top Hv = \frac1N\lVert\tilde Xv\rVert^2 = 0
```

**After:**
```math
\tilde X v = 0, \quad\text{that is,}\quad v_0\,\mathbf 1 + v_1\,x_{\cdot 1} + \dots + v_p\,x_{\cdot p} = 0
```

**Why.** P11: a norm is 0 only for the zero vector. $\tilde X v$ is a combination of the columns of $\tilde X$ with coefficients $v$.

**Conclusion.** If the $p+1$ columns are linearly independent, the only combination giving the zero vector is $v = 0$:

```math
\boxed{\mathrm{rank}(\tilde X) = p + 1 \;\Longrightarrow\; v^\top Hv > 0\ \text{ for every } v\ne 0 \;\Longrightarrow\; H \text{ positive definite} \;\Longrightarrow\; J \text{ strictly convex}}
```

**With eigenvalues.** If $Hv = \lambda v$ with $\lVert v\rVert = 1$, then $`v^\top Hv = \lambda\,v^\top v = \lambda`$. So $H$ is positive semidefinite ⟺ all $\lambda \ge 0$, and positive definite ⟺ all $\lambda > 0$.

**In CCPP.** $\mathrm{rank}(\tilde X) = 5$. The smallest eigenvalues of $H$ are $2.35 \times 10^{-5}$ with raw data and $0.1021$ with standardised data: both positive, so $J$ is strictly convex in both cases.

**When it fails.** If AP were exactly constant, equal to 1013, its column would be $1013\cdot\mathbf 1$, and $v = (1013, 0, 0, -1, 0)$ would give $\tilde X v = 0$. In that direction the curvature would be zero, and $b$ and $w_{AP}$ could trade value without changing $J$: there would be infinitely many minimisers. In CCPP, AP varies little, so the columns are independent but **almost** dependent. That is what gives the tiny $\lambda_{\min}$ of the raw data.

### T20 · Exact expansion of $J$ around a stationary point (uniqueness)

Let $`\theta^*`$ be a point with $`\nabla J(\theta^*) = 0`$ and $d$ any displacement.

**Before:**
```math
J(\theta^* + d) = \frac1{2N}\lVert\tilde X(\theta^* + d) - y\rVert^2
```

**Step a:** with $`r^* = \tilde X\theta^* - y`$:
```math
= \frac1{2N}\lVert r^* + \tilde Xd\rVert^2
```

**Step b:** $\lVert u + v\rVert^2 = \lVert u\rVert^2 + 2u^\top v + \lVert v\rVert^2$ (P11, P12, P10):
```math
= \frac1{2N}\lVert r^*\rVert^2 + \frac1N(r^*)^\top\tilde Xd + \frac1{2N}\lVert\tilde Xd\rVert^2
```

**Step c:** recognise each term:
- $`\frac1{2N}\lVert r^*\rVert^2 = J(\theta^*)`$;
- $`\frac1N(r^*)^\top\tilde Xd = d^\top\left(\frac1N\tilde X^\top r^*\right) = d^\top\nabla J(\theta^*) = 0`$ (P10, P9 and T11);
- $\frac1{2N}\lVert\tilde Xd\rVert^2 = \frac12 d^\top Hd$ (T18).

**After:**
```math
\boxed{J(\theta^* + d) = J(\theta^*) + \tfrac12\,d^\top H\,d}
```

**Consequence.** If $H$ is positive definite (T19), $d^\top Hd > 0$ for every $d \ne 0$: any move away from $`\theta^*`$ increases $`J`$. So $`\theta^*`$ is the **only** minimiser. The equality is exact, with no Taylor approximations, because $J$ is quadratic.

### ✔ Check in the example

The stationary point solves $\nabla J = 0$: $b + 2w = \tfrac53$ and $2b + \tfrac{14}{3}w = \tfrac{11}{3}$, so $`\theta^* = (\tfrac23, \tfrac12)`$. The predictions are $(\tfrac76, \tfrac53, \tfrac{13}{6})$, the residuals $`r^* = (\tfrac16, -\tfrac13, \tfrac16)`$ and $`J(\theta^*) = \tfrac{1}{6}\cdot\tfrac{6}{36} = \tfrac{1}{36}`$.

With $`d = (0, 1) - \theta^* = (-\tfrac23, \tfrac12)`$: $\tfrac12 d^\top H d = \tfrac12\left(\tfrac49 - \tfrac43 + \tfrac76\right) = \tfrac{5}{36}$, and $`J(\theta^*) + \tfrac{5}{36} = \tfrac{6}{36} = \tfrac16`$. From the polynomial, $J(0, 1) = \tfrac16(14 - 22 + 9) = \tfrac16$ ✓.

---

## 7. Item 5: consequences of convexity

### T21 · Tangent plane inequality (local minimum = global minimum)

In the expansion of T20, but around **any** point $\theta_0$ (without requiring a zero gradient), the middle term stays:

**Before:**
```math
J(\theta_0 + d) = J(\theta_0) + d^\top\nabla J(\theta_0) + \tfrac12\,d^\top H\,d
```

**After:**
```math
\boxed{J(\theta) \ \ge\ J(\theta_0) + \nabla J(\theta_0)^\top(\theta - \theta_0)}
```

**Why.** $\tfrac12 d^\top H d \ge 0$ (T18), and $d = \theta - \theta_0$. A convex function is never below its tangent planes.

**Consequence.** If $\nabla J(\theta_0) = 0$, we get $J(\theta) \ge J(\theta_0)$ for every $\theta$: any point with zero gradient, and therefore any local minimum, is a **global minimum**.

### T22 · The gradient written with $`\theta^*`$

**Before:**
```math
\nabla J(\theta) = \frac1N\tilde X^\top\tilde X\theta - \frac1N\tilde X^\top y
```

**Step a:** at the minimum, $`\nabla J(\theta^*) = 0`$ gives the normal equations $`\tilde X^\top y = \tilde X^\top\tilde X\theta^*`$:
```math
= \frac1N\tilde X^\top\tilde X\theta - \frac1N\tilde X^\top\tilde X\theta^*
```

**After:**
```math
\boxed{\nabla J(\theta) = H\,(\theta - \theta^*)}
```

**Check in the example:** at $\theta = (0, 1)$, $`H(\theta - \theta^*) = \left(-\tfrac23 + 1,\ -\tfrac43 + \tfrac73\right) = \left(\tfrac13,\ 1\right)`$, equal to the gradient of section 2 ✓.

### T23 · Distance to the minimum bounded by the gradient

Let $`d = \theta - \theta^*`$ and $H = V\Lambda V^\top$ (P14), with $c = V^\top d$, so that $\lVert c\rVert = \lVert d\rVert$.

**Before:**
```math
\lVert\nabla J(\theta)\rVert^2 = \lVert Hd\rVert^2 = d^\top H^2 d
```

**Step a:** $H^2 = V\Lambda V^\top V\Lambda V^\top = V\Lambda^2V^\top$:
```math
= c^\top\Lambda^2 c = \sum_k\lambda_k^2\,c_k^2
```

**Step b:** each $\lambda_k \ge \lambda_{\min} > 0$:
```math
\ge \lambda_{\min}^2\sum_k c_k^2 = \lambda_{\min}^2\lVert d\rVert^2
```

**After** (square root of both sides):
```math
\boxed{\lVert\theta - \theta^*\rVert \le \frac{\lVert\nabla J(\theta)\rVert}{\lambda_{\min}}}
```

### What this means for gradient descent

1. **There are no false local minima** where the algorithm could get stuck (T21).
2. **The initialisation does not change the destination.** The minimiser is unique (T20), so every initialisation leads to the same $`\theta^*`$, if the algorithm converges. Only the number of iterations changes.
3. **Zero gradient ⇒ we have arrived.** It makes sense to stop when $\lVert\nabla J\rVert < \varepsilon$. But a **small** gradient is not a **zero** gradient: by T23, the criterion guarantees $`\lVert\theta - \theta^*\rVert < \varepsilon/\lambda_{\min}`$. With standardised data, $`1/\lambda_{\min} = 1/0.1021 \approx 9.8`$. With raw data, $`1/\lambda_{\min} \approx 4.3 \times 10^{4}`$: the gradient may be tiny with $`\theta`$ still far from $`\theta^*`$.

---

## 8. Summary

| Result | Item | Where |
|---|---|---|
| $\dfrac{\partial J}{\partial b} = \dfrac1N\sum_i r_i$ and $`\nabla_w J = \dfrac1N\sum_i r_i\,x_i`$ | 1 | T4 to T8 |
| $\nabla J(\theta) = \dfrac1N\tilde X^\top(\tilde X\theta - y)$, by two routes | 2 | T9 to T14 |
| $\nabla^2 J(\theta) = \dfrac1N\tilde X^\top\tilde X$, constant and symmetric | 3 | T15 to T17 |
| $v^\top H v = \frac1N\lVert\tilde X v\rVert^2 \ge 0$: $J$ is convex | 4 | T18 |
| $\mathrm{rank}(\tilde X) = p+1$ ⇒ $H$ positive definite ⇒ unique minimiser | 4 | T19, T20 |
| Local minimum = global minimum; $`\nabla J = H(\theta - \theta^*)`$; $`\lVert\theta - \theta^*\rVert \le \lVert\nabla J\rVert/\lambda_{\min}`$ | 5 | T21 to T23 |

Sources: [assignment](../assignment/assignment.md), section 3.1; Aggarwal [[1]](../../README.md#references), sections 3.3.8 (positive semidefinite matrices), 4.3 (convex functions) and 4.6.2 (matrix calculus identities); Bishop [[2]](../../README.md#references), section 3.1.1.
