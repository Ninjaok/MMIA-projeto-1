# MMAI - Mathematical Methods in Artificial Intelligence

<p align="center">
  <img src="docs/logo/logo_isel.png" alt="ISEL logo" width="100%">
</p>

---

**Institution:** [Instituto Politécnico de Lisboa](https://www.ipl.pt/)  
**School:** [ISEL - Instituto Superior de Engenharia de Lisboa](https://www.isel.pt/)  
**Repository:** [MMIA-projeto-1](https://github.com/Ninjaok/MMIA-projeto-1)  
**Degree:** [MSc in Applied Mathematics for Industry](https://www.isel.pt/curso/mestrado/mestrado-em-matematica-aplicada-para-industria)  
**Course:** [Mathematical Methods in Artificial Intelligence (Métodos Matemáticos em Inteligência Artificial)](https://www.isel.pt/mmai/metodos-matematicos-em-inteligencia-artificial)  
**Lecturer:** [Luís Silva](https://www.isel.pt/docentes/luis-manuel-ferreira-da-silva)  

---

<p align="center">
  <b>English</b><img src="docs/logo/spacer.png" alt="" width="15%" height="1"><a href="README.pt.md">Portuguese</a>
</p>

## Contents

1. [Team](#team)
2. [Keywords](#keywords)
3. [Description](#description)
4. [How to Run](#how-to-run)
   - [Windows](#windows)
   - [Linux / macOS](#linux--macos)
5. [Goal](#goal)
   - [Repository structure](#repository-structure)
6. [Introduction](#introduction)
   - [Dataset preparation and validation](#dataset-preparation-and-validation)
   - [Analysis of the descriptive statistics](#analysis-of-the-descriptive-statistics)
   - [Correlations](#correlations)
   - [Correlation with PE](#correlation-with-pe)
   - [Dataset split](#dataset-split)
7. [Standardisation and matrix X̃](#standardisation-and-matrix-x̃)
   - [Development](#development)
   - [Theoretical background](#theoretical-background)
8. [Reference solution θ\*](#reference-solution-θ)
   - [Solving by QR](#solving-by-qr)
   - [Checking the QR decomposition](#checking-the-qr-decomposition)
   - [Right-hand side of the system](#right-hand-side-of-the-system)
   - [Computing and checking θ\*](#computing-and-checking-θ)
   - [Checking QR and θ\*](#checking-qr-and-θ)
   - [Formulas for the Hessian and the conditioning](#formulas-for-the-hessian-and-the-conditioning)
   - [Eigenvalues of the Hessian and condition number](#eigenvalues-of-the-hessian-and-condition-number)
   - [Visualising J in ℝ³](#visualising-j-in-ℝ³)
   - [Conclusions on the reference solution and the conditioning](#conclusions-on-the-reference-solution-and-the-conditioning)
9. [Implementation of GD, SGD and mini-batch](#implementation-of-gd-sgd-and-mini-batch)
   - [Cuts of J at the starting point θ = 0](#cuts-of-j-at-the-starting-point-θ--0)
   - [First test of gradient descent (full batch)](#first-test-of-gradient-descent-full-batch)
   - [Test of the training function with mini-batches](#test-of-the-training-function-with-mini-batches)
   - [Stopping criteria and metrics](#stopping-criteria-and-metrics)
   - [Logs and learning rate decay](#logs-and-learning-rate-decay)
   - [Evaluation metrics](#evaluation-metrics)
   - [Implementation summary](#implementation-summary)
10. [Learning rate](#learning-rate)
11. [Mini-batch size](#mini-batch-size)
    - [A side note: batch size when there are several minima](#a-side-note-batch-size-when-there-are-several-minima)
12. [Initialisation](#initialisation)
13. [Learning rate decay](#learning-rate-decay)
14. [Experimental comparison](#experimental-comparison)
15. [Required results](#required-results)
16. [Integration and validation](#integration-and-validation)
17. [Conclusion](#conclusion)
18. [Work plan](#work-plan)
19. [References](#references)
20. [License](#license)

## Team

- [Luan Ribeiro](https://github.com/Ninjaok) - 54993
- [Artur Albuquerque](https://www.linkedin.com/in/artur-albuquerque/) - 55793

## Keywords

Gradient Descent; Linear Regression; Convex Optimization; Convergence Analysis; Mean Squared Error (MSE); Stochastic Gradient Descent; Learning Rate; Condition Number; Moore-Penrose Pseudoinverse.

## Description

The [MMIA-projeto-1](https://github.com/Ninjaok/MMIA-projeto-1) project presents mathematical methods implemented from scratch, a systematic exploration of hyperparameters, the processing and analysis of a dataset and a critical assessment of the results. The aim is to show skills in numerical optimisation and data analysis, applying mathematical and computational knowledge to formulate regression problems as optimisation problems.

## How to Run

The project runs locally, without Google Colab or Jupyter. All the code is in [`gd_ccpp.py`](gd_ccpp.py), split into `# %%` cells that can also be run one by one in VS Code or Spyder. The notes and conclusions of each section start at the [Introduction](#introduction). The assignment is in [`docs/assignment/assignment.md`](docs/assignment/assignment.md) ([original PDF](docs/assignment/assignment.pdf), in Portuguese).

**Requirements:** Python 3.9 or later, with `numpy`, `pandas` and `matplotlib` (see [`requirements.txt`](requirements.txt)).

<p align="center">
  <img hspace="12" alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
  <img hspace="12" alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white">
  <img hspace="12" alt="Pandas" src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white">
  <img hspace="12" alt="Matplotlib" src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square&logo=matplotlib&logoColor=white">
  <img hspace="12" alt="LaTeX" src="https://img.shields.io/badge/LaTeX-008080?style=flat-square&logo=latex&logoColor=white">
  <img hspace="12" alt="Markdown" src="https://img.shields.io/badge/Markdown-000000?style=flat-square&logo=markdown&logoColor=white">
  <img hspace="12" alt="Git" src="https://img.shields.io/badge/Git-F05032?style=flat-square&logo=git&logoColor=white">
  <img hspace="12" alt="GitHub" src="https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white">
</p>

### Windows

```powershell
git clone https://github.com/Ninjaok/MMIA-projeto-1.git
cd MMIA-projeto-1

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python gd_ccpp.py
```

### Linux / macOS

```bash
git clone https://github.com/Ninjaok/MMIA-projeto-1.git
cd MMIA-projeto-1

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python gd_ccpp.py
```

The Portuguese version of the script, [`gd_ccpp.pt.py`](gd_ccpp.pt.py), does the same calculations and writes the figures with Portuguese labels to `docs/figures/pt/`.

## Goal

The goal is to understand how gradient descent methods behave in regression, analysing the mathematical foundations behind their use in optimisation problems: the relation between the gradient, the Hessian and the properties of the cost function, in particular convexity and the conditions that affect convergence.

It also aims to assess the influence of the hyperparameters on the learning process, identifying the conditions for efficient and stable convergence, and to compare the three variants in computational performance, solution quality and generalisation, identifying the advantages and limitations of each approach.

### Repository structure

```text
MMIA-projeto-1/
├── data/              CCPP dataset (CSV), UCI description and exports
├── docs/
│   ├── assignment/    assignment (Markdown and PDF)
│   ├── derivations/   theory and standardisation derivations
│   ├── figures/       figures (en, pt) and the plot theme
│   ├── formulas/      formula catalogue and calculations
│   └── logo/          images of the README header
├── presentation/      slides (PowerPoint)
├── reports/           full and summary reports (PDF)
├── gd_ccpp.py         code of the project
├── gd_ccpp.pt.py      the same code in Portuguese
└── requirements.txt
```

The figure style is described in [`docs/figures/plot_theme.md`](docs/figures/plot_theme.md). The colours are in [`plot_theme.py`](docs/figures/plot_theme.py), shared by both scripts.

## Introduction

The formulas of the report are gathered in [`docs/formulas/formulas.md`](docs/formulas/formulas.md), each with an identifier (F01, F02, …). In the text, each formula is written in full, followed by its identifier, which links to the entry in the catalogue. The numerical calculations, step by step, are in [`docs/formulas/calculations.md`](docs/formulas/calculations.md).

### Dataset preparation and validation

We loaded the CCPP dataset and confirmed that it has **N = 9568 observations**, with no missing values. The data comes from the first sheet of the original file `Folds5x2_pp.xlsx`, exported to [`data/ccpp.csv`](data/ccpp.csv).

During validation we found **41 duplicated rows**, about **0.43% of the observations**. These rows have identical values in all five columns. We also checked that there are no observations with equal AT, V, AP and RH but different PE.

We decided **not to remove the duplicated observations**, since, according to the assignment, removing them changes the means and standard deviations by less than 0.03. This variation is negligible, so keeping every observation does not meaningfully affect the results.

Sources: [assignment](docs/assignment/assignment.md), section 2; data [[6]](#references).

### Analysis of the descriptive statistics

We compute the descriptive statistics, the distributions of the 5 variables and the correlation matrix. We then identify the differences of scale and their consequences for the optimisation.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/figures/en/boxplots/01_boxplot_ap.png" alt="Boxplot of AP (ambient pressure, mbar) with the distribution behind, the mean, the median, the outliers and the descriptive statistics" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="docs/figures/en/boxplots/01_boxplot_at.png" alt="Boxplot of AT (ambient temperature, °C) with the distribution behind, the mean, the median, the outliers and the descriptive statistics" width="100%">
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/figures/en/boxplots/01_boxplot_v.png" alt="Boxplot of V (exhaust vacuum, cm Hg) with the distribution behind, the mean, the median, the outliers and the descriptive statistics" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="docs/figures/en/boxplots/01_boxplot_rh.png" alt="Boxplot of RH (relative humidity, %) with the distribution behind, the mean, the median, the outliers and the descriptive statistics" width="100%">
    </td>
  </tr>
<tr>
  <td colspan="2" align="center" valign="top">
    <img src="docs/figures/en/boxplots/01_boxplot_pe.png" alt="Boxplot of PE (net electrical energy output, MW) with the distribution behind, the mean, the median, the outliers and the descriptive statistics" width="50%">
  </td>
</tr>
</table>

The boxplots and the kurtosis show six main points:

- **Very different scales.** AP is concentrated near 1013 mbar, while AT, V and RH lie between 0 and 100. The mean of AP is 51.56 times that of AT. With such a difference, a step that suits one weight may be too large for another, which is why the section [Standardisation and matrix X̃](#standardisation-and-matrix-x̃) standardises the data.
- **AP hardly varies.** The AP box (Q1 to Q3) is only 8.16 mbar wide, and the ratio std/mean is 0.0059, against 0.1992 to 0.3792 for the other explanatory variables. Without standardisation, the AP column is almost proportional to the column of 1s of the intercept b, and the effect of b mixes with that of the AP weight.
- **Few outliers.** Only AP (88: 15 below and 73 above) and RH (12, all of low humidity) have them. AT, V and PE have none. There are 100 observations in total, about 1% of the data.
- **No strong skewness.** In every variable the mean is close to the median, with a maximum difference of 2.82 MW in PE.
- **No variable has heavy tails.** The excess kurtosis, $k = \frac{m_4}{m_2^2} - 3$, is 0 for the normal; below 0 the distribution is **platykurtic** (flat, light tails) and above 0 it is **leptokurtic** (peaked, heavy tails). No variable is leptokurtic, so no extreme values dominate the quadratic cost J or the gradient.
  - **AT, V and PE are platykurtic** ($k$ = −1.04, −1.44 and −1.05). The distribution behind the boxplots is wide and has two peaks, which flatten its shape. V is the flattest variable.
  - **AP is mesokurtic** ($k$ = 0.09), the closest to the normal, with a single peak. Its 88 outliers do not come from heavy tails but from the very narrow box, which shortens the whiskers.
  - **RH is slightly platykurtic** ($k$ = −0.44). It has a single peak and a longer tail towards low humidity, where its 12 outliers are.
- **The distribution behind shows shapes that the mean and the median hide.**
  - **AT and PE have two peaks**: in AT, near 14 °C and 25 °C (the larger); in PE, near 440 MW (the larger) and 465 MW. The main peaks are on opposite sides of the scale, temperature at high values and energy at low ones, which agrees with the negative correlation between them (−0.9481).
  - **V has a narrow peak** near 41 cm Hg and a wide region between 60 and 72 cm Hg. There are 13 observations between 25.36 and 27.2 cm Hg, separate from the rest, which start above 32.8 cm Hg.
  - **AP has a single peak**, near 1013 mbar.
  - **RH is concentrated between 60% and 90%**, with a left tail down to 25.56%.
  - Linear regression does not require normally distributed variables, so none of these shapes prevents the fit.

RH reaches 100.16%, with 55 observations above 100%, which is not physically expected. The dataset does not document the cause; the most likely explanation is sensor noise.

### Correlations

We measure the linear relation between each pair of variables with the Pearson correlation coefficient,

```math
r_{xy} = \frac{\sum_i (x_i - \bar x)(y_i - \bar y)}{\sqrt{\sum_i (x_i - \bar x)^2}\,\sqrt{\sum_i (y_i - \bar y)^2}}, \qquad -1 \le r_{xy} \le 1.
```

> Formula **[F01](docs/formulas/formulas.md#F01)**: Pearson correlation coefficient.

Close to 1, both variables rise together; close to −1, when one rises the other falls; close to 0, there is no linear relation. The correlation matrix of the five variables, computed over the 9568 observations, is:

<table>
  <tr>
    <td align="center">
      <img src="docs/figures/en/heatmaps/02_correlation_matrix.png" alt="Heat map of the Pearson correlations between AT, V, AP, RH and PE, showing only the pairs below the diagonal" width="100%">
    </td>
  </tr>
</table>

Since the matrix is symmetric and the diagonal is always 1, the map shows only the 10 pairs below the diagonal, on a scale from red (−1) to green (+1), through yellow (0).

### Correlation with PE

The table classifies the correlation of each explanatory variable with PE. The square $r^2$ is the fraction of the variation of PE that the variable alone explains through a straight line.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/figures/en/scatter_plots/03_correlation_pe_at.png" alt="Scatter of PE against AT, with the least squares line and the 95% prediction band" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="docs/figures/en/scatter_plots/03_correlation_pe_v.png" alt="Scatter of PE against V, with the least squares line and the 95% prediction band" width="100%">
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/figures/en/scatter_plots/03_correlation_pe_ap.png" alt="Scatter of PE against AP, with the least squares line and the 95% prediction band" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="docs/figures/en/scatter_plots/03_correlation_pe_rh.png" alt="Scatter of PE against RH, with the least squares line and the 95% prediction band" width="100%">
    </td>
  </tr>
</table>

Each plot shows the cloud of points of PE against one explanatory variable, the least squares line (green, the colour of PE) and the **95% prediction band** (gray). The band shows where a new observation of PE is expected for each value of the variable:

```math
\hat y(x) \pm t_{0.975;\,n-2}\; s\, \sqrt{1 + \frac{1}{n} + \frac{(x - \bar x)^2}{S_{xx}}}, \qquad s = \sqrt{\frac{\sum_i (y_i - \hat y_i)^2}{n - 2}}, \qquad S_{xx} = \sum_i (x_i - \bar x)^2,
```

> Formula **[F02](docs/formulas/formulas.md#F02)**: 95% prediction band.

with $`t_{0.975;\,n-2} \approx 1.96`$, because $n = 9568$. The term $1$ inside the root is the noise of each observation; the other two are the uncertainty of the line itself.

| Variable | Half-width of the band (at the mean of x) | Points inside the band |
| :---: | :---: | :---: |
| AT | ± 10.6 MW | 95.3% |
| V | ± 16.5 MW | 94.2% |
| AP | ± 28.6 MW | 95.8% |
| RH | ± 30.8 MW | 97.5% |

- **The width of the band follows the strength of the correlation.** With AT, a line predicts PE with an error of about ±10.6 MW; with RH, the error reaches ±30.8 MW, almost the whole range of PE (75.5 MW). A weak correlation leaves PE mostly unexplained.
- **The coverage confirms the band.** Between 94.2% and 97.5% of the points fall inside it, close to the expected 95%. The deviations come from the residuals not being exactly normal nor having the same spread along x: in V, for instance, the points form vertical groups.
- **Why not the confidence band.** The confidence band shows only the uncertainty of the line (without the term $1$). With 9568 observations it is very narrow, from ±0.3 MW for AT to ±1 MW for AP, and would be hidden under the line.

- **AT is the variable with the strongest linear relation** with the energy output: when temperature rises, PE tends to fall. Alone, it explains about 90% of the variation of PE. The boxplots show the same: the main peaks of AT and PE are on opposite sides of the scale.
- **V has a relation in the same direction, a little weaker**, and explains about 76% of the variation of PE.
- **AP and RH have positive, moderate relations**: when they rise, PE tends to rise, but they explain only about 27% and 15% of the variation.
- **These values do not add up.** AT and V are strongly correlated with each other (0.8441), so much of what V explains is already in AT.

The classification uses the limits |r| ≥ 0.7 (strong) and 0.3 ≤ |r| < 0.7 (moderate), a convention chosen by us.

Sources: [assignment](docs/assignment/assignment.md), section 5.1; Aggarwal [[1]](#references), section 4.5.5.

### Dataset split

The 9568 observations were shuffled with `np.random.default_rng(42).permutation` and split into three sets, as the assignment requires:

```math
n_{\text{train}} = \mathrm{round}(0.70\, n) = 6698, \qquad n_{\text{val}} = \mathrm{round}(0.15\, n) = 1435, \qquad n_{\text{test}} = n - n_{\text{train}} - n_{\text{val}} = 1435.
```

> Formula **[F03](docs/formulas/formulas.md#F03)**: Sizes of the training, validation and test sets.

<table>
  <tr>
    <td colspan="2" align="center" valign="top">
      <img src="docs/figures/en/boxplots/04_combined_boxplot_1_train.png" alt="Boxplots and violins of the five standardised variables in the training set" width="80%">
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/figures/en/boxplots/04_combined_boxplot_2_validation.png" alt="Boxplots and violins of the five standardised variables in the validation set" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="docs/figures/en/boxplots/04_combined_boxplot_3_test.png" alt="Boxplots and violins of the five standardised variables in the test set" width="100%">
    </td>
  </tr>
</table>

Each plot shows the five variables of one set, standardised with the **training** μ and σ so that they fit on the same axis; the line $z = 0$ is the training mean. The three sets have almost equal boxes and violins, that is, the random split kept the same distribution in all of them.

| Set | n | % | Mean PE (MW) | Use |
| --- | :---: | :---: | :---: | --- |
| Training | 6698 | 70% | 454.41 | fit θ and compute μ and σ |
| Validation | 1435 | 15% | 454.77 | choose η, B and decay |
| Test | 1435 | 15% | 453.76 | final evaluation |

- **Reproducible.** Seed 42 fixes the permutation: running the script again gives exactly the same three sets.
- **No losses or overlaps.** The test size is computed by subtraction, so the three sizes always add up to 9568. The intersections training ∩ validation, training ∩ test and validation ∩ test have 0 rows, and the union has 9568 distinct rows.
- **X and y aligned.** In each set, X and y come from the same indices, so each row of X matches its value of PE.
- **Representative sets.** The mean and standard deviation of PE are almost equal in the three sets (maximum difference of 1.0 MW in the mean), so none gets an "easier" or "harder" part of the data.
- **The test set is kept aside until the end.** No decision (standardisation, η, B, decay) uses it; only then does the test error estimate the performance on new data.

Sources: [assignment](docs/assignment/assignment.md), section 5.2.

## Standardisation and matrix X̃

We standardised the explanatory variables because of the differences of scale found in the exploratory analysis. The mean of AP is 51.56 times that of AT. The standard deviation of AP is small compared with its mean, so the AP column is almost proportional to the column of 1s of X̃. With variables on such different scales, a step size that suits one weight may be too large for another, and gradient descent may oscillate and converge slowly. The effect on the conditioning of X̃ᵀX̃ is quantified in the reference solution θ\*.

Each value was transformed with (x − μ) / σ, which subtracts the mean of the variable and divides by its standard deviation. A standardised value says how many standard deviations the observation is from the mean: positive above it and negative below it. For example, the first training observation has AT = 13.70 °C, which becomes −0.7966 after standardisation.

The mean and standard deviation of AT, V, AP and RH were computed on the training set only, with the standard deviation dividing by n (`ddof=0`). After standardisation, the training set has mean 0 and standard deviation 1 in every variable. Validation and test were standardised with the same training values, and their means fell between −0.0412 and 0.0536.

The column of 1s of the intercept was added after standardisation, so it was not standardised. We obtained six matrices X̃ with 5 columns (1, AT, V, AP, RH): training, validation and test, each raw and standardised. The response PE was not standardised and stays in MW.

### Development

### Theoretical background

Before running any algorithm, it helps to know the "terrain" it will cross. This section shows that the cost function of linear regression has the shape of a bowl: it has a single lowest point and no secondary holes where gradient descent could get stuck. The full proofs, step by step and tested on a small example, are in [`docs/derivations/theory_derivation.md`](docs/derivations/theory_derivation.md).

**The cost function.** For each observation, the residual $r_i$ is the difference between the PE predicted by the model and the actual PE. The cost function J is the mean of the squared residuals divided by 2. The ½ only simplifies the derivative.

```math
J(w, b) = \frac{1}{2N}\sum_{i=1}^{N}\left(w^\top x_i + b - y_i\right)^2 = \frac{1}{2N}\sum_{i=1}^{N} r_i^2, \qquad r_i = w^\top x_i + b - y_i
```

> Formula **[F06](docs/formulas/formulas.md#F06)**: Cost function J(w, b).

Gathering the intercept b and the weights w in a single vector θ, the same function can be written compactly with the matrix X̃:

```math
J(\theta) = \frac{1}{2N}\left\lVert \tilde X\theta - y \right\rVert_2^2
```

> Formula **[F07](docs/formulas/formulas.md#F07)**: Cost function in matrix form.

**The gradient.** The gradient says, for each parameter, in which direction J increases and how fast. Gradient descent takes a step in the opposite direction. Differentiating the sum term by term:

```math
\frac{\partial J}{\partial w_j} = \frac{1}{2N}\sum_{i=1}^{N} 2\, r_i\, x_{ij} = \frac{1}{N}\sum_{i=1}^{N} r_i\, x_{ij}, \qquad \frac{\partial J}{\partial b} = \frac{1}{2N}\sum_{i=1}^{N} 2\, r_i = \frac{1}{N}\sum_{i=1}^{N} r_i
```

> Formula **[F08](docs/formulas/formulas.md#F08)**: Partial derivatives of J.

```math
\boxed{\nabla_w J(w, b) = \frac{1}{N}\sum_{i=1}^{N} r_i\, x_i, \qquad \frac{\partial J}{\partial b} = \frac{1}{N}\sum_{i=1}^{N} r_i}
```

> Formula **[F09](docs/formulas/formulas.md#F09)**: Gradient of J with respect to w and b.

The formulas read directly. The derivative with respect to b is the mean of the residuals: if the model predicts above the actual value on average, b must go down. The derivative with respect to each weight $w_j$ is the mean of the residuals multiplied by the variable $x_j$, so observations with a larger error and a larger $x_j$ weigh more in the correction.

In matrix form, expanding the square and differentiating gives the same result. This is the formula the code computes at each iteration:

```math
\left\lVert \tilde X\theta - y \right\rVert^2 = \theta^\top \tilde X^\top \tilde X\, \theta - 2\, y^\top \tilde X\, \theta + y^\top y
```

> Formula **[F10](docs/formulas/formulas.md#F10)**: Expansion of the squared residual.

```math
\nabla \left\lVert \tilde X\theta - y \right\rVert^2 = 2\tilde X^\top \tilde X\,\theta - 2\tilde X^\top y \qquad\Longrightarrow\qquad \boxed{\nabla J(\theta) = \frac{1}{N}\tilde X^\top\left(\tilde X\theta - y\right)}
```

> Formula **[F11](docs/formulas/formulas.md#F11)**: Gradient in matrix form.

**The Hessian.** The Hessian H gathers the second derivatives of J. It measures the curvature of the bowl, that is, how fast the gradient changes when the parameters change:

```math
\boxed{H = \nabla^2 J(\theta) = \frac{1}{N}\tilde X^\top \tilde X}, \qquad H_{jk} = \frac{\partial^2 J}{\partial\theta_j\,\partial\theta_k} = \frac{1}{N}\sum_{i=1}^{N}\tilde x_{ij}\,\tilde x_{ik}
```

> Formula **[F12](docs/formulas/formulas.md#F12)**: Hessian of J.

H does not depend on θ, only on the data: the curvature is the same at every point, as in a parabola. With standardised data, the diagonal of H holds only 1s and, off the diagonal, the correlations between the explanatory variables appear ([proof](docs/derivations/standardisation_derivation.md)).

**Convexity.** The curvature in any direction $v$ is a sum of squares, so it is never negative:

```math
v^\top H\, v = \frac{1}{N}\, v^\top\tilde X^\top\tilde X\, v = \frac{1}{N}\,(\tilde X v)^\top(\tilde X v) = \frac{1}{N}\left\lVert \tilde X v \right\rVert_2^2 \;\ge\; 0
```

> Formula **[F13](docs/formulas/formulas.md#F13)**: Positive semidefinite Hessian.

This means J is convex: the surface does not curve downwards in any direction. It holds for any data.

The curvature can only be zero in a direction if one column of X̃ can be written in terms of the others. For example, if AP were always 1013, its column would be 1013 times the column of 1s. Then b and $w_{AP}$ could compensate each other without changing J, and there would be infinitely many minima. This does not happen in CCPP: the 5 columns are independent and all eigenvalues of H are positive (the smallest is 0.1021 on standardised data and 2.35 × 10⁻⁵ on raw data). Hence:

```math
\mathrm{rank}(\tilde X) = 5 \;\Longrightarrow\; v^\top H v > 0 \ \ \forall\, v \ne 0 \;\Longrightarrow\; H \text{ positive definite} \;\Longrightarrow\; J \text{ strictly convex} \;\Longrightarrow\; \theta^* \text{ unique}
```

> Formula **[F14](docs/formulas/formulas.md#F14)**: Strict convexity and uniqueness of the minimum.

On raw data, the smallest eigenvalue is very close to zero. AP varies little compared with its mean, so its column is almost a multiple of the column of 1s. The bowl is almost flat in that direction and looks more like a long ravine than a round bowl. This is the origin of the bad conditioning studied in the next section.

**What this means for gradient descent.** A convex function always lies above its tangent planes:

```math
J(\theta) \ge J(\theta_0) + \nabla J(\theta_0)^\top (\theta - \theta_0) \quad \text{for any } \theta, \theta_0.
```

> Formula **[F15](docs/formulas/formulas.md#F15)**: Convexity inequality.

At a point where the gradient is zero, the tangent plane is horizontal, and J cannot go below it anywhere. Three practical consequences follow:

1. **There are no false minima.** Any point where the gradient vanishes is the global minimum, so the algorithm does not get stuck halfway.
2. **The initialisation does not change the destination.** Since the minimum is unique, every initialisation leads to the same θ\*, if the algorithm converges. Only the number of iterations changes.
3. **Stopping when the gradient is small makes sense, but with care.** The gradient is zero only at θ\*, so the criterion $\lVert\nabla J(\theta)\rVert < \varepsilon$ is reasonable. But in an almost flat region the gradient is small even far from the bottom. The distance to the minimum is bounded by $`\lVert\theta - \theta^*\rVert \le \lVert\nabla J(\theta)\rVert / \lambda_{\min}`$: about 9.8·ε on standardised data, but about 4.3 × 10⁴·ε on raw data.

Sources: [assignment](docs/assignment/assignment.md), section 3.1; Aggarwal [[1]](#references), sections 3.3.7 (symmetric matrices), 4.3 (convexity) and 4.7 (linear regression).

## Reference solution θ\*

The reference solution θ\* is the exact minimum of J on the training set. It is used to measure how far GD, SGD and mini-batch get, through the distance ‖θ − θ\*‖. We computed it by QR decomposition, without forming or inverting X̃ᵀX̃, and confirmed it with the pseudoinverse. The numerical calculations of this section are in [`docs/formulas/calculations.md`](docs/formulas/calculations.md).

**Normal equations.** At the minimum, the gradient vanishes. Multiplying by $N > 0$ and distributing:

```math
\nabla J(\theta^*) = \frac{1}{N}\tilde X^\top\left(\tilde X\theta^* - y\right) = 0 \;\Longrightarrow\; \tilde X^\top\tilde X\theta^* - \tilde X^\top y = 0 \;\Longrightarrow\; \boxed{\tilde X^\top\tilde X\,\theta^* = \tilde X^\top y}
```

> Formula **[F16](docs/formulas/formulas.md#F16)**: Normal equations.

These are 5 linear equations in 5 unknowns. Geometrically, $`\tilde X^\top r^* = 0`$: at the optimum, the residual vector is perpendicular to every column of $\tilde X$.

**Why QR and not the inverse.** The condition number κ measures how much a matrix amplifies rounding errors: with about 16 significant digits in floating point, κ ≈ 10ᵏ may cost up to k digits. Forming X̃ᵀX̃ squares the conditioning, κ(X̃ᵀX̃) = κ(X̃)². On raw data, κ(X̃ᵀX̃) ≈ 4.4 × 10¹⁰, which may cost 10 digits; QR works with κ(X̃) ≈ 2.1 × 10⁵, which costs at most 5.

### Solving by QR

With X̃ = QR, where Q (6698 × 5) has orthonormal columns, QᵀQ = I, and R (5 × 5) is upper triangular with a nonzero diagonal, the normal equations simplify:

```math
(QR)^\top(QR)\,\theta^* = (QR)^\top y \;\Longrightarrow\; R^\top \underbrace{Q^\top Q}_{=\,I} R\,\theta^* = R^\top Q^\top y \;\Longrightarrow\; R^\top\left(R\theta^* - Q^\top y\right) = 0 \;\Longrightarrow\; \boxed{R\,\theta^* = Q^\top y}
```

> Formula **[F17](docs/formulas/formulas.md#F17)**: Solution by QR decomposition.

Since Rᵀ is invertible, Rᵀv = 0 implies v = 0, leaving only the triangular system Rθ\* = Qᵀy. It is solved by back substitution, from the last equation to the first, without computing any inverse:

```math
\theta_k = \frac{\left(Q^\top y\right)_k - \sum_{l > k} R_{kl}\,\theta_l}{R_{kk}}, \qquad k = 5, 4, \dots, 1
```

> Formula **[F18](docs/formulas/formulas.md#F18)**: Back substitution.

In the code, `np.linalg.qr` computes Q and R, and `np.linalg.solve(R, Qt_y)` solves the triangular system.

### Checking the QR decomposition

Before using Q and R, we confirmed that the product Q·R rebuilds the standardised training matrix X̃ (6698 × 5). The exact comparison (`np.array_equal`) fails, as usual in floating point, and the comparison with tolerance (`np.allclose`) passes. The largest difference between Q·R and X̃ is 5.7 × 10⁻¹⁴, for entries generally between −4 and 4: the reconstruction is exact up to machine rounding. The value of this difference may change from machine to machine.

### Right-hand side of the system

The vector Qᵀy has 5 values, one per column of Q, each the projection of y on that column:

Qᵀy = (−37,189.35; −1328.96; −180.11; 58.93; −145.14).

These values are not yet the parameters of the model. The matrix R links the columns of Q to the columns of X̃, and the parameters come from solving Rθ = Qᵀy. The first value already shows what the intercept will be. The first column of Q is the normalised column of 1s, so this value is √N times the mean of PE, with the sign flipped by NumPy's convention. Since the standardised columns are perpendicular to the column of 1s, the first equation involves only b, and b\* equals the mean of PE in the training set ([calculation](docs/formulas/calculations.md)).

### Computing and checking θ\*

Since R is upper triangular, `np.linalg.solve` solves Rθ = Qᵀy by substitution. In the order b, AT, V, AP and RH:

| | b | w_AT | w_V | w_AP | w_RH |
| --- | ---: | ---: | ---: | ---: | ---: |
| θ\* (standardised data) | 454.408 | −14.8587 | −2.9385 | 0.2864 | −2.3104 |
| θ\* (raw data) | 469.1679 | −1.9910 | −0.2303 | 0.0479 | −0.1592 |

To confirm, we computed θ\* again with `np.linalg.lstsq`, which solves least squares by another method, the singular value decomposition (the pseudoinverse route). The two vectors coincide (`np.allclose` returns `True`), and X̃ has rank 5: the five columns are linearly independent, the uniqueness condition of the [Theoretical background](#theoretical-background).

The two rows of the table describe the same model. The raw weights are the standardised ones divided by the standard deviation of each variable, for example −14.8587/7.4629 = −1.991 MW per °C, and the predictions are equal ([calculation](docs/formulas/calculations.md)). As a final test, the prediction for the first training row, computed by hand with θ\*, is 469.01 MW, for an actual PE of 463.99 MW ([calculation](docs/formulas/calculations.md)).

### Checking QR and θ\*

Besides the reconstruction Q·R = X̃, we confirmed the other two properties of the decomposition, QᵀQ = I and R upper triangular: the three tests with `np.allclose` return `True`. We then checked that θ\* really is the minimum. With the residuals r = X̃θ\* − y, the five components of the gradient ∇J(θ\*) = (1/N)·X̃ᵀr are below 10⁻¹² in absolute value (the largest is 4.1 × 10⁻¹³), which is zero to machine precision. On raw data, the maximum reconstruction error is 4.6 × 10⁻¹¹ and the gradient stays below 10⁻⁹ (3.9 × 10⁻¹⁰): the errors are larger because of the scale of AP, but still negligible.

A zero gradient guarantees a stationary point. That this point is the only global minimum follows from the exact expansion of J around θ\*, which uses $`\tilde X^\top r^* = 0`$:

```math
J(\theta^* + d) = \frac{1}{2N}\left\lVert r^* + \tilde X d \right\rVert^2 = \underbrace{\frac{1}{2N}\lVert r^*\rVert^2}_{J(\theta^*)} + \underbrace{d^\top\left(\tfrac{1}{N}\tilde X^\top r^*\right)}_{=\,0} + \frac{1}{2N}\lVert\tilde X d\rVert^2 \;\Longrightarrow\; \boxed{J(\theta^* + d) = J(\theta^*) + \tfrac{1}{2}\, d^\top H\, d}
```

> Formula **[F19](docs/formulas/formulas.md#F19)**: Expansion of J around θ*.

Since all eigenvalues of H are positive (the smallest is 0.1021), $d^\top H d > 0$ for any $d \ne 0$: any move away from θ\* increases J. The equality is exact, not an approximation, because J is quadratic. Substituting X̃ᵀy = X̃ᵀX̃θ\* in the gradient also gives a form used in the implementation:

```math
\boxed{\nabla J(\theta) = H\,(\theta - \theta^*)}
```

> Formula **[F20](docs/formulas/formulas.md#F20)**: Gradient in terms of θ − θ*.

### Formulas for the Hessian and the conditioning

The eigenvalues λ of H solve Hv = λv and are the curvatures of J along the principal directions, the eigenvectors v. Three numbers come from them: the condition number κ, the largest step GD accepts and the shape of the level curves.

```math
\kappa = \frac{\lambda_{\max}}{\lambda_{\min}}, \qquad 0 < \eta < \frac{2}{\lambda_{\max}}, \qquad \frac{\text{major axis}}{\text{minor axis}} = \sqrt{\kappa}
```

> Formula **[F21](docs/formulas/formulas.md#F21)**: Condition number and limit of the learning rate.

The limit on η comes from the one-dimensional case. In $J(\theta) = \frac{\lambda}{2}\theta^2$, a GD step gives $`\theta_{\text{new}} = (1 - \eta\lambda)\,\theta`$, which only converges if $\lvert 1 - \eta\lambda\rvert < 1$, that is, $0 < \eta < 2/\lambda$. With several directions, the one with the largest curvature rules. The level curves J = c are ellipses with semi-axes proportional to $1/\sqrt{\lambda}$, hence the ratio √κ between the major and minor axes.

On standardised data, H is the correlation matrix of the explanatory variables in the training set, with the row and column of b apart ([proof](docs/derivations/standardisation_derivation.md)):

```math
H_{\text{std}} \approx \begin{bmatrix} 1 & 0 & 0 & 0 & 0 \\ 0 & 1 & 0.8456 & -0.5029 & -0.5407 \\ 0 & 0.8456 & 1 & -0.4121 & -0.3096 \\ 0 & -0.5029 & -0.4121 & 1 & 0.1020 \\ 0 & -0.5407 & -0.3096 & 0.1020 & 1 \end{bmatrix}
```

> Formula **[F22](docs/formulas/formulas.md#F22)**: Hessian with standardised data.

The first row and column only hold the 1 of the diagonal: the column of 1s is perpendicular to the centred variables, so b does not interact with the weights. The largest off-diagonal value, 0.8456, is the correlation between AT and V in the training set.

### Eigenvalues of the Hessian and condition number

| | $\lambda_1$ | $\lambda_2$ | $\lambda_3$ | $\lambda_4$ | $\lambda_5$ |
| --- | --- | --- | --- | --- | --- |
| Standardised | 0.1021 | 0.5555 | 0.9069 | 1.0000 | 2.4354 |
| Raw | $2.35 \times 10^{-5}$ | 9.07 | 135.4 | 286.7 | $1.035 \times 10^{6}$ |

| | Standardised | Raw |
| --- | --- | --- |
| $\kappa = \lambda_{\max}/\lambda_{\min}$ | $2.4354 / 0.1021 = 23.84$ | $1.0354 \times 10^{6} / 2.3466 \times 10^{-5} = 4.41 \times 10^{10}$ |
| $\eta_{\max} = 2/\lambda_{\max}$ | $2 / 2.4354 = 0.821$ | $2 / 1.0354 \times 10^{6} = 1.93 \times 10^{-6}$ |
| $\sqrt{\kappa}$ (shape of the level curves) | $4.88$ (slightly oval bowl) | $2.10 \times 10^{5}$ (ravine) |

On standardised data, the eigenvalues go from 0.1021 to 2.4354 and κ = 23.84: the bowl is slightly oval, with axes in the ratio 4.9 : 1, and GD converges with any η < 0.821. The eigenvalue 1 corresponds to the direction of b. The smallest is in the direction where AT and V move in opposite ways (eigenvector with −0.77 in AT and +0.57 in V). Since the two variables have correlation 0.85, moving one against the other barely changes the predictions, and J is almost flat there.

On raw data, the eigenvalues go from 2.35 × 10⁻⁵ to 1.04 × 10⁶ and κ = 4.41 × 10¹⁰. The largest comes from AP: $H_{44} = \frac{1}{N}\sum_i AP_i^2 \approx 1013^2 \approx 1.03 \times 10^{6}$. The smallest comes from the direction where b and w_AP compensate each other, because the AP column is almost 1013 times the column of 1s. GD only converges with η < 1.93 × 10⁻⁶ and, with that step, the flattest direction shrinks per iteration by a factor 1 − 4.5 × 10⁻¹¹: in practice, it does not move ([calculations](docs/formulas/calculations.md)).

### Visualising J in ℝ³

Since J depends on 5 parameters, the plots show a cut: only b and w_AP vary, and the other three are fixed at θ\*.

Without standardisation, the surface is a ravine. The level curves are almost parallel lines: ellipses so elongated that they do not close inside the window. The bottom of the ravine follows the direction in which raising b by about 1013 and lowering w_AP by 1 leaves the predictions almost equal, because AP varies little around 1013 mbar. With ±300 in b and only ±0.3 in w_AP, J reaches 182,401 at one corner of the window and stays close to the minimum at the opposite corner ([calculation](docs/formulas/calculations.md)).

With standardisation, the surface is a bowl and the level curves are circles centred at θ\*. In this cut, both curvatures are 1, because the column of 1s and that of standardised AP are perpendicular and have the same scale. With a window of ±20 in both parameters, J only reaches 410. The κ = 23.84 of the full model comes from other directions, mostly the pair AT and V, which this cut does not show.

In the bowl, the gradient points to θ\*. In the ravine, it points almost perpendicularly to the bottom: the method oscillates between the walls and advances slowly along the valley.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/figures/en/surfaces/05_surface_unstandardised.png" alt="Surface of J without standardisation" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="docs/figures/en/surfaces/05_level_curves_unstandardised.png" alt="Level curves of J without standardisation" width="100%">
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/figures/en/surfaces/05_surface_standardised.png" alt="Surface of J with standardisation" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="docs/figures/en/surfaces/05_level_curves_standardised.png" alt="Level curves of J with standardisation" width="100%">
    </td>
  </tr>
</table>

### Conclusions on the reference solution and the conditioning

**The minimum cost.** On the training set, J(θ\*) = 10.2788, which corresponds to an MSE of 20.56 and an RMSE of 4.53 MW. No algorithm can go below this cost on training, and ‖θ − θ\*‖ measures how much each one is missing.

**Reading the weights.** The standardised weights give the change in PE per standard deviation of each variable. AT dominates, with −14.86 MW per standard deviation (−1.991 MW per °C), against less than 3 MW in absolute value for the other three. The intercept is the mean of PE in the training set. The weight of RH is negative despite its positive correlation with PE (0.3898), because it measures the effect of RH with AT, V and AP fixed.

**The gradient stopping criterion.** Since ∇J(θ) = H(θ − θ\*), any θ satisfies ‖θ − θ\*‖ ≤ ‖∇J(θ)‖/λmin ≈ 9.8·‖∇J(θ)‖ on standardised data: stopping with ‖∇J‖ < ε leaves θ within about 10ε of θ\*. θ\* itself has a gradient of order 10⁻¹³ (10⁻¹⁰ on raw data), so tolerances below 10⁻¹² are not attainable.

**The number of iterations.** With η = 1/λmax, the error in the flattest direction shrinks by a factor 1 − 1/κ at each iteration. Reducing it a million times takes about 320 iterations on standardised data and about 6 × 10¹¹ on raw data ([calculation](docs/formulas/calculations.md)):

```math
k = \frac{\ln\left(10^{-6}\right)}{\ln\left(1 - 1/\kappa\right)}: \qquad k_{\text{std}} = \frac{-13.82}{\ln(1 - 1/23.84)} = \frac{-13.82}{-0.0429} \approx 322, \qquad k_{\text{raw}} \approx 4.41 \times 10^{10} \times 13.82 \approx 6 \times 10^{11}
```

> Formula **[F23](docs/formulas/formulas.md#F23)**: Iterations needed as a function of κ.

**The setup of the experiments.** The experiments use standardised data, where every step of the grid suggested in the assignment, from 10⁻⁵ to 10⁻¹, is below the limit 0.82. On raw data, all those steps are above 1.93 × 10⁻⁶ and GD diverges. The comparison requested in the assignment requires smaller steps there, and even with them convergence is not expected in a reasonable number of epochs.

Sources: [assignment](docs/assignment/assignment.md), section 3.2; Aggarwal [[1]](#references), sections 2.7.2 (QR decomposition), 2.8.1 (pseudoinverse), 2.9 (ill-conditioned matrices), 3.3.7 (symmetric matrices) and 4.7 (linear regression).

## Implementation of GD, SGD and mini-batch

We implemented the three algorithms from scratch in NumPy, without ready-made optimisers. A single function, `train_mixed_gd_with_criteria`, covers the three variants, and the batch size B decides which one runs. It takes the parameters requested in the assignment (learning rate, maximum number of epochs, initialisation, mini-batch size, shuffling and seed) plus stopping criteria, a validation set and a learning rate decay.

**Update rule.** The three variants use the same step, $`\theta \leftarrow \theta - \eta\, g`$, and differ only in the batch $\mathcal{B}$ of $B$ rows used to estimate the gradient:

```math
g_{\mathcal{B}}(\theta) = \frac{1}{B}\sum_{i \in \mathcal{B}} \tilde x_i\left(\tilde x_i^\top\theta - y_i\right) = \frac{1}{B}\,\tilde X_{\mathcal{B}}^\top\left(\tilde X_{\mathcal{B}}\theta - y_{\mathcal{B}}\right)
```

> Formula **[F24](docs/formulas/formulas.md#F24)**: Gradient of a mini-batch.

| Variant | Batch | Updates per epoch |
| --- | --- | --- |
| GD | $B = N$ (whole training set, exact $g = \nabla J$) | $1$ |
| Mini-batch | $1 < B < N$ | $\lceil N/B \rceil$ |
| SGD | $B = 1$ | $N$ |

In each epoch, the training rows are shuffled with the given seed and split into consecutive batches of B rows; the last batch may be smaller. The starting point comes from the function `init_theta`: θ₀ = 0, or random normal values with mean 0 and standard deviation 0.01 or 100.

**Error equation of GD.** With $`e_k = \theta_k - \theta^*`$ and $\nabla J(\theta_k) = H e_k$ (F20), each GD step gives:

```math
e_{k+1} = \theta_k - \eta\, H e_k - \theta^* = (I - \eta H)\, e_k
```

> Formula **[F25](docs/formulas/formulas.md#F25)**: Error of GD at each iteration.

Writing $H = V\Lambda V^\top$ (spectral theorem, $V$ orthogonal) and $c_k = V^\top e_k$, each component evolves independently:

```math
\boxed{c_{k+1,\,j} = (1 - \eta\lambda_j)\, c_{k,\,j}} \qquad\Longrightarrow\qquad c_{k,\,j} = (1 - \eta\lambda_j)^k\, c_{0,\,j}
```

> Formula **[F26](docs/formulas/formulas.md#F26)**: Error along the eigendirections of the Hessian.

The error shrinks in every direction if $\lvert 1 - \eta\lambda_j\rvert < 1$ for all $j$, that is, $0 < \eta\lambda_j < 2$. The most demanding condition is that of the largest eigenvalue:

```math
\boxed{0 < \eta < \frac{2}{\lambda_{\max}}}
```

> Formula **[F27](docs/formulas/formulas.md#F27)**: Convergence condition of GD.

With $\eta = 1/\lambda_{\max}$, the slowest direction shrinks by $1 - \lambda_{\min}/\lambda_{\max} = 1 - 1/\kappa$ at each step: this is why the condition number controls the speed. This recursion explains the first test below, the limit on η in [Learning rate](#learning-rate) and the effect of the [Initialisation](#initialisation).

### Cuts of J at the starting point θ = 0

Each plot shows how J varies when a single parameter changes and the other four stay at 0. On standardised data, each cut is a parabola of curvature 1, and the slope of the tangent at 0 is the corresponding component of `gradient_J`: −454.41 in b, 16.24 in w_AT, 14.91 in w_V, −8.73 in w_AP and −6.66 in w_RH. Gradient descent goes the opposite way: it raises b, w_AP and w_RH and lowers w_AT and w_V.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/figures/en/line_charts/06_b.png" alt="b: gradient = -454.41" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="docs/figures/en/line_charts/06_w_at.png" alt="w_AT: gradient = 16.24" width="100%">
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/figures/en/line_charts/06_w_v.png" alt="w_V: gradient = 14.91" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="docs/figures/en/line_charts/06_w_ap.png" alt="w_AP: gradient = -8.73" width="100%">
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center" valign="top">
      <img src="docs/figures/en/line_charts/06_w_rh.png" alt="w_RH: gradient = -6.66" width="50%">
    </td>
  </tr>
</table>

The b component is about 28 times the largest of the others, and the cut of b is more than 700 times deeper (about −103,000, against at most −132). The first step therefore changes mostly the intercept.

The minimum of the b cut, 454.41, coincides with the b of θ\*, because the column of 1s is perpendicular to the standardised columns. This does not happen with the weights: the minima of the cuts are −16.24, −14.91, 8.73 and 6.66, while in θ\* the same weights are −14.86, −2.94, 0.29 and −2.31; for RH even the sign changes. Each cut is a regression with a single variable, and the difference comes from the correlations between variables, mostly between AT and V. So adjusting each parameter once from θ = 0 does not reach θ\*: gradient descent updates all five together and repeats the step until convergence ([calculations](docs/formulas/calculations.md)).

### First test of gradient descent (full batch)

With θ₀ = 0, η = 0.5 and 200 epochs on standardised data, GD reaches ‖θ − θ\*‖ = 2.9 × 10⁻⁴. J goes down from 103,389.71 to 10.278832, about 4 × 10⁻⁹ from the minimum computed in the [Reference solution θ\*](#reference-solution-θ). The remaining differences are in the fourth decimal place of w_AT, w_V and w_RH.

The error recursion explains these numbers. In each epoch, the component of the error in each eigendirection is multiplied by 1 − ηλ. In the direction of b, with λ = 1, the factor is 0.5, and the initial error of 454 falls below 10⁻⁹ after about 40 epochs. In the direction of λmax = 2.4354, the factor is −0.22: this component changes sign at every epoch but shrinks, because η = 0.5 is below the limit 0.82. The slowest direction is that of λmin = 0.1021, linked mostly to the pair AT and V, with factor 0.949. After 200 epochs about 3 × 10⁻⁵ of the initial error remains in that direction, which is where the differences in the fourth decimal place come from.

Applied to the initial error, the recursion predicts ‖θ₂₀₀ − θ\*‖ = 2.8698 × 10⁻⁴, equal to the measured value to ten significant digits ([calculations](docs/formulas/calculations.md)). The implementation therefore does exactly the GD step of the theory.

### Test of the training function with mini-batches

This test validates the implementation. The comparison between algorithms, with η tuned for each B and five seeds, is made in the [Experimental comparison](#experimental-comparison). With θ₀ = 0, η = 0.01, 20 epochs and seed 0, the same function ran with three values of B:

| Variant | B | Updates | Final J | ‖θ − θ\*‖ |
| --- | ---: | ---: | ---: | ---: |
| GD | 6698 | 20 | 69,134.60 | 371.88 |
| Mini-batch | 32 | 4200 | 10.2845 | 0.137 |
| SGD | 1 | 133,960 | 11.0970 | 1.167 |

GD stays far from θ\*. Almost all the initial error is in the intercept, and each step reduces that part by 1%: 20 steps still leave 454.4 × 0.99²⁰ ≈ 372. Mini-batch reaches J = 10.2845, 0.006 from the minimum of 10.2788.

SGD makes 32 times more updates than mini-batch and ends further away. After the first epoch it was already 0.82 from θ\*, but in the following 19 the distance stayed between 0.26 and 1.28, with no downward trend ([calculations](docs/formulas/calculations.md)). With a fixed η, the gradient of each single row pushes θ in a different direction, and the method oscillates around the minimum. SGD was also the slowest, about 20 times the time of mini-batch, because the Python loop runs once per row.

### Stopping criteria and metrics

The function ends the training at the end of the epoch in which the first of three criteria is met:

```math
\left\lvert J(\theta_k) - J(\theta_{k-1}) \right\rvert < \varepsilon_J, \qquad \left\lVert \nabla J(\theta_k) \right\rVert_2 < \varepsilon_g, \qquad k = k_{\max}
```

> Formula **[F28](docs/formulas/formulas.md#F28)**: Stopping criteria.

In the experiments, ε_J = 10⁻⁶ and ε_g = 10⁻³. The gradient of the second criterion is always computed on the full training set, because the gradient of a small batch is noisy and does not vanish at θ\*. Each criterion can be turned off by passing `None`, and the function returns the reason for stopping.

The criteria were tested with the same training repeated three times: GD (B = 6698), θ₀ = 0, η = 0.5 and a maximum of 1000 epochs.

| Criterion on | Stopping reason | Epochs | ‖θ − θ\*‖ |
| --- | --- | ---: | ---: |
| change in J only (ε_J = 10⁻⁶) | change in J | 127 | 0.0132 |
| gradient norm only (ε_g = 10⁻³) | gradient norm | 133 | 0.00962 |
| none | maximum epochs | 1000 | below 10⁻⁶ |

Both criteria are turned on. In a GD step, J(θₖ) − J(θₖ₊₁) ≈ η‖∇J(θₖ)‖², so requiring ΔJ < 10⁻⁶ with η = 0.5 amounts to requiring ‖∇J‖ ≲ 1.4 × 10⁻³, slightly less than the gradient criterion asks. Only the latter gives a direct guarantee on the distance to the minimum:

```math
\lVert\nabla J(\theta)\rVert^2 = \lVert H d\rVert^2 = d^\top H^2 d = d^\top V\Lambda^2 V^\top d = \sum_k \lambda_k^2\, c_k^2 \;\ge\; \lambda_{\min}^2\,\lVert d\rVert^2 \qquad\Longrightarrow\qquad \boxed{\lVert\theta - \theta^*\rVert \le \frac{\lVert\nabla J(\theta)\rVert}{\lambda_{\min}}}
```

> Formula **[F29](docs/formulas/formulas.md#F29)**: Distance to θ* from the gradient norm.

With ε_g = 10⁻³, the distance is below 10⁻³/0.1021 ≈ 0.0098. The measured distance, 0.00962, was almost on the limit, because the remaining error is almost all in the direction of λmin.

The J criterion has a risk: with small steps, J changes little from one epoch to the next, even far from the minimum. With η = 10⁻⁴ and ε_J = 10⁻⁶, training would stop with ‖∇J‖ ≈ 0.1, up to about 1 away from θ\* ([calculations](docs/formulas/calculations.md)). That is why we use both criteria together. We chose ε_g = 10⁻³ because it guarantees a distance to θ\* of the order of a hundredth, and ε_J = 10⁻⁶ because, on a cost near 10, it is a change of about one part in ten million.

### Logs and learning rate decay

At the end of each epoch, the function records J on the training set, the time spent on updates and, if it receives the validation set, J on that set. The timer counts only the updates of θ: the computation of J is left out, so as not to penalise the variants that run more epochs. On request, the function also records J every 100 updates (every 1 for GD), for the plots of J per update.

The learning rate may decay over the epochs, where k is the epoch number and γ is the parameter `decay`:

```math
\eta_k = \frac{\eta_0}{1 + \gamma k}
```

> Formula **[F30](docs/formulas/formulas.md#F30)**: Learning rate decay.

With γ = 0, the default, the step is constant. The logs do not touch θ and, with γ = 0, the calculations are the same, so these additions do not change the algorithm when unused. They serve the experiments: the time allows comparing the algorithms by running time, the validation cost allows choosing the hyperparameters without using the test set, and the decay reduces the oscillation of SGD around the minimum.

### Evaluation metrics

The function `metrics` takes a vector θ and a dataset and returns the four quantities requested in the assignment. For n observations, with predictions ŷ = X̃θ and ȳ the mean of y:

```math
\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}\left(y_i - \hat y_i\right)^2, \qquad \text{RMSE} = \sqrt{\text{MSE}}, \qquad R^2 = 1 - \frac{\sum_i\left(y_i - \hat y_i\right)^2}{\sum_i\left(y_i - \bar y\right)^2}, \qquad \left\lVert\theta - \theta^*\right\rVert_2
```

> Formula **[F31](docs/formulas/formulas.md#F31)**: MSE, RMSE and R² metrics.

The function is separate from the training function so that it can be applied to any set: training and validation while choosing hyperparameters, and test only in the final evaluation. Applied to θ\* itself:

| Set | MSE | RMSE (MW) | R² |
| --- | ---: | ---: | ---: |
| Training | 20.558 | 4.534 | 0.9298 |
| Validation | 22.456 | 4.739 | 0.9222 |

The training MSE is twice J(θ\*) = 10.279, because J has the factor ½. On validation, which did not enter the computation of θ\*, the RMSE rises by 0.2 MW and R² falls by 0.008. With 5 parameters and 6698 training observations, a difference of this size does not indicate overfitting. The validation RMSE, 4.74 MW, is about 1% of the mean PE in training, 454 MW. The training values are the smallest MSE and the largest R² that a linear model with these four variables achieves on that set, and serve as the reference for GD, SGD and mini-batch.

### Implementation summary

The three algorithms are in a single function, `train_mixed_gd_with_criteria`: B = 1 gives SGD, B = N_train = 6698 gives GD and intermediate values give mini-batch. In the final test, with θ₀ = 0 and both stopping criteria on:

| Setting | B | η | Stopping reason | Epochs | ‖θ − θ\*‖ | Validation RMSE (MW) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| GD | 6698 | 0.5 | change in J | 127 | 0.013 | 4.739 |
| Mini-batch | 32 | 0.05 | maximum epochs | 200 | 0.196 | 4.746 |
| SGD | 1 | 0.005 | maximum epochs | 30 | 0.529 | 4.770 |
| SGD with decay γ = 0.2 | 1 | 0.005 | maximum epochs | 30 | 0.131 | 4.740 |

GD stopped on the change in J and reached the validation RMSE of θ\*. In mini-batch and in SGD with constant η, the noise of small batches keeps θ oscillating around the minimum, and neither the change in J nor the gradient norm reach the tolerances. The decay ηₖ = 0.005/(1 + 0.2k) left SGD four times closer to θ\*.

On raw data, with η = 0.01, GD diverges: J is multiplied by about 1.07 × 10⁸ at each epoch, the value of (1 − ηλmax)² computed from the largest eigenvalue of the Hessian ([calculation](docs/formulas/calculations.md)). The training function, the `metrics` function and θ\* are then ready for the experiments.

Sources: [assignment](docs/assignment/assignment.md), sections 4 and 4.1; Aggarwal [[1]](#references), sections 4.2.1.2 (convergence of gradient descent), 4.5.2 and 4.7.2 (stochastic gradient descent).

## Learning rate

For each variant, we compared at least 5 values of η, over several orders of magnitude, with standardised and raw data, to identify a rate that is too small, an adequate one and one that causes oscillation or divergence. The results are related to the eigenvalues of the Hessian and to the conditioning of X̃ᵀX̃.

**Background.** This section tests the error recursion derived in [Implementation of GD, SGD and mini-batch](#implementation-of-gd-sgd-and-mini-batch), $`c_{k+1,\,j} = (1 - \eta\lambda_j)\,c_{k,\,j}`$. Each regime corresponds to a value of the factor $1 - \eta\lambda$ on standardised data ($\lambda_{\min} = 0.1021$, $\lambda_{\max} = 2.4354$, $2/\lambda_{\max} = 0.821$):

| $\eta$ | $1 - \eta\lambda_{\min}$ | $1 - \eta\lambda_{\max}$ | Regime |
| --- | --- | --- | --- |
| $0.001$ | $0.9999$ | $0.9976$ | too small: the error shrinks by less than 0.1% per step |
| $0.5$ | $0.9489$ | $-0.2177$ | adequate: $\lvert 1 - \eta\lambda\rvert < 1$ in every direction |
| $0.8$ | $0.9183$ | $-0.9483$ | still converges, flipping sign in the direction of $\lambda_{\max}$ |
| $1.0$ | $0.8979$ | $-1.4354$ | diverges: $\lvert 1 - \eta\lambda_{\max}\rvert > 1$ and that component grows |

The grids were chosen to cross the theoretical limit: η ∈ {0.001, 0.01, 0.1, 0.5, 0.8, 1.0} for GD, {0.001, 0.01, 0.05, 0.1, 0.2} for mini-batch (B = 32) and {0.0001, 0.001, 0.005, 0.01, 0.05} for SGD, with 300, 60 and 30 epochs. Mini-batch and SGD run each η with the 5 seeds; GD runs once, because it does not depend on the seed. The stopping tolerances are off, to see the full trajectory. On raw data the limit is η < 1.93 × 10⁻⁶, and the grid is {10⁻⁸, 10⁻⁷, 5 × 10⁻⁷, 10⁻⁶, 2 × 10⁻⁶} for the three variants, with the last value deliberately above the limit.

**Conclusions on the learning rate.**

| Variant | Too small | Adequate | Oscillates or diverges |
| --- | --- | --- | --- |
| GD | 0.001: validation RMSE of 336.8 MW after 300 epochs | 0.5: reaches θ\* | 1.0: diverges, J reaches 10⁹⁶ |
| Mini-batch (B = 32) | 0.001: 2.83 from θ\* after 60 epochs | 0.01: validation RMSE of 4.7404 MW | 0.2: the std of the RMSE across seeds rises to 0.037 |
| SGD (B = 1) | 0.0001: 1.32 from θ\* after 30 epochs | 0.001: validation RMSE of 4.7431 MW | 0.05: the std of the RMSE across seeds rises to 0.112 |
| Raw data (all three) | all that converge: the best validation RMSE is 6.30 MW | none | 2 × 10⁻⁶: all three diverge |

The adequate rate for GD is 0.5. GD follows the theoretical limit η < 2/λmax ≈ 0.821: with η = 0.8 it converges and reaches θ\* (‖θ − θ\*‖ ≈ 10⁻⁶), and with η = 1.0 it diverges. In the latter case, the component of the error in the direction of λmax is multiplied by −1.435 at each epoch and J by 2.06, which over 300 epochs takes J from 10⁵ to 10⁹⁶, as the calculation predicts ([calculation](docs/formulas/calculations.md)). η = 0.8 is not faster than 0.5: the slowest factor is 0.949 with η = 0.5 and 0.948 with η = 0.8, because the gain in the direction of λmin is lost in that of λmax. With 0.5 the speed is the same and the margin to the limit is larger. Small rates converge slowly: with η = 0.001, the error in the intercept only shrinks by 26% in 300 epochs and the validation RMSE stays at 337 MW; with η = 0.1 it already reaches 4.74 MW.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/figures/en/line_charts/07_learning_rate_standardised_gd.png" alt="GD: learning rate, standardised data" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="docs/figures/en/line_charts/07_learning_rate_standardised_mini_batch.png" alt="Mini-batch: learning rate, standardised data" width="100%">
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center" valign="top">
      <img src="docs/figures/en/line_charts/07_learning_rate_standardised_sgd.png" alt="SGD: learning rate, standardised data" width="50%">
    </td>
  </tr>
</table>

Mini-batch (B = 32) and SGD (B = 1) need smaller rates, because the gradient of few examples is noisy. With 5 seeds, the best mini-batch has η = 0.01 (validation RMSE of 4.7404 MW; ‖θ − θ\*‖ = 0.065 ± 0.025) and the best SGD has η = 0.001 (4.7431 MW; ‖θ − θ\*‖ = 0.17 ± 0.07). In the tested grid, the larger rates do not diverge but increase the variation across seeds: in SGD, the std of the validation RMSE goes from 0.0064 with η = 0.001 to 0.1121 with η = 0.05.

Without standardisation, λmax ≈ 1.0 × 10⁶ forces η < 1.9 × 10⁻⁶, and the rate η = 0.5, which converges on standardised data, diverges. In the grid from 10⁻⁸ to 2 × 10⁻⁶, the three variants diverge with η = 2 × 10⁻⁶, above the limit, and below it none gets close to the solution. The best validation RMSE is 15.0 MW for GD (η = 10⁻⁶), 6.62 MW for mini-batch (η = 10⁻⁶) and 6.30 MW for SGD (η = 5 × 10⁻⁷), against 4.74 MW with standardisation. All stay about 469 from θ\*, almost the value of the intercept b\* = 469.17: with κ ≈ 4.4 × 10¹⁰, the rate has to be so small that b hardly leaves 0. J still goes down, because AP, which is about 1013 in every row, takes over the role of the intercept ([calculation](docs/formulas/calculations.md)).

<table>
  <tr>
    <td align="center">
      <img src="docs/figures/en/line_charts/08_standardised_vs_raw.png" alt="Standardised vs raw data (GD, θ0 = 0)" width="100%">
    </td>
  </tr>
</table>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/figures/en/line_charts/09_learning_rate_raw_gd.png" alt="GD: learning rate, raw data" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="docs/figures/en/line_charts/09_learning_rate_raw_mini_batch.png" alt="Mini-batch: learning rate, raw data" width="100%">
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center" valign="top">
      <img src="docs/figures/en/line_charts/09_learning_rate_raw_sgd.png" alt="SGD: learning rate, raw data" width="50%">
    </td>
  </tr>
</table>

Sources: [assignment](docs/assignment/assignment.md), sections 5.3 and 6.1; Aggarwal [[1]](#references), sections 4.2.1.2, 4.2.1.3 (divergence) and 4.5.5.

## Mini-batch size

We tested B ∈ {1, 8, 32, 128, N_train}, where B = 1 is SGD and B = N_train is GD. For each B, we recorded the epochs, the number of updates, the time, the final J, the validation error and the variability across seeds. All use the same rate η = 0.01 and 100 epochs, with θ₀ = 0 and 5 seeds, to isolate the effect of the batch.

**Background.** The gradient of a batch is the mean of the individual gradients, $\nabla J_i(\theta) = \tilde x_i\left(\tilde x_i^\top\theta - y_i\right)$, and its expected value is the full gradient:

```math
g_{\mathcal{B}}(\theta) = \frac{1}{B}\sum_{i \in \mathcal{B}} \nabla J_i(\theta), \qquad \mathbb{E}\left[g_{\mathcal{B}}(\theta)\right] = \nabla J(\theta)
```

> Formula **[F32](docs/formulas/formulas.md#F32)**: Unbiased mini-batch gradient.

It is an unbiased estimator, and its variance decreases as B grows, roughly in proportion to 1/B when B is much smaller than N. With E epochs, the total number of updates is:

```math
U = E \cdot \left\lceil \frac{N_{\text{train}}}{B} \right\rceil
```

> Formula **[F33](docs/formulas/formulas.md#F33)**: Number of updates.

In GD the batch is always the whole training set, so shuffling does not change the sum and the result is the same for every seed.

**Conclusions on the mini-batch size.**

| B | Epochs | Updates | Mean time (s) | Final J (mean) | Validation RMSE (MW, mean ± std) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 (SGD) | 100 | 669,800 | 2.11 | 10.4276 | 4.7677 ± 0.0205 |
| 8 | 100 | 83,800 | 0.28 | 10.2968 | 4.7458 ± 0.0041 |
| 32 | 100 | 21,000 | 0.073 | 10.2817 | 4.7395 ± 0.0010 |
| 128 | 100 | 5300 | 0.025 | 10.2791 | 4.7385 ± 0.0005 |
| 6698 (GD) | 100 | 100 | 0.009 | 13,850.68 | 166.3403 ± 0 |

The times are those of one run and change slightly from run to run.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/figures/en/line_charts/10_mini_batch_size_per_epoch.png" alt="Mini-batch size: J per epoch" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="docs/figures/en/line_charts/10_mini_batch_size_per_update.png" alt="Mini-batch size: J per update" width="100%">
    </td>
  </tr>
</table>

Per epoch, small batches go down much faster: after 100 epochs, SGD has a validation RMSE of 4.77 MW and GD, with only 100 steps, stays at 166 MW. This advantage comes only from small batches making more updates per epoch. Per update, the five curves overlap: with η = 0.01, each step reduces J almost the same, whatever B is.

Per time, the order changes. An update costs almost the same with B = 1, 8 or 32 (between 3 and 3.5 µs), because the time goes mostly into the Python loop; that of GD costs about 30 times more, for 6698 times more rows ([calculations](docs/formulas/calculations.md)). So SGD took 2.1 s for the 100 epochs, and mini-batch with B = 128 only 0.025 s, with a lower final J.

Larger batches reduce the noise: the std of the validation RMSE across the 5 seeds goes down from 0.021 with B = 1 to 0.0005 with B = 128, and GD is deterministic. With B = 32 and B = 128, training ends the 100 epochs with a lower J than SGD, in less time and with less variation across seeds.

### A side note: batch size when there are several minima

As seen above, the gradient of a batch is, on average, equal to the full gradient, but each batch has a random error, which shrinks as B grows and vanishes in GD, which uses the whole training set. In our problem J is strictly convex and has a single minimum, θ\*: the batch size changes the speed and the oscillation of training, but all batches approach the same point.

In non-convex problems, such as training neural networks, the cost function may have several valleys, each with its own minimum. There the noise of small batches gets another role: it pushes θ in a different direction at each step and may take it out of a shallow valley, to keep descending in another. With large batches, the gradient is almost exact and the method behaves like GD: it goes down to the bottom of the valley where it started and stays there, even if there are lower minima in other valleys.

The figure illustrates this idea with simulated data: it is not a result of this work, nor was it generated by the script. Its labels are in Portuguese.

<table>
  <tr>
    <td align="center">
      <img src="docs/figures/pt/scatter_plots/10_dimensao_mini_batch_multiplos_minimos.png" alt="Mini-batch size: final MSE by batch size, with several minima (simulated data, labels in Portuguese)" width="100%">
    </td>
  </tr>
</table>

**How to read the figure.**

- **Loss landscape.** The panel at the top left shows a cost function of a single variable with several valleys, in the colours of the main plot: the green point is at the global minimum, the lowest of all, and the others are at higher, local minima.
- **Points.** Each point is one simulated training run, with 14 runs per batch size. The height is the final MSE, and the colour shows the minimum where the run stopped.
- **Horizontal lines.** They mark the MSE of each minimum: 10 at the global one (dashed) and 11.5, 14.5, 16 and 18.5 at the four local minima (dotted).
- **Regions and labels at the bottom.** They show up to which batch size each minimum is still reached: the global one only with B < 150 (the green region), the 2nd with B < 672, the 3rd with B < 1224 and the 4th with B < 2000. The 5th, the highest, appears at every size.
- **Gray curve.** The expected mean MSE for each batch size. It rises from about 12, with the smallest batches, to about 18, with B = 2000: the smaller the noise, the more runs stay in the first valley they find.
- **Horizontal axis.** It is on an n log n scale: the marked values (16, 373, 672, …, 2000) are equally spaced in n log n, not in n. Compared with a linear scale, the region of small batches is tighter.

**In our problem.** J has a single valley, so there are no local minima to get stuck in. In the table above, batches from 1 to 128 all end with J between 10.28 and 10.43, next to J(θ\*) = 10.2788; the differences come mostly from the oscillation around the same minimum, which is larger with small batches. The J of 13,850.68 of GD is not another minimum either: with η = 0.01, GD made only 100 updates in 100 epochs and had not yet reached the bottom. Here the noise of small batches is only a cost, seen in the variation across seeds: the std of the validation RMSE is 0.021 MW with B = 1 and 0.0005 MW with B = 128.

In neural networks the same noise can be an advantage. Keskar et al. [[3]](#references) observed that training with large batches tends to stop in sharp minima, which give worse results on new data, and that the noise of small batches helps to leave those valleys and reach wider minima. The figure shows the idea in a simplified way: in that study, both kinds of batch reached similar results in training, and the difference appeared on the test data.

Sources: [assignment](docs/assignment/assignment.md), section 6.2; Aggarwal [[1]](#references), section 4.5.2; Keskar et al. [[3]](#references).

## Initialisation

We compared three starting points: θ₀ = 0, a random point of small amplitude and a random point of large amplitude. They are the same for all variants, and the results are discussed in light of the convexity of J.

**Background.** The three initialisations are generated with seed 0 and used as they are in GD, mini-batch and SGD:

```math
\theta_0 = 0, \qquad \theta_0 \sim \mathcal{N}\left(0;\ 0.01^2\, I\right), \qquad \theta_0 \sim \mathcal{N}\left(0;\ 100^2\, I\right)
```

> Formula **[F34](docs/formulas/formulas.md#F34)**: Initialisations of θ₀.

By the exact expansion in the [Reference solution θ\*](#reference-solution-θ), J has a single global minimum, because H is positive definite. In GD, each component of the error evolves as $`c_{k,\,j} = (1 - \eta\lambda_j)^k\, c_{0,\,j}`$ and tends to 0 whatever $c_0$ is: the starting point only changes the initial constant. The number of iterations needed to bring the error below a tolerance ε in the slowest direction grows only with the logarithm of the initial error in that direction:

```math
k \approx \frac{\ln\left(\varepsilon / \lvert c_{0,\min}\rvert\right)}{\ln\left\lvert 1 - \eta\lambda_{\min}\right\rvert}
```

> Formula **[F35](docs/formulas/formulas.md#F35)**: Iterations as a function of the initialisation.

So a more distant initialisation asks for more epochs but reaches the same θ\*.

**Conclusions on the initialisation.**

| Variant | η | Initialisation | Initial J | Epochs | Final ‖θ − θ\*‖ |
| --- | ---: | --- | ---: | ---: | ---: |
| GD | 0.5 | zeros | 103,389.71 | 127 | 0.0132 |
| GD | 0.5 | small | 103,389.24 | 127 | 0.0132 |
| GD | 0.5 | large | 102,088.07 | 157 | 0.0129 |
| Mini-batch (B = 32) | 0.01 | all three | — | 60 | 0.0647 ± 0.0248 |
| SGD (B = 1) | 0.005 | all three | — | 40 | 0.4080 ± 0.0777 |

GD stops on the change in J; mini-batch and SGD stop at the maximum number of epochs, and the values are the mean ± std over the 5 seeds.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/figures/en/line_charts/11_initialisation_gd.png" alt="GD: different initialisations, same minimum" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="docs/figures/en/line_charts/11_initialisation_mini_batch.png" alt="Mini-batch: different initialisations, same minimum" width="100%">
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center" valign="top">
      <img src="docs/figures/en/line_charts/11_initialisation_sgd.png" alt="SGD: different initialisations, same minimum" width="50%">
    </td>
  </tr>
</table>

The three initialisations converge to the same minimum, as strict convexity predicts. In GD, all reach J = 10.28. The large initialisation starts from a slightly lower J, because its random intercept (12.57) is a little closer to b\* = 454.41, but needs 30 more epochs (157 against 127). F35 predicts exactly this difference. In the slowest direction, the initial error is 48.5 with the large initialisation and 10.3 with zeros, and each epoch multiplies it by 0.949. So ln(48.5/10.3)/(−ln 0.949) ≈ 30 more epochs are needed ([calculation](docs/formulas/calculations.md)).

In mini-batch and SGD, after 60 and 40 epochs the starting point is no longer noticeable: for each seed, the three initialisations end at practically the same θ (in SGD, exactly the same; in mini-batch, with differences of at most 1.2 × 10⁻⁴ in each component). What makes the result vary is the order of the examples, not the starting point.

Sources: [assignment](docs/assignment/assignment.md), section 6.3; Aggarwal [[1]](#references), sections 4.3 and 4.4.4 (initialisation).

## Learning rate decay

We compared, in SGD, a constant η with the decay ηₖ = η₀/(1 + γk), with η₀ = 0.01, γ = 0.1 and γ = 0.5, 40 epochs and 5 seeds. SGD is the variant where a constant η leaves the highest noise floor, so it is where decay matters most.

**Background.** At the minimum, the full gradient is zero, but the individual gradients are not:

```math
\nabla J(\theta^*) = \frac{1}{N}\sum_{i=1}^{N}\nabla J_i(\theta^*) = 0, \qquad \nabla J_i(\theta^*) = \tilde x_i\, r_i^* \ne 0
```

> Formula **[F36](docs/formulas/formulas.md#F36)**: Individual gradients at the minimum.

The residuals $`r_i^*`$ only cancel out on average. Even at θ\*, SGD takes a step $`-\eta\,\nabla J_i(\theta^*) \ne 0`$ and moves away, oscillating in a region of radius proportional to η. Decay reduces that radius during training:

```math
\eta_k = \frac{\eta_0}{1 + \gamma k}, \qquad \eta_0 = 0.01, \qquad \gamma \in \lbrace 0;\ 0.1;\ 0.5 \rbrace
```

> Formula **[F37](docs/formulas/formulas.md#F37)**: Decay used in the experiments.

In the first epochs ηₖ ≈ η₀, so the initial speed does not change; later, the step shrinks and the oscillation decreases. Since $\sum_k \eta_k = \infty$ (harmonic series), the accumulated step still allows reaching the minimum.

**Conclusions on the decay.**

| γ | η in the last epoch | Final J (mean ± std) | Validation RMSE (MW) | ‖θ − θ\*‖ |
| --- | ---: | ---: | ---: | ---: |
| 0 (constant η) | 0.01 | 10.5587 ± 0.1938 | 4.7983 | 0.618 |
| 0.1 | 0.0020 | 10.3131 ± 0.0162 | 4.7444 | 0.248 |
| 0.5 | 0.00049 | 10.2839 ± 0.0027 | 4.7386 | 0.085 |

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/figures/en/line_charts/12_decay_full_view.png" alt="Rate decay (SGD, 5 seeds): full view" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="docs/figures/en/line_charts/12_decay_zoom_on_floor.png" alt="Rate decay (SGD, 5 seeds): zoom on the floor" width="100%">
    </td>
  </tr>
</table>

- **Initial speed.** It is the same in the three cases, because η₀ is the same and the decay only starts to reduce the step in the second epoch.
- **Oscillations.** With constant η, SGD stays on a noisy floor above the minimum, 0.62 from θ\*. With γ = 0.1 the distance falls to 0.25 and with γ = 0.5 to 0.085, and J approaches J(θ\*) ≈ 10.28.
- **Stability.** The std of J across the 5 seeds goes down from 0.19 to 0.016 and 0.003: with smaller steps at the end of training, the order of the examples weighs less.
- **Validation.** The validation RMSE improves from 4.80 MW to 4.74 MW with γ = 0.5, the value of θ\*.

Sources: [assignment](docs/assignment/assignment.md), section 6.4; Aggarwal [[1]](#references), section 4.4.2.

## Experimental comparison

With a reasonable setting for each variant, chosen on validation, we compared the evolution of J per epoch, per update and per time, and the metrics on training, validation and test. Each setting ran with the 5 seeds, and we report the mean, the standard deviation, the best and the worst value. The test set is only used here and in the [Required results](#required-results).

**Settings compared.**

| Variant | $B$ | $\eta$ | Decay $\gamma$ | Maximum epochs |
| --- | --- | --- | --- | --- |
| GD | $N_{\text{train}} = 6698$ | $0.5$ | — | 500 |
| Mini-batch | $32$ | $0.01$ | — | 150 |
| SGD | $1$ | $0.01$ | $0.5$ | 60 |

GD uses η = 0.5, which converges below the limit 0.82 in [Learning rate](#learning-rate). Mini-batch uses η = 0.01, the lowest validation RMSE of that section (4.7404 MW, against 4.7494 MW with η = 0.05). SGD uses η = 0.01 with decay γ = 0.5, the best version of [Learning rate decay](#learning-rate-decay) (4.7386 MW, against 4.7444 MW with γ = 0.1). With decay, this η beats the best constant η of SGD, 0.001 (4.7431 MW). Mini-batch has no decay, because decay was only tested in SGD and no results justify it in mini-batch.

**The three scales.** The same curve of J can be read against three units:

```math
\text{epochs } E, \qquad \text{updates } U = E\left\lceil N/B \right\rceil, \qquad \text{time } t \approx U \cdot c(B)
```

> Formula **[F38](docs/formulas/formulas.md#F38)**: Units of comparison: epochs, updates and time.

In the last one, c(B) is the cost of an update. One SGD epoch makes N updates and one GD epoch makes a single one, so the order of the variants changes with the unit. Over the 5 seeds $s = 1, \dots, 5$ we present the mean $\bar m = \frac{1}{5}\sum_s m_s$, the standard deviation $\sqrt{\frac{1}{5}\sum_s (m_s - \bar m)^2}$, the best $\min_s m_s$ and the worst $\max_s m_s$ of each metric $m$.

**Conclusions of the experimental comparison.**

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/figures/en/line_charts/13_comparison_per_epoch.png" alt="GD vs mini-batch vs SGD: J per epoch" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="docs/figures/en/line_charts/13_comparison_per_update.png" alt="GD vs mini-batch vs SGD: J per update" width="100%">
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center" valign="top">
      <img src="docs/figures/en/line_charts/13_comparison_per_time.png" alt="GD vs mini-batch vs SGD: J per time" width="50%">
    </td>
  </tr>
</table>

The reading of the convergence changes with the scale of the axis:

- **Per epoch**, mini-batch and SGD go down faster, because they make 210 and 6698 updates per epoch; GD needs 127 epochs.
- **Per update**, GD is the most efficient: with the exact gradient it accepts η = 0.5 and converges in 127 updates, while mini-batch and SGD, with η = 0.01, make 31,500 and 401,880. During the descent, the curves of mini-batch and SGD coincide, as in [Mini-batch size](#mini-batch-size), because they use the same η = 0.01 (the decay of SGD only reduces the step from the second epoch on).
- **Per time**, GD wins again: 0.012 s, against 0.11 s for mini-batch and 1.3 s for SGD. It makes far fewer updates, and each one, vectorised, costs only about 28 times one of SGD ([calculations](docs/formulas/calculations.md)).

| Algorithm | Set | MSE | RMSE (MW) | R² | ‖θ − θ\*‖ |
| --- | --- | ---: | ---: | ---: | ---: |
| GD | training | 20.5577 | 4.5341 | 0.9298 | 0.0132 |
| GD | validation | 22.4548 | 4.7386 | 0.9222 | 0.0132 |
| GD | test | 20.0981 | 4.4831 | 0.9298 | 0.0132 |
| Mini-batch | training | 20.5719 | 4.5356 | 0.9297 | 0.0878 |
| Mini-batch | validation | 22.4619 | 4.7394 | 0.9221 | 0.0878 |
| Mini-batch | test | 20.1122 | 4.4847 | 0.9298 | 0.0878 |
| SGD | training | 20.5642 | 4.5348 | 0.9298 | 0.0562 |
| SGD | validation | 22.4691 | 4.7402 | 0.9221 | 0.0562 |
| SGD | test | 20.0953 | 4.4828 | 0.9298 | 0.0562 |

Means over the 5 seeds. Variability of the test RMSE across the seeds:

| Algorithm | Mean (MW) | Std. dev. | Best | Worst |
| --- | ---: | ---: | ---: | ---: |
| GD | 4.4831 | 0.0000 | 4.4831 | 4.4831 |
| Mini-batch | 4.4847 | 0.0021 | 4.4822 | 4.4886 |
| SGD | 4.4828 | 0.0007 | 4.4820 | 4.4837 |

The three algorithms reach practically the same solution: test RMSE of 4.48 MW and R² of 0.93, the values of θ\*. The mean distances to θ\* are 0.013 for GD, 0.056 for SGD and 0.088 for mini-batch. GD is deterministic; SGD and mini-batch vary little across seeds, with a std of at most 0.0021 MW in the test RMSE. In all three, the validation RMSE (4.74 MW) is the highest of the three sets and the test one (4.48 MW) the lowest, the same order observed with θ\*: these are differences between the datasets, not from training.

Sources: [assignment](docs/assignment/assignment.md), section 7.

## Required results

The assignment asks for nine results. The table shows where each one is; the last ones are in this section.

| # | Result | Where |
| :---: | --- | --- |
| 1 | Evolution of J per epoch, per update and per time | [Experimental comparison](#experimental-comparison) |
| 2 | Comparison of learning rates | [Learning rate](#learning-rate) |
| 3 | Comparison of mini-batch sizes | [Mini-batch size](#mini-batch-size) |
| 4 | Standardised and non-standardised data | [Learning rate](#learning-rate) and summary table, below |
| 5 | Training and validation errors | [Evaluation metrics](#evaluation-metrics) and [Experimental comparison](#experimental-comparison) |
| 6 | Variability across seeds | violin plot, below, and [Experimental comparison](#experimental-comparison) |
| 7 | Observed vs predicted values on the test set | below |
| 8 | Analysis of the test residuals | below |
| 9 | Summary table of settings and final results | below |

**Background.** On the test set, with $n = 1435$ observations, the residuals and their summary are:

```math
e_i = \hat y_i - y_i, \qquad \bar e = \frac{1}{n}\sum_{i=1}^{n} e_i, \qquad s_e = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(e_i - \bar e\right)^2}
```

> Formula **[F39](docs/formulas/formulas.md#F39)**: Statistics of the residuals.

The residual has the same sign as in the [Theoretical background](#theoretical-background): positive when the model predicts above the actual value. A well-fitted model has $\bar e \approx 0$, residuals with no pattern against $\hat y$ and points $(y_i, \hat y_i)$ close to the line $\hat y = y$. When $\bar e \approx 0$, $s_e$ practically coincides with the test RMSE.

**Conclusions of the final results.**

**Variability across seeds.**

<table>
  <tr>
    <td align="center">
      <img src="docs/figures/en/boxplots/14_rmse_seed_variability.png" alt="Variability of the validation RMSE over 5 seeds" width="70%">
    </td>
  </tr>
</table>

Each algorithm has 5 values of validation RMSE, one per seed. GD appears as a line, because it is deterministic: 4.7386 MW in the 5 seeds, practically the value of θ\* (4.7388 MW, the dashed line). Mini-batch is the most spread, from 4.7343 to 4.7427 MW, and SGD goes from 4.7375 to 4.7432 MW. Some seeds fall below θ\*, because θ\* minimises the error on training and not on validation. The differences across seeds are below 0.01 MW, far below the error of the model itself.

**Observed vs predicted on the test set.**

<table>
  <tr>
    <td align="center">
      <img src="docs/figures/en/scatter_plots/15_observed_vs_predicted_test.png" alt="Observed vs predicted (test)" width="70%">
    </td>
  </tr>
</table>

The final model is GD, which converges to θ\*. On the test set it has an RMSE of 4.48 MW and R² of 0.93. The points (y, ŷ) stay next to the line ŷ = y over the whole range of PE. The correlation between observed and predicted is 0.964, and its square coincides with R².

**Test residuals.**

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/figures/en/scatter_plots/16_residuals_vs_prediction.png" alt="Residual vs prediction (test)" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="docs/figures/en/boxplots/16_boxplot_test_residuals.png" alt="Test residuals (ŷ − y)" width="100%">
    </td>
  </tr>
</table>

The residuals ŷ − y have a mean of 0.006 MW and a standard deviation of 4.48 MW, the same value as the test RMSE, as it should be when the mean is almost zero. The distribution is almost symmetric (skewness −0.06 and median 0.25 MW), and 96% of the residuals are within two standard deviations of the mean, close to the 95% of a normal distribution. The extremes go from −16.8 to 23.3 MW.

The plot of residual against prediction shows a slight curvature: the mean residual is −2.2 MW for predictions below 435 MW, about +1 MW between 435 and 465 MW and −1.6 MW above 475 MW ([table](docs/formulas/calculations.md)). The model underestimates PE at the extremes and overestimates it in the middle. The relation between the variables and PE is not exactly linear, and this is a limit of the linear model with these four variables.

**Summary table of the settings and final results.**

| Setting | η | B | Epochs | Updates | Time (s) | Training RMSE | Validation RMSE | Test RMSE | Test R² | ‖θ − θ\*‖ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference θ\* (QR) | — | — | — | — | — | 4.5341 | 4.7388 | 4.4832 | 0.9298 | 0 |
| GD | 0.5 | 6698 | 127 | 127 | 0.012 | 4.5341 | 4.7386 | 4.4831 | 0.9298 | 0.0132 |
| Mini-batch | 0.01 | 32 | 150 | 31,500 | 0.11 | 4.5356 | 4.7394 | 4.4847 | 0.9298 | 0.0878 |
| SGD, γ = 0.5 | 0.01 | 1 | 60 | 401,880 | 1.3 | 4.5348 | 4.7402 | 4.4828 | 0.9298 | 0.0562 |
| GD, raw data | 10⁻⁶ | 6698 | 300 | 300 | 0.029 | 15.1239 | 14.9972 | 14.8491 | 0.2303 | 469.17 |

RMSE values are in MW and times are those of one run, which vary slightly between runs. GD, mini-batch and SGD show the mean over the 5 seeds; the reference and GD on raw data run once. On standardised data, the three algorithms are within 0.1 of θ\* and have the same errors as the reference on the three sets. On raw data, GD with the largest stable rate falls far short: test RMSE of 14.85 MW and R² of 0.23, 469 from θ\*.

Sources: [assignment](docs/assignment/assignment.md), section 8.

## Integration and validation

The script [`gd_ccpp.py`](gd_ccpp.py) runs from start to end without manual changes or errors, from any folder, as described in [How to Run](#how-to-run). It prints the tables to the console and saves the 43 figures in `docs/figures/en/`, organised by kind of plot. The illustration of the [side note on mini-batch](#a-side-note-batch-size-when-there-are-several-minima), with simulated data, is the only figure the script does not generate. A full run took about 90 s, with Python 3.9.6, NumPy 2.0.2, pandas 2.3.3 and matplotlib 3.9.4. The time was measured without windows, with `MPLBACKEND=Agg python gd_ccpp.py`: in matplotlib's interactive mode, each figure opens in a window and the script only continues when it is closed.

**Reproducibility.**

- The training, validation and test split uses seed 42 (`np.random.default_rng(42)`).
- The random experiments use seeds 0, 1, 2, 3 and 4 (`SEEDS`), which fix the order of the examples in each epoch. The random starting points are generated with seed 0.
- The metrics, the values of J and the final θ repeat between runs. Only the times change and, from machine to machine, rounding errors far below the decimal places shown.

## Conclusion

The problem has a unique solution. All eigenvalues of the Hessian (1/N)X̃ᵀX̃ are positive, the smallest being 0.1021, so J is strictly convex and θ\* is the only minimum. Obtained by QR, without inverting X̃ᵀX̃, the reference has an RMSE of 4.53 MW on training and 4.74 MW on validation. The three initialisations took GD to the same point, 0.013 from θ\*; the most distant one needed 30 more epochs, as the error recursion predicts.

Standardisation decides whether the problem can be solved by gradient methods. With it, κ = 23.84 and GD converges for any η below 0.82. Without it, κ ≈ 4.4 × 10¹⁰ and the limit drops to 1.9 × 10⁻⁶. On raw data, none of the three variants got close to θ\*: the best validation RMSE was 6.30 MW, for SGD, against 4.74 MW with standardisation.

The learning rate has to go down when the batch gets smaller. In GD, the adequate rate was 0.5, and the theoretical limit was confirmed: 0.8 converges and 1.0 diverges. In mini-batch and SGD, the best validation RMSE came with 0.01 and 0.001. With constant η, SGD keeps oscillating around the minimum; the decay γ = 0.5 reduced the distance to θ\* from 0.62 to 0.085 and the std of J across seeds from 0.19 to 0.003.

The comparison between algorithms depends on the scale of the axis. Per epoch, small batches win: after 100 epochs with η = 0.01, SGD has a validation RMSE of 4.77 MW and GD is still at 166 MW. Per update, with the same η, the curves coincide, and the advantage per epoch comes only from the number of updates. Per time, GD wins: it made 127 vectorised updates, against 401,880 for SGD, which took about 100 times longer. Larger batches give more stable results: the std of the validation RMSE across seeds goes down from 0.021 with B = 1 to 0.0005 with B = 128.

With the settings chosen on validation, the three algorithms generalise in the same way. The test RMSE is 4.48 MW and R² is 0.93 in all three, equal to those of the reference, and the training (4.53 MW) and validation (4.74 MW) errors are close to the test one, with no signs of overfitting in a 5-parameter model. The test residuals have an almost zero mean but show a slight curvature against the prediction: the relation is not exactly linear, a limit of the model with these four variables.

In this problem, with 6698 examples and 5 parameters, GD with standardised data is the best choice: it is deterministic, the fastest and the closest to θ\*. The advantage of SGD and mini-batch, more progress per epoch, would only pay off with much larger datasets, where a full pass through the data is expensive.

## Work plan

The work was split into three parts: data, theory and implementation (Artur), experiments (Luan) and integration and conclusions (Artur and Luan).

| Student | Responsibility |
| :---: | --- |
| Artur | [Dataset preparation and validation](#dataset-preparation-and-validation), [Analysis of the descriptive statistics](#analysis-of-the-descriptive-statistics), [Correlations](#correlations) and [Dataset split](#dataset-split) |
| Artur | [Standardisation and matrix X̃](#standardisation-and-matrix-x̃) |
| Artur | [Theoretical background](#theoretical-background) and [Reference solution θ\*](#reference-solution-θ) |
| Artur | [Implementation of GD, SGD and mini-batch](#implementation-of-gd-sgd-and-mini-batch) and [Stopping criteria and metrics](#stopping-criteria-and-metrics) |
| Luan | [Learning rate](#learning-rate), [Mini-batch size](#mini-batch-size) and [Initialisation](#initialisation) |
| Luan | [Learning rate decay](#learning-rate-decay) and [Experimental comparison](#experimental-comparison) |
| Luan | [Required results](#required-results) |
| Artur and Luan | [Integration and validation](#integration-and-validation) and [Conclusion](#conclusion) |
| Artur and Luan | Preparation of the slides |

## References

1. **Aggarwal, C. C.** (2020). *Linear Algebra and Optimization for Machine Learning*. Springer. Reference book of the course, used mostly in the chapters on linear algebra, eigenvalues and optimisation.
2. **Bishop, C. M.** (2006). *Pattern Recognition and Machine Learning*. Springer. Chapter 3, on linear regression models.
3. **Keskar, N. S., Mudigere, D., Nocedal, J., Smelyanskiy, M. and Tang, P. T. P.** (2017). On large-batch training for deep learning: generalization gap and sharp minima. *International Conference on Learning Representations (ICLR)*. Available at <https://arxiv.org/abs/1609.04836>.
4. [Silva, L.](https://www.isel.pt/docentes/luis-manuel-ferreira-da-silva) (2026). *Métodos Matemáticos em Inteligência Artificial*: lecture slides (in Portuguese). ISEL, Department of Mathematics.
5. [Silva, L.](https://www.isel.pt/docentes/luis-manuel-ferreira-da-silva) (2026). *Fichas de exercícios de Métodos Matemáticos em Inteligência Artificial* (exercise sheets, in Portuguese). ISEL, Department of Mathematics.
6. **Tüfekci, P. and Kaya, H.** (2014). *Combined Cycle Power Plant* [dataset]. UCI Machine Learning Repository. Available at <https://doi.org/10.24432/C5002N>.
7. **Tüfekci, P.** (2014). Prediction of full load electrical power output of a base load operated combined cycle power plant using machine learning methods. *International Journal of Electrical Power & Energy Systems*, 60, 126-140.

## License

The code, texts, figures, reports and slides of this project are under the [MIT license](LICENSE): they may be used, modified and distributed, including for commercial purposes, as long as the copyright notice is kept.

The MIT license does not cover the third-party material included in the repository:

- **CCPP data** (`data/ccpp.csv`, `data/uci_description.txt` and the derived data in `data/exports/`): dataset by Tüfekci and Kaya, distributed by the [UCI Machine Learning Repository](https://doi.org/10.24432/C5002N) under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. The CSV was obtained from the first sheet of the original file.
- **ISEL logo** (`docs/logo/logo_isel.png`, also where it appears in other documents) and **assignment** (`docs/assignment/assignment.pdf` and its translation `docs/assignment/assignment.md`): they belong to their respective owners.
