# Computational assignment

**Gradient Descent: theory, implementation and experimental analysis**  
Mathematical Methods in Artificial Intelligence

English translation of the [original assignment](assignment.pdf) (in Portuguese), which prevails in case of doubt.

## 1. Context and goals

Gradient descent is a fundamental method of numerical optimisation and underlies many machine learning algorithms. This assignment aims to study, implement and compare:

- **Gradient Descent (GD)**, or batch gradient descent;
- **Stochastic Gradient Descent (SGD)**;
- **Mini-batch Gradient Descent**.

The work should combine mathematical foundations, implementation from scratch, systematic exploration of hyperparameters and critical analysis of the results. In the end, students should be able to formulate a regression problem as an optimisation problem, derive the gradient and the Hessian, implement the three variants and compare their performance in terms of convergence, stability, computational cost and generalisation.

## 2. Dataset and regression problem

The *Combined Cycle Power Plant* dataset from the UCI Machine Learning Repository must be used: <https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant>

It contains N = 9568 observations collected over six years, between 2006 and 2011, with the plant working at full load. There are no missing values. Each observation has four real explanatory variables and one continuous response.

| Symbol | Variable | Unit | Role |
| :---: | --- | :---: | --- |
| AT | Ambient temperature | °C | explanatory |
| V | Exhaust vacuum | cm Hg | explanatory |
| AP | Ambient pressure | mbar | explanatory |
| RH | Relative humidity | % | explanatory |
| PE | Net hourly electrical energy output | MW | response |

For each observation, consider

```math
x_i = \begin{bmatrix} AT_i & V_i & AP_i & RH_i \end{bmatrix}^\top \in \mathbb{R}^4, \qquad y_i = PE_i \in \mathbb{R}.
```

Fit the linear regression model $\hat y_i = w^\top x_i + b$, with $w \in \mathbb{R}^4$ and $b \in \mathbb{R}$, minimising the mean squared error

```math
J(w, b) = \frac{1}{2N}\sum_{i=1}^{N}\left(w^\top x_i + b - y_i\right)^2.
```

Including the intercept in the data matrix, define

```math
\tilde X = \begin{bmatrix} 1 & AT_1 & V_1 & AP_1 & RH_1 \\ \vdots & \vdots & \vdots & \vdots & \vdots \\ 1 & AT_N & V_N & AP_N & RH_N \end{bmatrix} \in \mathbb{R}^{N \times 5}, \qquad \theta = \begin{bmatrix} b & w_1 & w_2 & w_3 & w_4 \end{bmatrix}^\top \in \mathbb{R}^5.
```

Then $\hat y = \tilde X \theta$ and $J(\theta) = \frac{1}{2N}\lVert \tilde X\theta - y \rVert_2^2$.

## 3. Part I: theoretical background

### 3.1 Gradient, Hessian and convexity

1. Determine $\nabla_w J(w, b)$ and $\partial J/\partial b$ analytically.
2. Obtain $\nabla J(\theta)$ in matrix form.
3. Determine the Hessian $\nabla^2 J(\theta)$.
4. Show that $J$ is convex and give conditions that guarantee strict convexity and uniqueness of the minimiser.
5. Explain the consequences of convexity for the relation between local and global minima.

### 3.2 Reference solution

Determine a reference solution using the normal equations, $\tilde X^\top\tilde X\theta = \tilde X^\top y$, or, preferably, a numerically stable solution by QR decomposition or pseudoinverse. The reference solution will be used to evaluate the iterative solutions through $\lVert\theta_{\text{estimated}} - \theta^*\rVert_2$. The inverse of $\tilde X^\top\tilde X$ must not be computed explicitly.

## 4. Part II: implementation

The algorithms must be implemented from scratch, using vector and matrix operations, for example with NumPy. Ready-made optimisers, such as `scipy.optimize`, `SGDRegressor`, or those of PyTorch, TensorFlow or Keras, are not allowed. Each algorithm must accept at least: learning rate, maximum number of epochs, initialisation, mini-batch size, shuffling option and random seed.

### 4.1 Stopping criteria

Implement at least two of the following criteria, besides a maximum number of epochs:

```math
\lvert J(\theta_{k+1}) - J(\theta_k) \rvert < \varepsilon, \qquad \lVert \nabla J(\theta_k) \rVert_2 < \varepsilon, \qquad \lVert \theta_{k+1} - \theta_k \rVert_2 < \varepsilon.
```

## 5. Part III: data preparation

### 5.1 Exploratory analysis

Give a short description of the dataset, including descriptive statistics, distributions of the five variables and the correlation matrix. Identify differences of scale between the four explanatory variables and discuss their possible consequences for the optimisation.

### 5.2 Data split

Split the observations randomly into 70% for training, 15% for validation and 15% for test. The split must be reproducible. The test set may only be used in the final evaluation. Hyperparameter selection must be based on the validation set.

### 5.3 Standardisation

Compare the algorithms with and without standardisation of the four explanatory variables:

```math
x_{ij}^{\text{std}} = \frac{x_{ij} - \mu_j}{\sigma_j}, \qquad j = 1, \dots, 4.
```

The values $\mu_j$ and $\sigma_j$ must be computed on the training set only and then applied to validation and test. The intercept must not be standardised. Relate the results to the conditioning of $\tilde X^\top\tilde X$ and to the geometry of the level curves of $J$.

## 6. Part IV: hyperparameter exploration

### 6.1 Learning rate

For each variant, compare at least five values of η over several orders of magnitude. A possible initial grid is $\eta \in \lbrace 10^{-5}, 10^{-4}, 10^{-3}, 10^{-2}, 10^{-1} \rbrace$, but it must be adjusted, with justification, to standardised and non-standardised data. Identify a rate that is too small, an adequate one and, if possible, one that causes oscillation or divergence. Relate the behaviour of GD to the eigenvalues of the Hessian. For the quadratic problem, discuss the theoretical condition on η that guarantees convergence.

### 6.2 Mini-batch size

Compare $B \in \lbrace 1, 8, 32, 128, N_{\text{train}} \rbrace$. Note that B = 1 is SGD and B = N_train is GD. For each value, record the number of epochs, total number of updates, running time, final value of J, validation error and variability of the trajectory.

### 6.3 Initialisation

Compare at least: (1) θ₀ = 0; (2) random initialisation of small amplitude; (3) random initialisation of larger amplitude. Use the same initialisations in the different variants and discuss the results in light of the convexity of the problem.

### 6.4 Learning rate decay

Compare a constant rate with at least one decay strategy, for example

```math
\eta_k = \frac{\eta_0}{1 + \lambda k} \qquad \text{or} \qquad \eta_k = \eta_0\gamma^k, \quad 0 < \gamma < 1.
```

Analyse initial speed, stability, oscillations and validation performance.

## 7. Part V: experimental comparison

Select a reasonable setting for GD, SGD and mini-batch GD. Compare the evolution of the objective function: (1) against the number of epochs; (2) against the number of updates; (3) against the running time. Explain why the conclusion may change with the scale used.

Present, on the training, validation and test sets, at least:

```math
\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat y_i)^2, \qquad \text{RMSE} = \sqrt{\text{MSE}}, \qquad R^2 = 1 - \frac{\sum_i (y_i - \hat y_i)^2}{\sum_i (y_i - \bar y)^2}, \qquad \lVert\theta_{\text{estimated}} - \theta^*\rVert_2.
```

Random experiments must be repeated with at least five seeds. Report mean, standard deviation, best and worst value. A conclusion about SGD or mini-batch must not be based on a single run.

## 8. Part VI: required results

The report must contain, at least:

1. evolution of J per epoch, per update and per time;
2. comparison of learning rates;
3. comparison of mini-batch sizes;
4. comparison between standardised and non-standardised data;
5. training and validation errors;
6. variability across seeds, through boxplots or equivalent plots;
7. plot of observed versus predicted values on the test set;
8. analysis of the residuals on the test set;
9. summary table of the settings and final results.

All plots must have a title, labelled axes, a legend and adequate scales. A logarithmic scale must be used when necessary.

## 9. Deliverables

Each group must deliver:

1. a PDF report, with a recommended maximum of 15 pages, excluding appendices;
2. a Jupyter notebook or an organised set of Python files;
3. a README with running instructions, dependencies, Python version, file structure, seeds used and approximate running time.

The code must be commented, reproducible, run without manual changes and avoid unnecessary repetition. All experimental decisions must be justified.

## Dataset reference

P. Tüfekci and H. Kaya, *Combined Cycle Power Plant*, UCI Machine Learning Repository, 2014. DOI: [10.24432/C5002N](https://doi.org/10.24432/C5002N).
