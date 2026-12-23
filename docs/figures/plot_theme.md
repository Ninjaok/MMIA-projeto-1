# Plot theme

Standard colours and style of the figures produced by [`gd_ccpp.py`](../../gd_ccpp.py). The figures are saved in [`docs/figures/en/`](en) as PNG (150 dpi) when the script runs. The Portuguese version of the script writes the same figures to [`docs/figures/pt/`](pt).

## Colour of each variable

Each CCPP variable always has the same colour in every plot where it appears alone. In the code, the colours are in `VARIABLE_COLORS`. All the colour lists are in [`plot_theme.py`](plot_theme.py), which both versions of the script import, so the theme does not depend on the language.

| Variable | Name | Unit | Colour | Hex |
| :---: | --- | :---: | --- | :---: |
| AT | Ambient temperature | °C | yellow | `#e09b00` |
| V | Exhaust vacuum | cm Hg | reddish orange | `#e4572e` |
| AP | Ambient pressure | mbar | medium purple | `#9467bd` |
| RH | Relative humidity | % | blue | `#257de0` |
| PE | Net electrical energy output | MW | green | `#008a17` |

## Spacing of the text lines

- The elements of each line below a plot (statistics, legends, notes) have the same space between them and half that space at the margins, across the width of the plot (`spread_line` in `gd_ccpp.py`).
- The legend at the bottom right of the individual boxplots is outside this rule; the other elements on the same line follow it in the space left of the legend.

## Neutral colours

| Use | Hex |
| --- | :---: |
| Titles, mean (◆) | `#191919` |
| Axes, units, supporting text | `#666666` |
| Grid | `#e6e6e6` |
| Outline of the distribution in boxplots | `#999999` |
| Background | `#ffffff` |

## Boxplot style (`01_boxplot_*.png`)

- Centred title above, in the form `symbol - name` (e.g. `AT - Ambient temperature`).
- Box from Q1 to Q3 in the variable colour with 20% opacity fill (suffix `33` in the hex); the median is a thicker stroke in the same colour.
- Whiskers follow Tukey's rule (1.5·IQR); outliers are empty circles in the variable colour.
- The mean is a dark diamond ◆ with a white outline.
- Behind, the actual distribution of the variable, upwards only, from the base of the plot: Gaussian kernel density (KDE) with Silverman's bandwidth. Filled with a light tint of the variable colour (60% mixed with white, alpha 0.25) and a gray `#999999` outline with alpha 0.75.
- Vertical grid only; no top, right or left spines.
- Legend for mean (◆), median (stroke in the variable colour), outliers (○) and distribution, below the plot, right-aligned on the outliers line.
- x axis with the variable name and short unit, e.g. `Relative humidity (%)` or `residual (MW)`.
- Below the axis label: mean, standard deviation, range, kurtosis (with its type), minimum, Q1, median, Q3, maximum, number of outliers and N, as **label:** value (bold label, regular value).

## Correlation matrix style (`02_correlation_matrix.png`)

- Lower triangle only, without the diagonal: the matrix is symmetric and the diagonal is always 1. A 4 × 4 grid, with V, AP, RH and PE on the rows and AT, V, AP and RH on the columns (10 pairs).
- Scale from −1 to +1 with three colours (`CORRELATION_COLORS`): −1 red `#f52b2b`, 0 light yellow `#fffa96` and +1 green `#008a17`.
- Cells separated by white lines, with the value (3 decimal places) in `#191919`.
- Centred bold title, 13.8 pt (`apply_theme`); variable names in `#666666`, no spines or tick marks.
- Colour bar on the right, as tall as the matrix, numbers in `#666666` and outline `#e6e6e6`, as in the level curves.
- Below, an italic note, alpha 0.5, explaining why half of the matrix is missing.

## Style of the PE vs explanatory scatter plots (`03_correlation_pe_*.png`)

- One figure per explanatory variable (AT, V, AP and RH).
- Centred bold title, 13.8 pt, broken in two lines before the second variable: `Correlation of PE - Net electrical energy output` / `and <symbol> - <name>`, with space below.
- Points in the variable colour (`VARIABLE_COLORS`), size 6, alpha 0.25, to show density.
- Least squares line in the PE colour (`#008a17`).
- 95% prediction band in black with 0.10 opacity: $`\hat y \pm 1.96\, s \sqrt{1 + 1/n + (x - \bar x)^2 / S_{xx}}`$. The confidence band of the line is not used because, with n = 9568, it would be only ±0.3 to ±1 MW.
- Below the plot, centred: correlation with PE, r² and classification (**label:** value) and, on the next line, the legend of the line and band, with the half-width of the band at the mean of x (e.g. ± 10.6 MW for AT); below, an italic note, alpha 0.5, explaining that MW (megawatt) is the unit of PE.

## Style of the combined boxplots (`04_combined_boxplot_*.png`)

- One plot per set (training, validation and test), with the five variables side by side, each in its colour.
- Behind each box, the violin of the distribution (mirrored KDE), in a light tint of the variable colour (alpha 0.25) with a gray `#999999` outline (alpha 0.75); the box is narrower (0.3) to fit inside the violin.
- The five variables are equally spaced, with half a space at the margins (x axis from −0.5 to 4.5).
- Values standardised with the training μ and σ, $z = (x - \mu_{\text{train}})/\sigma_{\text{train}}$, and the same y axis in the three plots for comparison; dashed gray line at $z = 0$.
- Centred bold title, 13.8 pt: `Combined boxplot of the <name> set`.
- Below, centred: size, proportion and, per variable, mean, median, standard deviation, minimum and maximum in the original unit (**label:** value), and the legend of the symbols.

## Theme of the line, surface and scatter plots (`05_*` to `16_*`)

Applied by the function `apply_theme` in `gd_ccpp.py`.

- Centred bold title, 13.8 pt, in `#191919`, without section prefixes.
- Axes, units and numbers in gray `#666666`; no top or right spines.
- Grid `#e6e6e6` behind the data; on logarithmic axes, the minor grid is `#f2f2f2`.
- Legend without a box, text `#666666`. In the cuts of J (`06_*`, with the 4 entries on one line) and in the convergence plots (`07_*` to `13_*`) it is centred below the plot, so it does not cover the curves.
- Series in the order of `SERIES_COLORS`: `#257de0`, `#e4572e`, `#008a17`, `#9467bd`, `#e09b00`, `#666666`. Diverging rates are dashed, with "(diverges)" in the legend.
- Algorithms always in the same colour (`ALGORITHM_COLORS`): GD `#257de0`, mini-batch `#008a17`, SGD `#e4572e`.
- Bands across seeds (minimum–maximum) in a light tint of the series colour.
- Surfaces and level curves use the `viridis` colour map; θ\* is a `#191919` star with a white outline.
- One plot per file whenever the figure had independent panels (per variant, data version or scale). In the README, plots of the same figure are in a two-column `<table>`; a leftover last one is centred at 50%.

## Style of the variability across seeds (`14_rmse_seed_variability.png`)

- Horizontal: algorithms on the y axis (GD on top) and validation RMSE on the x axis.
- One boxplot per algorithm, in its colour, with the violin of the distribution behind (mirrored KDE, Silverman bandwidth), as in the combined boxplots.
- GD is deterministic (the 5 seeds give the same value), so it has no violin.
- The mean is a dark diamond ◆ with a white outline; the RMSE of θ\* is a dashed gray line.
- Legend below the plot: mean, median, outlier, violin and θ\*.

## Style of the test residuals (`16_*.png`)

- `scatter_plots/16_residuals_vs_prediction`: residual against prediction, points in the PE colour (alpha 0.25) and the zero line in `#191919` with alpha 0.5; legend below the plot.
- `boxplots/16_boxplot_test_residuals`: the same style as the `01_boxplot_*` boxplots (function `boxplot_with_distribution`), in the PE colour. Behind, the actual distribution of the residuals (KDE); below, mean, standard deviation, range, kurtosis, minimum, Q1, median, Q3, maximum, outliers and N. No histogram is used.

## Style of observed vs predicted (`15_observed_vs_predicted_test.png`)

- Points in the PE colour (alpha 0.25) and the line ŷ = y in `#191919` with alpha 0.5, so it does not weigh on the points; legend below the plot.

## Organisation

Each kind of plot has its subfolder. Files are named `NN_description.png`, numbered in order of appearance.

| Folder | Kind of plot | Figures |
| --- | --- | --- |
| `boxplots/` | boxplot | `01_boxplot_at` … `01_boxplot_pe`, `04_combined_boxplot_1_train` … `04_combined_boxplot_3_test`, `14_rmse_seed_variability`, `16_boxplot_test_residuals` |
| `heatmaps/` | heat map | `02_correlation_matrix` |
| `surfaces/` | 3D surface and level curves | `05_surface_unstandardised`, `05_level_curves_unstandardised`, `05_surface_standardised`, `05_level_curves_standardised` |
| `line_charts/` | line chart | `06_b` … `06_w_rh` (one per parameter), `07_learning_rate_standardised_{gd,mini_batch,sgd}`, `08_standardised_vs_raw`, `09_learning_rate_raw_{gd,mini_batch,sgd}`, `10_mini_batch_size_{per_epoch,per_update}`, `11_initialisation_{gd,mini_batch,sgd}`, `12_decay_{full_view,zoom_on_floor}`, `13_comparison_{per_epoch,per_update,per_time}` |
| `scatter_plots/` | scatter plot | `03_correlation_pe_at` … `03_correlation_pe_rh`, `15_observed_vs_predicted_test`, `16_residuals_vs_prediction` |

The illustration with simulated data, `10_dimensao_mini_batch_multiplos_minimos`, is not generated by the script and exists only with Portuguese labels, in `docs/figures/pt/scatter_plots/`.
