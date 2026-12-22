# -*- coding: utf-8 -*-
"""
Gradient Descent: theory, implementation and experimental analysis
=====================================================================

Computational assignment of MMIA - Mathematical Methods in Artificial Intelligence
MSc in Applied Mathematics for Industry - ISEL

Group: Luan Ribeiro (54993) · Artur Albuquerque (55793)

GD, SGD and mini-batch GD implemented from scratch in NumPy for linear regression
on the Combined Cycle Power Plant dataset (UCI).

How to run (from any folder):

    python gd_ccpp.py

The file is split into "# %%" cells: in VS Code or Spyder each cell can be run on
its own, as in a notebook. The cell titles follow the sections of README.md, which
holds the explanation and conclusions for every result. The formulas cited in the
comments (F01, F02, …) are in docs/formulas.md.

The script reads data/ccpp.csv, prints the tables to the console and saves the
figures in figures/<kind of plot>/. The train, validation and test split uses seed
42 and the random experiments use seeds 0 to 4 (SEEDS).
A full run takes about a minute and a half (machine dependent).
"""


# %% Setup: project folders and figure helper functions
import os

# Folder of this file: the data is read from data/ relative to it,
# so the script runs from any folder.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(PROJECT_DIR, "data", "ccpp.csv")

print("Project folder:", PROJECT_DIR)
print("Data file:", DATA_PATH)

# Every figure is saved in figures/<kind of plot>/ (PNG) before being shown.
FIGURES_DIR = os.path.join(PROJECT_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


def save_and_show(file_name):
    import matplotlib.pyplot as plt
    # file_name includes the subfolder of the kind of plot, e.g. "boxplots/01_boxplot_at".
    file_path = os.path.join(FIGURES_DIR, file_name + ".png")
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    plt.savefig(file_path, dpi=150, bbox_inches="tight")
    print("Figure saved to:", file_path)
    plt.show()
    plt.close("all")   # the next figure always starts on a new canvas


def label_value_text(label_text, value, size_pt=9.5, color_="#666666"):
    # A "label: value" text element, with a bold label and a regular value.
    from matplotlib.offsetbox import HPacker, TextArea
    parts = [TextArea(value, textprops=dict(fontsize=size_pt, color=color_))]
    if label_text:
        parts.insert(0, TextArea(label_text, textprops=dict(fontsize=size_pt, color=color_,
                                                          fontweight="bold")))
    return HPacker(children=parts, align="baseline", pad=0, sep=4)


def spread_line(axis_, elements, y, x0=0.0, x1=1.0, space_below=6):
    # Places the elements on one line below the plot, between x0 and x1 (axis fraction),
    # with equal space between them and half that space at the margins.
    # y is the top of the line; returns the top of the next one (space_below in points).
    from matplotlib.offsetbox import AnnotationBbox
    fig = axis_.figure
    boxes = [AnnotationBbox(e, (x0, y), xycoords="axes fraction", box_alignment=(0, 1),
                             frameon=False, pad=0) for e in elements]
    for box in boxes:
        axis_.add_artist(box)
    fig.canvas.draw()
    area = axis_.get_window_extent()
    widths_ = [box.get_window_extent().width / area.width for box in boxes]
    line_height = max(box.get_window_extent().height for box in boxes) / area.height
    gap = (x1 - x0 - sum(widths_)) / len(boxes)
    x = x0 + gap / 2
    for box, width_ in zip(boxes, widths_):
        box.xy = box.xybox = (x, y)
        x += width_ + gap
    return y - line_height - space_below * fig.dpi / 72 / area.height


# %% Introduction
# Dataset preparation and validation, descriptive statistics, correlations and split
# into training, validation and test.


# %% Dataset preparation and validation: reading the file
import time
import numpy as np
import pandas as pd
import matplotlib.colors
import matplotlib.pyplot as plt


df = pd.read_csv(DATA_PATH)


# %% Dimensions, missing values and duplicated rows
def validate_data(df):
    print("Shape:", df.shape, "\n")
    print("Missing values:", df.isna().sum(), "\n")
    print("Duplicated values:", df.duplicated().sum())

validate_data(df)


# %% Duplicated rows, sorted so that they sit side by side
duplicated_rows = df[df.duplicated(keep=False)]
print(duplicated_rows.sort_values(list(df.columns)))


# %% Rows with equal AT, V, AP and RH and different PE
x_columns = ["AT", "V", "AP", "RH"]

repeated_x_only = df.duplicated(subset=x_columns, keep=False).sum()
repeated_all = df.duplicated(keep=False).sum()

print("Rows repeated only in AT, V, AP, RH:", repeated_x_only)
print("Rows repeated in all 5 columns:     ", repeated_all)

result = repeated_x_only - repeated_all

if result > 0:
    print(f"There are {result} rows with equal AT, V, AP and RH but different PE.")
else:
    print("\n There are no rows with equal AT, V, AP and RH and different PE.")


# %% Analysis of the descriptive statistics
exploratory = df.describe().T
exploratory["range"] = exploratory["max"] - exploratory["min"]
exploratory["kurtosis"] = df.kurt()   # excess kurtosis (Fisher): 0 for the normal

exploratory = exploratory.round(4)

print(exploratory)

# %% Boxplots of the variables, with the distribution behind
# One boxplot per variable, with the descriptive statistics below the plot.
# Whiskers follow Tukey's rule (1.5·IQR); points beyond them are the outliers.
# The background of each boxplot shows the distribution, instead of histograms.
VARIABLE_COLORS = {"AT": "#e09b00",   # yellow
                   "V": "#e4572e",    # reddish orange
                   "AP": "#9467bd",   # medium purple
                   "RH": "#257de0",   # blue
                   "PE": "#008a17"}   # green
UNITS = {"AT": "°C", "V": "cm Hg", "AP": "mbar", "RH": "%", "PE": "MW"}
VARIABLE_NAMES = {"AT": "Ambient temperature", "V": "Exhaust vacuum",
                   "AP": "Ambient pressure", "RH": "Relative humidity",
                   "PE": "Net electrical energy output"}

# Common theme of line, surface and scatter plots (see docs/plot_theme.md).
SERIES_COLORS = ["#257de0", "#e4572e", "#008a17", "#9467bd", "#e09b00", "#666666"]
ALGORITHM_COLORS = {"GD": "#257de0", "Mini-batch": "#008a17", "SGD": "#e4572e"}


def apply_theme(axis_, title=None, x_label=None, y_label=None, grid_="both", legend_=True,
                 legend_loc="best", legend_columns=None):
    # Centred bold title, gray axes and supporting text, no top and right spines, light
    # grid behind the data and legend without a box.
    # With the legend below, legend_columns fixes the number of columns (default: up to 3).
    if title:
        axis_.set_title(title, loc="center", fontsize=13.8, color="#191919",
                       fontweight="bold", pad=12)
    if x_label:
        axis_.set_xlabel(x_label, color="#666666", fontsize=10)
    if y_label:
        axis_.set_ylabel(y_label, color="#666666", fontsize=10)
    for side in ("top", "right"):
        axis_.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        axis_.spines[side].set_color("#666666")
    axis_.tick_params(colors="#666666", labelsize=9.5, which="both")
    if grid_:
        axis_.grid(True, which="major", color="#e6e6e6", linewidth=0.8)
        if grid_ == "both":
            axis_.grid(True, which="minor", color="#f2f2f2", linewidth=0.5)
    axis_.set_axisbelow(True)
    entries = axis_.get_legend_handles_labels()[0]
    if legend_ and entries:
        if legend_loc == "below":
            # Below the plot, centred, so that it does not cover the curves.
            if legend_columns is None:
                legend_columns = min(len(entries), 3)
            axis_.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=legend_columns,
                        frameon=False, fontsize=9.5, labelcolor="#666666", columnspacing=1.5)
        else:
            axis_.legend(loc=legend_loc, frameon=False, fontsize=9.5, labelcolor="#666666")


def light_tint(color_, mix=0.6, alpha=0.25):
    # Light tint of a colour (mixed with white), used behind the distributions.
    rgb = np.array(matplotlib.colors.to_rgb(color_))
    return tuple(rgb + (1 - rgb) * mix) + (alpha,)


def kde_density(values_, grid_):
    # Probability density (Gaussian KDE, Silverman bandwidth), with area 1.
    values_ = np.asarray(values_, dtype=float)
    h = 1.06 * values_.std() * len(values_) ** (-1 / 5)
    kernels = np.exp(-0.5 * ((grid_[:, None] - values_[None, :]) / h) ** 2)
    return kernels.sum(axis=1) / (len(values_) * h * np.sqrt(2 * np.pi))


def kurtosis_type(k, tolerance=0.25):
    # Excess kurtosis: close to 0 is mesokurtic (like the normal).
    if k < -tolerance:
        return "platykurtic"
    if k > tolerance:
        return "leptokurtic"
    return "mesokurtic"


def boxplot_with_distribution(values_c, color_, title, x_label, stats_c, file_name):
    # x_label: variable name and short unit, e.g. "Relative humidity (%)".
    # Horizontal boxplot with the distribution (KDE) behind and the descriptive statistics
    # below. stats_c has mean, std, range, kurtosis, min, 25%, 50%, 75%, max and count.
    values_c = np.asarray(values_c, dtype=float)
    iqr = stats_c["75%"] - stats_c["25%"]
    n_outliers = int(((values_c < stats_c["25%"] - 1.5 * iqr) | (values_c > stats_c["75%"] + 1.5 * iqr)).sum())

    fig, axis_ = plt.subplots(figsize=(9, 3.4))
    # Distribution behind, in gray: density estimated with a Gaussian kernel (KDE),
    # done in NumPy, with the bandwidth of Silverman's rule.
    width_ = 1.06 * values_c.std() * len(values_c) ** (-1 / 5)
    grid_ = np.linspace(values_c.min(), values_c.max(), 300)
    density = np.exp(-0.5 * ((grid_[:, None] - values_c[None, :]) / width_) ** 2).sum(axis=1)
    density = 0.75 * density / density.max()          # maximum height of the curve
    # Upwards only, from the base of the plot (not mirrored).
    # Filled with a light tint of the variable colour (mixed with white) at alpha 0.25,
    # with a gray outline.
    light_color = light_tint(color_)
    axis_.fill_between(grid_, 0.6, 0.6 + density, color=light_color, linewidth=0, zorder=0)
    axis_.plot(grid_, 0.6 + density, color="#999999", alpha=0.75, linewidth=1.2, zorder=1)
    axis_.boxplot([values_c], vert=False, widths=0.5, whis=1.5, patch_artist=True, zorder=2,
                 boxprops=dict(facecolor=color_ + "33", edgecolor=color_, linewidth=1.5),
                 medianprops=dict(color=color_, linewidth=2.5),
                 whiskerprops=dict(color=color_, linewidth=1.5),
                 capprops=dict(color=color_, linewidth=1.5),
                 flierprops=dict(marker="o", markersize=5, markerfacecolor="none",
                                 markeredgecolor=color_, alpha=0.7))
    axis_.scatter([stats_c["mean"]], [1], marker="D", s=45, color="#191919",
                 edgecolor="white", linewidth=1.5, zorder=3)
    # Legend for mean, median, outliers and distribution: below the plot, on the outliers line, at the right.
    axis_.legend(handles=[
        plt.Line2D([], [], marker="D", linestyle="none", markersize=7,
                   color="#191919", markeredgecolor="white", label="mean"),
        plt.Line2D([], [], marker="|", linestyle="none", markersize=11, markeredgewidth=2.5,
                   color=color_, label="median"),
        plt.Line2D([], [], marker="o", linestyle="none", markersize=6,
                   markerfacecolor="none", markeredgecolor=color_, label="outlier"),
        plt.Rectangle((0, 0), 1, 1, facecolor=light_color, edgecolor="#999999", label="distribution")],
        loc="upper right", bbox_to_anchor=(1, -0.445), ncol=4, frameon=False,
        fontsize=9.5, labelcolor="#666666", handletextpad=0.4, columnspacing=1.2,
        borderaxespad=0, borderpad=0)

    axis_.set_title(title, loc="center", fontsize=13,
                   color="#191919", fontweight="bold", pad=10)
    axis_.set_yticks([])
    axis_.set_ylim(0.6, 1.4)
    for side in ("top", "right", "left"):
        axis_.spines[side].set_visible(False)
    axis_.spines["bottom"].set_color("#666666")
    axis_.tick_params(colors="#666666", labelsize=10)
    axis_.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    axis_.set_axisbelow(True)
    axis_.set_xlabel(x_label, color="#666666", fontsize=10)
    # Statistics below the axis label: bold label, regular value.
    rows_ = [
        [("mean:", f"{stats_c['mean']:.2f}"), ("std. dev.:", f"{stats_c['std']:.2f}"),
         ("range:", f"{stats_c['range']:.2f}"),
         ("kurtosis:", f"{stats_c['kurtosis']:.2f} ({kurtosis_type(stats_c['kurtosis'])})")],
        [("min:", f"{stats_c['min']:.2f}"), ("Q1:", f"{stats_c['25%']:.2f}"),
         ("median:", f"{stats_c['50%']:.2f}"), ("Q3:", f"{stats_c['75%']:.2f}"),
         ("max:", f"{stats_c['max']:.2f}")],
        [("outliers (1.5·IQR rule):", f"{n_outliers}"), ("N:", f"{int(stats_c['count'])}")],
    ]
    # Each line spans the width of the plot, with equal space between elements and half
    # a space at the margins; the last one uses only the space left of the legend.
    fig.canvas.draw()
    area = axis_.get_window_extent()
    legend_limit = (axis_.get_legend().get_window_extent().x0 - area.x0) / area.width
    for k, pairs in enumerate(rows_):
        spread_line(axis_, [label_value_text(label_text, value) for label_text, value in pairs],
                          -0.24 - 0.1 * k, x1=legend_limit - 0.02 if k == len(rows_) - 1 else 1.0)
    save_and_show(file_name)


for c in ["AT", "V", "AP", "RH", "PE"]:
    boxplot_with_distribution(df[c].to_numpy(), VARIABLE_COLORS[c], f"{c} - {VARIABLE_NAMES[c]}",
                             f"{VARIABLE_NAMES[c]} ({UNITS[c]})", exploratory.loc[c], f"boxplots/01_boxplot_{c.lower()}")


# %% Correlations: Pearson correlation matrix (F01)
corr_matrix = df.corr()
print(corr_matrix.round(4))


# %% Correlation with PE, ordered by absolute value
corr_pe = corr_matrix["PE"].drop("PE")
corr_pe = corr_pe.sort_values(key=abs, ascending=False)
print(corr_pe.round(4))


# %% Classification of the correlations with PE (strong, moderate or weak)
classification = []

for value in corr_pe:
    if abs(value) >= 0.7:
        strength = "strong"
    elif abs(value) >= 0.3:
        strength = "moderate"
    else:
        strength = "weak"

    if value > 0:
        direction = "positive"
    else:
        direction = "negative"

    classification.append(f"{strength} {direction}")

corr_table = pd.DataFrame({"correlation with PE": corr_pe.round(4),
                            "classification": classification})
print(corr_table)


# %% Heat map of the correlation matrix
# The matrix is symmetric and the diagonal is always 1, so only the lower triangle is
# shown, without the diagonal: rows go from V to PE and columns from AT to RH.
from matplotlib.offsetbox import TextArea
from mpl_toolkits.axes_grid1 import make_axes_locatable

# Colour scale from −1 to +1, going through yellow at 0.
CORRELATION_COLORS = ["#f52b2b",   # -1: red
                    "#fffa96",   #  0: light yellow
                    "#008a17"]   # +1: green
correlation_map = matplotlib.colors.LinearSegmentedColormap.from_list("correlation", CORRELATION_COLORS)

corr_names = list(corr_matrix.columns)
row_names = corr_names[1:]      # without AT: its row would only hold the diagonal
column_names = corr_names[:-1]    # without PE: its column would only hold the diagonal
corr_values = corr_matrix.loc[row_names, column_names].to_numpy()
# In the remaining grid, the cells above the diagonal repeat pairs already below.
above_diagonal = np.triu(np.ones(corr_values.shape, dtype=bool), k=1)
corr_triangle = np.ma.masked_array(corr_values, mask=above_diagonal)

fig, axis_ = plt.subplots(figsize=(6.5, 5.8))
cells = axis_.pcolormesh(corr_triangle, cmap=correlation_map, vmin=-1, vmax=1,
                          edgecolors="white", linewidth=2)   # white lines between cells
for row in range(len(row_names)):
    for col in range(row + 1):
        axis_.text(col + 0.5, row + 0.5, f"{corr_values[row, col]:.3f}",
                  ha="center", va="center", fontsize=11, color="#191919")

apply_theme(axis_, "Correlation matrix", grid_=False, legend_=False)
axis_.set_xticks(np.arange(len(column_names)) + 0.5, column_names)
axis_.set_yticks(np.arange(len(row_names)) + 0.5, row_names)
axis_.invert_yaxis()                # V on the first row, PE on the last
axis_.set_aspect("equal")
axis_.tick_params(length=0, labelsize=10)
for side in axis_.spines.values():
    side.set_visible(False)

# Colour bar on the right, as tall as the matrix.
bar_axis = make_axes_locatable(axis_).append_axes("right", size="5%", pad=0.25)
bar = fig.colorbar(cells, cax=bar_axis, ticks=[-1, -0.5, 0, 0.5, 1])
bar.set_label("Correlation", color="#666666")
bar.ax.tick_params(colors="#666666", labelsize=9)
bar.outline.set_edgecolor("#e6e6e6")

corr_note = TextArea("Only the pairs below the diagonal: the matrix is symmetric and the diagonal is 1.",
                     textprops=dict(fontsize=9, color="#666666", style="italic", alpha=0.5))
spread_line(axis_, [corr_note], -0.08)
save_and_show("heatmaps/02_correlation_matrix")


# %% Scatter of PE against each explanatory variable, with the 95% prediction band (F02)
# One figure per variable, with the least squares line. Points use the colour of the
# variable (VARIABLE_COLORS).
from matplotlib.offsetbox import DrawingArea, HPacker, TextArea

for c in ["AT", "V", "AP", "RH"]:
    color_ = VARIABLE_COLORS[c]
    x = df[c].to_numpy()
    y = df["PE"].to_numpy()
    r = corr_matrix.loc[c, "PE"]
    slope, intercept = np.polyfit(x, y, 1)
    grid_x = np.linspace(x.min(), x.max(), 200)

    # 95% prediction band: where a new PE observation is expected for each x,
    # ŷ ± t·s·√(1 + 1/n + (x − x̄)² / Sxx). With n = 9568, t ≈ 1.96.
    # (The confidence band of the line, without the "1 +", would be only ±0.3 to ±1 MW and invisible.)
    n = len(x)
    s_res = np.sqrt(np.sum((y - (slope * x + intercept)) ** 2) / (n - 2))
    Sxx = np.sum((x - x.mean()) ** 2)
    half_band = 1.96 * s_res * np.sqrt(1 + 1 / n + (grid_x - x.mean()) ** 2 / Sxx)
    line = slope * grid_x + intercept

    fig, axis_ = plt.subplots(figsize=(9, 5.5))
    axis_.scatter(x, y, s=6, color=color_, alpha=0.25, linewidths=0, zorder=2)
    axis_.fill_between(grid_x, line - half_band, line + half_band, color="black",
                      alpha=0.10, linewidth=0, zorder=1)
    axis_.plot(grid_x, line, color=VARIABLE_COLORS["PE"], linewidth=2, zorder=3)   # line in the PE colour

    axis_.set_title(f"Correlation of PE - {VARIABLE_NAMES['PE']}\nand {c} - {VARIABLE_NAMES[c]}",
                   loc="center", fontsize=13.8, color="#191919", fontweight="bold", pad=18)
    for side in ("top", "right"):
        axis_.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        axis_.spines[side].set_color("#666666")
    axis_.tick_params(colors="#666666", labelsize=10)
    axis_.grid(color="#e6e6e6", linewidth=0.8)
    axis_.set_axisbelow(True)
    axis_.set_xlabel(f"{c} ({UNITS[c]})", color="#666666", fontsize=10)
    axis_.set_ylabel("PE (MW)", color="#666666", fontsize=10)

    # Below the plot, centred: correlation with PE, r² and classification
    # (bold label, regular value) and, on the next line, the legend of the line.
    strength = "strong" if abs(r) >= 0.7 else ("moderate" if abs(r) >= 0.3 else "weak")
    direction = "positive" if r > 0 else "negative"
    data_line = [label_value_text(label_text, value, size_pt=10)
                   for label_text, value in [("correlation with PE:", f"{r:.3f}"), ("r²:", f"{r ** 2:.3f}"),
                                         ("classification:", f"{strength} {direction}")]]
    stroke = DrawingArea(26, 10)
    stroke.add_artist(plt.Line2D([0, 26], [5, 5], color=VARIABLE_COLORS["PE"], linewidth=2))
    band = DrawingArea(26, 10)
    band.add_artist(plt.Rectangle((0, 0), 26, 10, facecolor="black", alpha=0.10, linewidth=0))
    legend_line = [HPacker(children=[stroke, TextArea("least squares line",
                                                       textprops=dict(fontsize=10, color="#666666"))],
                             align="center", pad=0, sep=6),
                     HPacker(children=[band, TextArea(f"95% prediction band (± {1.96 * s_res * np.sqrt(1 + 1 / n):.1f} MW)",
                                                       textprops=dict(fontsize=10, color="#666666"))],
                             align="center", pad=0, sep=6)]
    mw_note = TextArea("MW: megawatt, the unit of PE (net hourly electrical energy output)",
                       textprops=dict(fontsize=9, color="#666666", style="italic", alpha=0.5))
    # On each line, equal space between elements and half a space at the margins.
    y_line = -0.14
    for elements in (data_line, legend_line, [mw_note]):
        y_line = spread_line(axis_, elements, y_line, space_below=8)
    save_and_show(f"scatter_plots/03_correlation_pe_{c.lower()}")


# %% Dataset split: 70% training, 15% validation and 15% test (F03)
def split_sizes(df):
    n = len(df)
    n_train = round(0.70 * n)
    n_valid = round(0.15 * n)
    n_test = n - n_train - n_valid

    assert n_train + n_valid + n_test == n

    print(f"Size n = {n}")
    print(f"Training size = {n_train}")
    print(f"Validation size = {n_valid}")
    print(f"Test size = {n_test}")

    return n, n_train, n_valid, n_test

n, n_train, n_valid, n_test = split_sizes(df)


# %% Random permutation of the rows (seed 42)
rng = np.random.default_rng(42)

index_ = rng.permutation(n)

idx_train = index_[:n_train]
idx_valid = index_[n_train:n_train + n_valid]
idx_test = index_[n_train + n_valid:]

print(len(idx_train), len(idx_valid), len(idx_test))


# %% Training, validation and test sets
x_columns = ["AT", "V", "AP", "RH"]
y_column = "PE"

X_train = df.iloc[idx_train][x_columns]
y_train = df.iloc[idx_train][y_column]

X_valid = df.iloc[idx_valid][x_columns]
y_valid = df.iloc[idx_valid][y_column]

X_test = df.iloc[idx_test][x_columns]
y_test = df.iloc[idx_test][y_column]

print(X_train.shape, y_train.shape)
print(X_valid.shape, y_valid.shape)
print(X_test.shape, y_test.shape)


# %% Check: the three sets share no rows
train_ = set(idx_train)
valid_ = set(idx_valid)
test_ = set(idx_test)

print("Training ∩ validation:", len(train_ & valid_))
print("Training ∩ test:      ", len(train_ & test_))
print("Validation ∩ test:    ", len(valid_ & test_))
print("Total number of distinct rows:", len(train_ | valid_ | test_))


# %% Combined boxplots of the 5 variables in each set
# Combined boxplot of the 5 variables in each set (training, validation and test).
# The variables have very different scales (AP ≈ 1013 mbar, AT ≈ 20 °C), so they are
# standardised with the training μ and σ: z = (x − μ_train) / σ_train. They all fit on
# the same axis and the three plots share the scale, which makes them comparable.
variables = ["AT", "V", "AP", "RH", "PE"]
dados_treino = df.iloc[idx_train][variables]
mu_z = dados_treino.mean()
sigma_z = dados_treino.std(ddof=0)
sets_ = [("train", "Training", idx_train), ("validation", "Validation", idx_valid),
             ("test", "Test", idx_test)]
z_all = (df[variables] - mu_z) / sigma_z
y_limit = (np.floor(z_all.min().min()) - 0.5, np.ceil(z_all.max().max()) + 0.5)

for number, (key_, name, indices) in enumerate(sets_):
    data_ = df.iloc[indices][variables]
    z = (data_ - mu_z) / sigma_z

    fig, axis_ = plt.subplots(figsize=(10, 5.2))
    for k, c in enumerate(variables):
        color_ = VARIABLE_COLORS[c]
        # Violin behind the box: density mirrored around the position of the variable,
        # in a light tint of its colour.
        z_values = z[c].to_numpy()
        grid_z = np.linspace(z_values.min(), z_values.max(), 200)
        density = kde_density(z_values, grid_z)
        density = 0.42 * density / density.max()
        axis_.fill_betweenx(grid_z, k - density, k + density,
                           color=light_tint(color_), linewidth=0, zorder=0)
        axis_.plot(k - density, grid_z, color="#999999", alpha=0.75, linewidth=1, zorder=1)
        axis_.plot(k + density, grid_z, color="#999999", alpha=0.75, linewidth=1, zorder=1)
        axis_.boxplot([z[c]], positions=[k], widths=0.3, whis=1.5, patch_artist=True, zorder=2,
                     boxprops=dict(facecolor=color_ + "33", edgecolor=color_, linewidth=1.5),
                     medianprops=dict(color=color_, linewidth=2.5),
                     whiskerprops=dict(color=color_, linewidth=1.5),
                     capprops=dict(color=color_, linewidth=1.5),
                     flierprops=dict(marker="o", markersize=4, markerfacecolor="none",
                                     markeredgecolor=color_, alpha=0.6))
        axis_.scatter([k], [z[c].mean()], marker="D", s=40, color="#191919",
                     edgecolor="white", linewidth=1.5, zorder=3)

    axis_.set_xticks(range(len(variables)),
                    [f"{c}\n{VARIABLE_NAMES[c]}" if c != "PE" else "PE\nEnergy output"
                     for c in variables], fontsize=9, color="#191919")
    axis_.axhline(0, color="#999999", linewidth=1, linestyle="--", zorder=0)
    axis_.set_xlim(-0.5, len(variables) - 0.5)   # half a space at the margins, one space between variables
    axis_.set_ylim(y_limit)
    axis_.set_ylabel("standardised value z (training μ and σ)", color="#666666", fontsize=10)
    for side in ("top", "right"):
        axis_.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        axis_.spines[side].set_color("#666666")
    axis_.tick_params(axis="y", colors="#666666", labelsize=9)
    axis_.tick_params(axis="x", length=0)
    axis_.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    axis_.set_axisbelow(True)
    axis_.set_title(f"Combined boxplot of the {name.lower()} set", loc="center",
                   fontsize=13.8, color="#191919", fontweight="bold", pad=14)

    # Below: size, proportion and, for each variable, mean and standard deviation in
    # the original unit (bold label, regular value).
    rows_ = [[("size:", f"{len(indices)} observations"),
               ("proportion:", f"{len(indices) / n:.0%} of {n}"),
               ("variables:", "5")]]
    for c in variables:
        rows_.append([(f"{c}:", f"mean {data_[c].mean():.2f} {UNITS[c]}"),
                       ("", f"median {data_[c].median():.2f}"),
                       ("", f"std. dev. {data_[c].std(ddof=0):.2f}"),
                       ("", f"min {data_[c].min():.2f}"), ("", f"max {data_[c].max():.2f}")])
    # On each line, equal space between elements and half a space at the margins.
    legend_ = [label_value_text("", t, size_pt=9) for t in
               ("◆ mean", "━ median", "○ outlier", "violin: distribution",
                "- - -  training mean (z = 0)")]
    y_line = -0.2
    for elements in [[label_value_text(label_text, value) for label_text, value in pairs]
                      for pairs in rows_] + [legend_]:
        y_line = spread_line(axis_, elements, y_line)
    save_and_show(f"boxplots/04_combined_boxplot_{number + 1}_{key_}")


# %% Standardisation and matrix X̃
# Mean and standard deviation come from the training set only and are applied to all
# three sets, so validation and test do not influence the model. X̃ adds a column of 1s.


# %% Mean and standard deviation of each variable in the training set
mu_train = X_train.mean()
print(mu_train, "\n")


sigma_train = X_train.std(ddof=0)
print(sigma_train)


# %% Standardised training set
X_train_std = (X_train - mu_train) / sigma_train
print(X_train_std.round(4))


# %% Validation and test standardised with the training mean and standard deviation
X_valid_std = (X_valid - mu_train) / sigma_train
X_test_std = (X_test - mu_train) / sigma_train


print("Training means:")
print(X_train_std.mean().round(4))
print("Training standard deviations:")
print(X_train_std.std(ddof=0).round(4), "\n")

print("Validation means:")
print(X_valid_std.mean().round(4))
print("Test means:")
print(X_test_std.mean().round(4))


# %% Matrix X̃: column of 1s followed by the variables, raw and standardised
def add_ones(X):
    n_rows = len(X)
    ones_column = np.ones((n_rows, 1))
    X_np = X.to_numpy()
    return np.hstack([ones_column, X_np])


Xtil_train_raw = add_ones(X_train)
Xtil_valid_raw = add_ones(X_valid)
Xtil_test_raw = add_ones(X_test)

Xtil_train_std = add_ones(X_train_std)
Xtil_valid_std = add_ones(X_valid_std)
Xtil_test_std = add_ones(X_test_std)


# %% Dimensions of the X̃ matrices and first rows of the standardised training set
print(Xtil_train_raw.shape, Xtil_valid_raw.shape, Xtil_test_raw.shape)
print(Xtil_train_std.shape, Xtil_valid_std.shape, Xtil_test_std.shape)

print("\n", Xtil_train_std[:3].round(4))


# %% Vectors y of the three sets, in NumPy
y_train_np = y_train.to_numpy()
y_valid_np = y_valid.to_numpy()
y_test_np = y_test.to_numpy()

print(y_train_np.shape, y_valid_np.shape, y_test_np.shape)
print(y_train_np[:3])


# %% Theoretical background
# This part of the README has no code: it derives the gradient and Hessian of J and shows
# that J is strictly convex. The proofs are in docs/theory_derivation.md.


# %% Reference solution θ*
# θ* is the exact minimum of J on the training set, computed by QR, without forming or
# inverting X̃ᵀX̃ (F16 to F18), and confirmed with lstsq. Used to measure ‖θ − θ*‖.


# %% Solving by QR: X̃ = QR
Q, R = np.linalg.qr(Xtil_train_std)

print(Q.shape, R.shape)
print(R.round(4))


# %% Checking the QR decomposition
decomp_qr = Q @ R

if np.array_equal(decomp_qr, Xtil_train_std):
    print("With array equal the matrices are equal \n")
else:
    print("With array equal the matrices are not equal \n")

if np.allclose(decomp_qr, Xtil_train_std):   # equal up to a small tolerance
    print("With all close the matrices are equal \n")
else:
    print("With all close the matrices are not equal \n")


difference = decomp_qr - Xtil_train_std
abs_error = np.abs(difference)
max_error = np.max(abs_error)
print("Largest error between Q@R and X̃:", max_error)


# %% Right-hand side of Rθ = Qᵀy
Qt_y = Q.T @ y_train_np
print(Qt_y.shape)
print(Qt_y.round(4))


# %% Computing θ*: solving the triangular system Rθ = Qᵀy
theta_ref_std = np.linalg.solve(R, Qt_y)
print(theta_ref_std.round(4))


# %% Checking θ* with lstsq
# lstsq solves least squares by another method (SVD); if it gives the same θ* as QR,
# the reference is confirmed.
lstsq_result = np.linalg.lstsq(Xtil_train_std, y_train_np, rcond=None)

theta_lstsq = lstsq_result[0]          # the solution θ
residual_sum = lstsq_result[1]        # sum of squared residuals
rank = lstsq_result[2]                # number of independent columns
singular_values = lstsq_result[3]   # singular values of X̃

print("θ* with lstsq:", theta_lstsq.round(4), "\n")
print("Rank of X̃:", rank)
print("Equal to the θ* from QR?", np.allclose(theta_ref_std, theta_lstsq))


# %% Checking QR and θ*: QᵀQ = I, triangular R and zero gradient at θ*
print("QᵀQ = I?           ", np.allclose(Q.T @ Q, np.eye(5)))
print("R upper triang.?   ", np.allclose(R, np.triu(R)))
print("QR = X̃?            ", np.allclose(Q @ R, Xtil_train_std), "\n")

# Gradient at θ* (should be practically zero)
N = len(y_train_np)
residuals = Xtil_train_std @ theta_ref_std - y_train_np
gradient = Xtil_train_std.T @ residuals / N

print("Gradient at θ*:", gradient)


# %% Reference solution with the raw data (no standardisation)
# --- QR decomposition ---
Q_raw, R_raw = np.linalg.qr(Xtil_train_raw)
print(Q_raw.shape, R_raw.shape)
print(R_raw.round(4), "\n")

# --- Check Q·R = X̃ and the size of the error ---
decomp_qr_raw = Q_raw @ R_raw
max_error_raw = np.max(np.abs(decomp_qr_raw - Xtil_train_raw))

print("QᵀQ = I?           ", np.allclose(Q_raw.T @ Q_raw, np.eye(5)))
print("R upper triang.?   ", np.allclose(R_raw, np.triu(R_raw)))
print("QR = X̃?            ", np.allclose(decomp_qr_raw, Xtil_train_raw))
print("Largest error between Q@R and raw X̃:", max_error_raw, "\n")

# --- Right-hand side and solution of Rθ = Qᵀy ---
Qt_y_raw = Q_raw.T @ y_train_np
theta_ref_raw = np.linalg.solve(R_raw, Qt_y_raw)
print("raw θ* (QR):     ", theta_ref_raw.round(4))

# --- Confirm with lstsq ---
# lstsq solves least squares by another method (SVD); if it gives the same θ* as QR,
# the reference is confirmed.
lstsq_result_raw = np.linalg.lstsq(Xtil_train_raw, y_train_np, rcond=None)

theta_lstsq_raw = lstsq_result_raw[0]          # the solution θ
residual_sum_raw = lstsq_result_raw[1]        # sum of squared residuals
rank_raw = lstsq_result_raw[2]                 # number of independent columns
singular_values_raw = lstsq_result_raw[3]   # singular values of X̃

print("raw θ* (lstsq):  ", theta_lstsq_raw.round(4))
print("Rank of raw X̃:", rank_raw)
print("Equal to the θ* from QR?", np.allclose(theta_ref_raw, theta_lstsq_raw), "\n")

# --- Gradient at θ* (should be practically zero) ---
residuals_raw = Xtil_train_raw @ theta_ref_raw - y_train_np
gradient_raw = Xtil_train_raw.T @ residuals_raw / N
print("Gradient at θ*:", gradient_raw)


# %% Eigenvalues of the Hessian H = X̃ᵀX̃ / N (F12)
H_std = Xtil_train_std.T @ Xtil_train_std / N
H_raw = Xtil_train_raw.T @ Xtil_train_raw / N

eigenvalues_std = np.linalg.eigvalsh(H_std)
eigenvalues_raw = np.linalg.eigvalsh(H_raw)

print("Standardised:", eigenvalues_std)
print("\nRaw:         ", eigenvalues_raw)


# %% Condition number κ = λmax / λmin (F21)
# eigvalsh sorts the eigenvalues from smallest to largest: [0] = λmin, [-1] = λmax.
kappa_std = eigenvalues_std[-1] / eigenvalues_std[0]
kappa_raw = eigenvalues_raw[-1] / eigenvalues_raw[0]

print(f"standardised κ: {kappa_std:.2f}")
print(f"raw κ:          {kappa_raw:.3e}")


# %% Visualising J in ℝ³: surfaces and level curves, without and with standardisation
from mpl_toolkits.mplot3d import Axes3D  # enables Matplotlib 3D plots


def cost_J(theta, Xtil, y):
    # J(θ) = ‖X̃θ − y‖² / (2N) (F07)
    residuals = Xtil @ theta - y
    return np.sum(residuals ** 2) / (2 * len(y))


def cut_J(Xtil, y, theta_ref, width_b, width_ap, n_points=60):
    # Grid of values of b and w_AP around θ*
    values_b = np.linspace(theta_ref[0] - width_b, theta_ref[0] + width_b, n_points)
    values_ap = np.linspace(theta_ref[3] - width_ap, theta_ref[3] + width_ap, n_points)
    B, AP = np.meshgrid(values_b, values_ap)

    # Compute J at each point, with w_AT, w_V and w_RH fixed at θ*
    Z = np.zeros_like(B)
    for i in range(n_points):
        for j in range(n_points):
            theta = theta_ref.copy()
            theta[0] = B[i, j]   # b
            theta[3] = AP[i, j]  # w_AP
            Z[i, j] = cost_J(theta, Xtil, y)

    return B, AP, Z


versions = [
    ("Without standardisation", "unstandardised", Xtil_train_raw, theta_ref_raw, 300, 0.3),
    ("With standardisation", "standardised", Xtil_train_std, theta_ref_std, 20, 20),
]

# Four plots: surface and level curves, without and with standardisation.
for title, key_, Xtil, theta_ref, width_b, width_ap in versions:
    B, AP, Z = cut_J(Xtil, y_train_np, theta_ref, width_b, width_ap)

    # Surface in ℝ³
    fig = plt.figure(figsize=(7, 6))
    ax3d = fig.add_subplot(projection="3d")
    ax3d.plot_surface(B, AP, Z, cmap="viridis", linewidth=0, antialiased=True)
    ax3d.set_title(f"Surface of J {title.lower()}", fontsize=13.8, color="#191919",
                   fontweight="bold")
    ax3d.set_xlabel("b", color="#666666", fontsize=10)
    ax3d.set_ylabel("w_AP", color="#666666", fontsize=10)
    ax3d.set_zlabel("J", color="#666666", fontsize=10)
    ax3d.tick_params(colors="#666666", labelsize=8.5)
    for axis_3d in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
        axis_3d.pane.set_facecolor("#ffffff")
        axis_3d.pane.set_edgecolor("#e6e6e6")
        axis_3d._axinfo["grid"]["color"] = "#e6e6e6"
    save_and_show(f"surfaces/05_surface_{key_}")

    # Level curves (the same surface seen from above)
    fig, ax2d = plt.subplots(figsize=(7, 5.6))
    curves = ax2d.contour(B, AP, Z, levels=20, cmap="viridis", linewidths=1.1)
    ax2d.scatter([theta_ref[0]], [theta_ref[3]], marker="*", s=220, color="#191919",
                 edgecolor="white", linewidth=1, zorder=3, label="θ*")
    apply_theme(ax2d, f"Level curves of J {title.lower()}", "b", "w_AP", grid_=False)
    bar = fig.colorbar(curves, ax=ax2d)
    bar.set_label("J", color="#666666")
    bar.ax.tick_params(colors="#666666", labelsize=9)
    bar.outline.set_edgecolor("#e6e6e6")
    plt.tight_layout()
    save_and_show(f"surfaces/05_level_curves_{key_}")


# %% Implementation of GD, SGD and mini-batch
# A single training function covers the three variants, and the batch size B decides
# which one runs: B = N gives GD, 1 < B < N mini-batch and B = 1 SGD. Simple versions
# are tested first; the final function, with stopping criteria, logs and rate decay, is
# train_mixed_gd_with_criteria.


# %% Gradient of J (F11), at the minimum θ* and at the starting point θ = 0
def gradient_J(theta, Xtil, y):
    N = len(y)                        # number of rows received (all, or only those of a mini-batch)
    residuals = Xtil @ theta - y       # r = X̃θ − y
    return Xtil.T @ residuals / N      # ∇J = X̃ᵀr / N

print("Bottom of the valley", gradient_J(theta_ref_std, Xtil_train_std, y_train_np), "\n")
print("Starting Point", gradient_J(np.zeros(5), Xtil_train_std, y_train_np))


# %% Cuts of J at the starting point θ = 0
# One parameter is moved at a time, with the others fixed at 0.
names_ = ["b", "w_AT", "w_V", "w_AP", "w_RH"]
theta0 = np.zeros(5)
J0 = cost_J(theta0, Xtil_train_std, y_train_np)
grad0 = gradient_J(theta0, Xtil_train_std, y_train_np)
H_diag = np.diag(H_std)                        # curvature of each cut (= 1 on standardised data)

for k in range(5):
    # One plot per parameter
    fig, axis_ = plt.subplots(figsize=(6, 4.5))
    t_min = -grad0[k] / H_diag[k]                # minimum of this cut
    width_ = max(abs(t_min) * 1.3, 30)
    # The interval extends mostly towards the side of the minimum of the cut.
    if t_min > 0:
        t_values = np.linspace(-width_ * 0.15, width_, 200)
    else:
        t_values = np.linspace(-width_, width_ * 0.15, 200)

    delta_J = []
    for t in t_values:
        theta = theta0.copy()
        theta[k] = t                             # only parameter k changes
        delta_J.append(cost_J(theta, Xtil_train_std, y_train_np) - J0)

    axis_.plot(t_values, delta_J, color=SERIES_COLORS[0], linewidth=2, label="ΔJ")
    axis_.plot(t_values, grad0[k] * t_values, "--", color=SERIES_COLORS[1], linewidth=1.5,
              label="tangent at 0")
    axis_.scatter([t_min], [-(grad0[k] ** 2) / (2 * H_diag[k])], color=SERIES_COLORS[2], s=45,
                 edgecolor="white", linewidth=1, zorder=3, label="minimum")
    axis_.scatter([0], [0], marker="D", color="#191919", s=40, edgecolor="white", linewidth=1,
                 zorder=3, label="starting point (θ = 0)")
    axis_.set_ylim(-(grad0[k] ** 2) / (2 * H_diag[k]) * 1.15, max(delta_J))
    apply_theme(axis_, f"{names_[k]}: gradient = {grad0[k]:.2f}", names_[k], "ΔJ = J(θ) − J(0)",
                 grid_="major", legend_loc="below", legend_columns=4)   # on one line, below
    plt.tight_layout()
    save_and_show(f"line_charts/06_{names_[k].lower()}")


# %% Initialisation of θ: zeros, small random or large random (F34)
def init_theta(kind, n_parameters, seed):
    rng = np.random.default_rng(seed)                # same seed → same θ₀
    if kind == "zeros":
        return np.zeros(n_parameters)
    elif kind == "small":
        return rng.normal(0, 0.01, size=n_parameters)   # mean 0, standard deviation 0.01
    elif kind == "large":
        return rng.normal(0, 100, size=n_parameters)    # mean 0, standard deviation 100
    else:
        raise ValueError("kind must be 'zeros', 'small' or 'large'")

print("Initialise with 0s:", init_theta("zeros", 5, 0), "\n")
print("Initialise with small:",init_theta("small", 5, 0), "\n")
print("Initialise with large:", init_theta("large", 5, 0))


# %% First test of gradient descent (full batch)
# Validation version: plain GD, with only η and the number of epochs.
# It confirms that GD reaches θ*. The final function is train_mixed_gd_with_criteria.
def train_gd(Xtil, y, eta, max_epochs, theta_initial):
    theta = theta_initial.copy()
    J_history = [cost_J(theta, Xtil, y)]   # values of J per epoch (J = MSE/2)

    for epoch in range(max_epochs):
        grad = gradient_J(theta, Xtil, y)
        theta = theta - eta * grad
        J_history.append(cost_J(theta, Xtil, y))

    return theta, J_history


theta0 = init_theta("zeros", 5, 0)
theta_final, J_history = train_gd(
    Xtil_train_std,
    y_train_np,
    eta=0.5,
    max_epochs=200,
    theta_initial=theta0,
)

print("final θ:", theta_final.round(4))
print("θ*:     ", theta_ref_std.round(4))

if np.allclose(theta_final, theta_ref_std, rtol=1e-3, atol=1e-3):
    print("Almost identical values from Gradient Descent and the Reference Solution \n")
else:
    print("Evaluate re-test \n")


print("‖θ − θ*‖:", np.linalg.norm(theta_final - theta_ref_std), "\n")
print("initial J:", J_history[0], " final J:", J_history[-1])


# %% Test of the training function with mini-batches
# Validation version: GD, SGD and mini-batch in one function, still without stopping
# criteria. Used for a first comparison. The final one is train_mixed_gd_with_criteria.
def train_mixed_gd_without_criteria(
    Xtil,
    y,
    eta,
    max_epochs,
    theta_initial,
    B,
    shuffle=True,
    seed=0,
):
    rng = np.random.default_rng(seed)
    N = len(y)
    theta = theta_initial.copy()
    J_history = [cost_J(theta, Xtil, y)]
    n_updates = 0

    for epoch in range(max_epochs):
        if shuffle:
            order = rng.permutation(N)
        else:
            order = np.arange(N)   # original row order

        for start in range(0, N, B):
            idx = order[start:start + B]   # batch of B rows (the last one may be smaller)
            grad = gradient_J(theta, Xtil[idx], y[idx])
            theta = theta - eta * grad
            n_updates += 1

        J_history.append(cost_J(theta, Xtil, y))

    return theta, J_history, n_updates



N_train = len(y_train_np)
theta0 = init_theta("zeros", 5, 0)

tests = [
    ("GD",         N_train),
    ("Mini-batch", 32),
    ("SGD",        1),
]

for name, batch_size in tests:
    start = time.time()

    theta_final, J_history, n_updates = train_mixed_gd_without_criteria(
        Xtil_train_std,
        y_train_np,
        eta=0.01,
        max_epochs=20,
        theta_initial=theta0,
        B=batch_size,
        shuffle=True,
        seed=0,
    )

    elapsed = time.time() - start
    distance = np.linalg.norm(theta_final - theta_ref_std)

    print(f"--- {name} (B = {batch_size}) ---")
    print(f"Updates:      {n_updates}")
    print(f"final J:      {J_history[-1]:.4f}")
    print(f"‖θ − θ*‖:     {distance:.4f}")
    print(f"Time:         {elapsed:.2f} s")
    print()


# %% Stopping criteria and metrics: final training function
def train_mixed_gd_with_criteria(
    Xtil,
    y,
    eta,
    max_epochs,
    theta_initial,
    B,
    shuffle=True,
    seed=0,
    J_tolerance=None,
    gradient_tolerance=None,
    Xtil_validation=None,
    y_validation_set=None,
    decay=0.0,
    history_per_update=None,
    record_every=100,
):
    # GD (B = N), mini-batch (1 < B < N) or SGD (B = 1), according to the batch size (F24).
    # In each epoch, rows are shuffled (shuffle=True) and traversed in batches of B rows;
    # the rate of epoch k is eta / (1 + decay·k) (F30).
    # Training stops at the end of the epoch where |ΔJ| < J_tolerance or ‖∇J‖ <
    # gradient_tolerance, with the gradient of the full training set, or after max_epochs
    # (F28). None disables a criterion. With Xtil_validation and y_validation_set, J on the
    # validation set is also recorded in each epoch. Returns final θ, J per epoch, number of
    # updates, stopping reason, cumulative update time per epoch and validation J per epoch.
    #
    # history_per_update: optional list. If given, the function appends to it
    # (number of updates, training J) every record_every updates.
    # Used to plot J per update with real points, and not just one per epoch.

    rng = np.random.default_rng(seed)
    N = len(y)
    theta = theta_initial.copy()
    J_history = [cost_J(theta, Xtil, y)]
    n_updates = 0
    stop_reason = "maximum epochs"

    # The timer only counts the updates of θ.
    # Computing J and the validation at the end of each epoch is left out.
    update_time = 0.0
    time_history = [0.0]
    if history_per_update is not None:
        history_per_update.append((0, J_history[0]))
    validation_J_history = []
    if Xtil_validation is not None:
        validation_J_history.append(cost_J(theta, Xtil_validation, y_validation_set))

    for epoch in range(max_epochs):
        epoch_eta = eta / (1 + decay * epoch)

        if shuffle:
            order = rng.permutation(N)
        else:
            order = np.arange(N)

        batch_start = time.perf_counter()
        for start in range(0, N, B):
            idx = order[start:start + B]
            grad = gradient_J(theta, Xtil[idx], y[idx])
            theta = theta - epoch_eta * grad
            n_updates += 1

            if history_per_update is not None and n_updates % record_every == 0:
                # Computing J is left out of the timer.
                update_time += time.perf_counter() - batch_start
                J_neste_ponto = cost_J(theta, Xtil, y)
                history_per_update.append((n_updates, J_neste_ponto))
                batch_start = time.perf_counter()
        update_time += time.perf_counter() - batch_start

        previous_J = J_history[-1]
        current_J = cost_J(theta, Xtil, y)
        J_history.append(current_J)

        time_history.append(update_time)
        if Xtil_validation is not None:
            validation_J_history.append(cost_J(theta, Xtil_validation, y_validation_set))

        if J_tolerance is not None:
            change_J = abs(current_J - previous_J)
            if change_J < J_tolerance:
                stop_reason = "change in J"
                break

        if gradient_tolerance is not None:
            full_gradient = gradient_J(theta, Xtil, y)
            gradient_norm = np.linalg.norm(full_gradient)
            if gradient_norm < gradient_tolerance:
                stop_reason = "gradient norm"
                break

    return theta, J_history, n_updates, stop_reason, time_history, validation_J_history


# %% Test of the stopping criteria (GD, η = 0.5, up to 1000 epochs)
theta0 = init_theta("zeros", 5, 0)
N_train = len(y_train_np)

stopping_tests = [
    ("Test 1: change in J only",      1e-6, None),
    ("Test 2: gradient norm only", None, 1e-3),
    ("Test 3: no criteria",         None, None),
]

for name, tol_J, tol_gradient in stopping_tests:
    theta_final, J_history, n_updates, stop_reason, time_history, validation_J_history = train_mixed_gd_with_criteria(
        Xtil_train_std,
        y_train_np,
        eta=0.5,
        max_epochs=1000,
        theta_initial=theta0,
        B=N_train,
        shuffle=True,
        seed=0,
        J_tolerance=tol_J,
        gradient_tolerance=tol_gradient,
    )

    epochs_run = len(J_history) - 1
    distance = np.linalg.norm(theta_final - theta_ref_std)

    print(f"--- {name} ---")
    print(f"Stopping reason:   {stop_reason}")
    print(f"Epochs run:        {epochs_run}")
    print(f"final J:           {J_history[-1]:.6f}")
    print(f"‖θ − θ*‖:          {distance:.6f}")
    print()


# %% Evaluation metrics: MSE, RMSE, R² and ‖θ − θ*‖ (F31)
def metrics(theta, Xtil, y, theta_ref):
    # Evaluates θ on any set (training, validation or test).
    predictions = Xtil @ theta
    residuals = predictions - y

    mse = np.mean(residuals ** 2)
    rmse = np.sqrt(mse)

    ss_residuals = np.sum(residuals ** 2)
    ss_total = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_residuals / ss_total

    theta_ref_distance = np.linalg.norm(theta - theta_ref)

    result = {
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "theta_ref_distance": theta_ref_distance,
    }
    return result


# %% Metrics of the reference θ* on training and validation
train_metrics = metrics(theta_ref_std, Xtil_train_std, y_train_np, theta_ref_std)
validation_metrics = metrics(theta_ref_std, Xtil_valid_std, y_valid_np, theta_ref_std)

metrics_table = pd.DataFrame(
    [train_metrics, validation_metrics],
    index=["Training", "Validation"],
)

print(metrics_table.round(4))


# %% Implementation summary: the three variants with the stopping criteria on
theta0 = init_theta("zeros", 5, 0)
N_train = len(y_train_np)

# (name, B, eta, maximum epochs)
settings = [
    ("GD",         N_train, 0.5,   1000),
    ("Mini-batch", 32,       0.05,  200),
    ("SGD",        1,        0.005, 30),
]

table_rows = []

for name, batch_size, rate, max_epoch_count in settings:
    theta_final, J_history, n_updates, stop_reason, time_history, validation_J_history = train_mixed_gd_with_criteria(
        Xtil_train_std,
        y_train_np,
        eta=rate,
        max_epochs=max_epoch_count,
        theta_initial=theta0,
        B=batch_size,
        shuffle=True,
        seed=0,
        J_tolerance=1e-6,
        gradient_tolerance=1e-3,
        Xtil_validation=Xtil_valid_std,
        y_validation_set=y_valid_np,
    )

    validation_metrics = metrics(theta_final, Xtil_valid_std, y_valid_np, theta_ref_std)

    row = {
        "Algorithm": name,
        "Stopping reason": stop_reason,
        "Epochs": len(J_history) - 1,
        "Updates": n_updates,
        "Time (s)": time_history[-1],
        "training J": J_history[-1],
        "validation RMSE": validation_metrics["RMSE"],
        "validation R2": validation_metrics["R2"],
        "‖θ − θ*‖": validation_metrics["theta_ref_distance"],
    }
    table_rows.append(row)

synthesis_table = pd.DataFrame(table_rows)
print(synthesis_table.round(4))


# %% Implementation summary: GD diverges on raw data with η = 0.01
theta0_raw = init_theta("zeros", 5, 0)

theta_final_raw, J_history_raw, n_updates_raw, raw_reason, time_history_raw, validation_J_history_raw = train_mixed_gd_with_criteria(
    Xtil_train_raw,
    y_train_np,
    eta=0.01,
    max_epochs=10,
    theta_initial=theta0_raw,
    B=len(y_train_np),
    shuffle=True,
    seed=0,
)

for epoch_number, J_value in enumerate(J_history_raw):
    print(f"Epoch {epoch_number}: J = {J_value:.3e}")


# %% Implementation summary: SGD with constant η and with decay
theta0 = init_theta("zeros", 5, 0)

# (name, decay)
sgd_versions = [
    ("SGD with constant η",   0.0),
    ("SGD with decay 0.2", 0.2),
]

sgd_decay_rows = []

for name, decay_value in sgd_versions:
    theta_final, J_history, n_updates, stop_reason, time_history, validation_J_history = train_mixed_gd_with_criteria(
        Xtil_train_std,
        y_train_np,
        eta=0.005,
        max_epochs=30,
        theta_initial=theta0,
        B=1,
        shuffle=True,
        seed=0,
        J_tolerance=1e-6,
        gradient_tolerance=1e-3,
        Xtil_validation=Xtil_valid_std,
        y_validation_set=y_valid_np,
        decay=decay_value,
    )

    validation_metrics = metrics(theta_final, Xtil_valid_std, y_valid_np, theta_ref_std)

    row = {
        "Version": name,
        "Epochs": len(J_history) - 1,
        "training J": J_history[-1],
        "validation RMSE": validation_metrics["RMSE"],
        "‖θ − θ*‖": validation_metrics["theta_ref_distance"],
    }
    sgd_decay_rows.append(row)

sgd_decay_table = pd.DataFrame(sgd_decay_rows)
print(sgd_decay_table.round(4))


# %% Preparing the experiments: seeds and function train_and_summarise
# Common to all experiments: fixes the seeds and defines train_and_summarise, which runs
# one configuration and returns the numeric summary and the trajectories for the plots.
import warnings
# Diverging rates make J grow until overflow; the NumPy warning is expected.
warnings.filterwarnings("ignore", message="overflow encountered in power")

SEEDS = [0, 1, 2, 3, 4]
N_train = len(y_train_np)

reference_validation_rmse = metrics(
    theta_ref_std,
    Xtil_valid_std,
    y_valid_np,
    theta_ref_std,
)["RMSE"]

print("Training rows (N_train):", N_train)
print("Seeds of the random experiments:", SEEDS)
print("Validation RMSE of the reference θ*:", round(reference_validation_rmse, 4), "MW")


def train_and_summarise(
    Xtil_training,
    Xtil_validation,
    theta_reference,
    eta,
    B,
    max_epochs,
    theta_initial,
    seed=0,
    decay=0.0,
    J_tolerance=1e-6,
    gradient_tolerance=1e-3,
    record_every=None,
):
    # record_every: if a number, stores the training J every record_every updates, for
    # the plot of J per update. None leaves everything as before.
    if record_every is not None:
        history_per_update = []
    else:
        history_per_update = None

    theta_final, J_history, n_updates, stop_reason, time_history, validation_J_history = train_mixed_gd_with_criteria(
        Xtil_training,
        y_train_np,
        eta=eta,
        max_epochs=max_epochs,
        theta_initial=theta_initial,
        B=B,
        shuffle=True,
        seed=seed,
        J_tolerance=J_tolerance,
        gradient_tolerance=gradient_tolerance,
        Xtil_validation=Xtil_validation,
        y_validation_set=y_valid_np,
        decay=decay,
        history_per_update=history_per_update,
        record_every=record_every if record_every is not None else 100,
    )

    validation_metrics = metrics(theta_final, Xtil_validation, y_valid_np, theta_reference)

    return {
        "theta_final": theta_final,
        "epochs": len(J_history) - 1,
        "n_updates": n_updates,
        "stop_reason": stop_reason,
        "time": time_history[-1],
        "final_J": J_history[-1],
        "validation_RMSE": validation_metrics["RMSE"],
        "validation_R2": validation_metrics["R2"],
        "theta_ref_distance": validation_metrics["theta_ref_distance"],
        "J_history": J_history,
        "validation_J_history": validation_J_history,
        "time_history": time_history,
        "history_per_update": history_per_update,
    }


# %% Learning rate
# For each variant, a grid of η crossing the limit η < 2/λmax (F27), with standardised
# data and with raw data.


# %% Learning rate: grid of η per variant, with standardised data
# The grids deliberately cross the limit η < 2/λmax ≈ 0.821; tolerances are off to see
# the full trajectory over a fixed number of epochs. Mini-batch and SGD run each η with
# the 5 seeds; GD runs once, because it does not depend on the seed.
theta0_rates = init_theta("zeros", 5, 0)

rate_variants = [
    # (name, B, max epochs, rates)
    ("GD",         N_train, 300, [0.001, 0.01, 0.1, 0.5, 0.8, 1.0]),
    ("Mini-batch", 32,        60, [0.001, 0.01, 0.05, 0.1, 0.2]),
    ("SGD",        1,         30, [0.0001, 0.001, 0.005, 0.01, 0.05]),
]

rate_histories = {}
rate_rows = []

for name, batch_size, max_epoch_count, rates in rate_variants:
    rate_histories[name] = {}
    if batch_size == N_train:
        variant_seeds = [0]
    else:
        variant_seeds = SEEDS

    for rate in rates:
        seed_summaries = []
        for seed in variant_seeds:
            with np.errstate(all="ignore"):
                summary = train_and_summarise(
                    Xtil_training=Xtil_train_std,
                    Xtil_validation=Xtil_valid_std,
                    theta_reference=theta_ref_std,
                    eta=rate,
                    B=batch_size,
                    max_epochs=max_epoch_count,
                    theta_initial=theta0_rates,
                    seed=seed,
                    J_tolerance=None,
                    gradient_tolerance=None,
                )
            seed_summaries.append(summary)

        # Mean curve over the seeds, for the plot in the next cell.
        with np.errstate(all="ignore"):
            seed_histories = np.array([summary["J_history"] for summary in seed_summaries], dtype=float)
            rate_histories[name][rate] = seed_histories.mean(axis=0)

        initial_J = seed_summaries[0]["J_history"][0]
        final_Js = np.array([summary["final_J"] for summary in seed_summaries], dtype=float)
        validation_rmse = np.array([summary["validation_RMSE"] for summary in seed_summaries], dtype=float)
        distances = np.array([summary["theta_ref_distance"] for summary in seed_summaries], dtype=float)
        divergiu = (not np.all(np.isfinite(final_Js))) or np.any(final_Js > initial_J)
        with np.errstate(all="ignore"):
            rate_rows.append({
                "Variant": name,
                "η": rate,
                "Seeds": len(variant_seeds),
                "Epochs": seed_summaries[0]["epochs"],
                "final J (mean)": final_Js.mean(),
                "val RMSE (mean)": validation_rmse.mean(),
                "val RMSE (std)": validation_rmse.std(),
                "‖θ − θ*‖ (mean)": distances.mean(),
                "‖θ − θ*‖ (std)": distances.std(),
                "Status": "diverges" if divergiu else "converges",
            })

rate_table = pd.DataFrame(rate_rows)
print("Learning rate sweep (standardised data, θ0 = 0; mini-batch and SGD: mean of 5 seeds)")
print(rate_table.round(4))


# %% Plots of J per epoch for each η (standardised data)
# One plot per variant, with a logarithmic J axis. For mini-batch and SGD, each curve
# is the mean of the 5 seeds. Diverging rates are shown dashed.
for name, batch_size, max_epoch_count, rates in rate_variants:
    rate_figure, axis_ = plt.subplots(figsize=(7, 4.8))
    for i, rate in enumerate(rates):
        historico = np.array(rate_histories[name][rate], dtype=float)
        finito = np.isfinite(historico)
        divergiu = (not np.isfinite(historico[-1])) or (historico[-1] > historico[0])
        axis_.plot(
            np.arange(len(historico))[finito],
            historico[finito],
            linestyle="--" if divergiu else "-",
            color=SERIES_COLORS[i % len(SERIES_COLORS)],
            linewidth=1.8,
            label=f"η = {rate:g}" + (" (diverges)" if divergiu else ""),
        )
    axis_.set_yscale("log")
    axis_.set_ylim(5, 2e5)          # diverging rates leave through the top
    apply_theme(axis_, f"{name} (B = {batch_size}): learning rate, standardised data",
                 "epoch", "J (training)", legend_loc="below")
    rate_figure.tight_layout()
    save_and_show(f"line_charts/07_learning_rate_standardised_{name.lower().replace('-', '_')}")


# %% Learning rate with raw data
# Standardised vs raw data (GD). On raw data λmax ≈ 1.035e6, so η < 1.9e-6: the rate
# that converges on standardised data blows up on raw data, and the largest stable rate
# on raw data barely progresses (κ ≈ 4.4e10).
theta0_std_raw = init_theta("zeros", 5, 0)

std_raw_settings = [
    # (label, training Xtil, validation Xtil, θ*, η)
    ("Standardised, η = 0.5", Xtil_train_std, Xtil_valid_std, theta_ref_std, 0.5),
    ("Raw, η = 0.5",       Xtil_train_raw, Xtil_valid_raw, theta_ref_raw, 0.5),
    ("Raw, η = 1e-6",      Xtil_train_raw, Xtil_valid_raw, theta_ref_raw, 1e-6),
]

std_raw_histories = {}
std_raw_rows = []

for label_text, Xtil_tr, Xtil_val, theta_ref, rate in std_raw_settings:
    with np.errstate(all="ignore"):
        summary = train_and_summarise(
            Xtil_training=Xtil_tr,
            Xtil_validation=Xtil_val,
            theta_reference=theta_ref,
            eta=rate,
            B=N_train,
            max_epochs=300,
            theta_initial=theta0_std_raw,
            seed=0,
            J_tolerance=None,
            gradient_tolerance=None,
        )
    std_raw_histories[label_text] = summary["J_history"]
    std_raw_rows.append({
        "Setting": label_text,
        "initial J": summary["J_history"][0],
        "final J": summary["final_J"],
        "validation RMSE": summary["validation_RMSE"],
        "‖θ − θ*‖": summary["theta_ref_distance"],
    })

std_raw_table = pd.DataFrame(std_raw_rows)
print("Standardised vs raw data (GD, θ0 = 0, 300 epochs)")
print(std_raw_table.round(4))

std_raw_figure, std_raw_axis = plt.subplots(figsize=(7.5, 4.6))
for i, label_text in enumerate(std_raw_histories):
    historico = np.array(std_raw_histories[label_text], dtype=float)
    finito = np.isfinite(historico)
    std_raw_axis.plot(
        np.arange(len(historico))[finito],
        historico[finito],
        marker="o" if finito.sum() <= 3 else None,
        color=SERIES_COLORS[i],
        linewidth=1.8,
        label=label_text,
    )
std_raw_axis.set_yscale("log")
std_raw_axis.set_ylim(5, 1e6)
apply_theme(std_raw_axis, "Standardised vs raw data (GD, θ0 = 0)", "epoch", "J (training)", legend_loc="below")
std_raw_figure.tight_layout()
save_and_show("line_charts/08_standardised_vs_raw")

# Grid of η on raw data for the three variants. The theoretical limit is
# η < 2/λmax ≈ 1.9e-6; the last value is deliberately above it.
RAW_RATES = [1e-8, 1e-7, 5e-7, 1e-6, 2e-6]

raw_variants = [
    # (name, B, max epochs): the same epochs as the grid with standardised data
    ("GD",         N_train, 300),
    ("Mini-batch", 32,        60),
    ("SGD",        1,         30),
]

raw_histories = {}
raw_rows = []

for name, batch_size, max_epoch_count in raw_variants:
    if batch_size == N_train:
        variant_seeds = [0]
    else:
        variant_seeds = SEEDS

    raw_histories[name] = {}
    for rate in RAW_RATES:
        seed_summaries = []
        for seed in variant_seeds:
            with np.errstate(all="ignore"):
                summary = train_and_summarise(
                    Xtil_training=Xtil_train_raw,
                    Xtil_validation=Xtil_valid_raw,
                    theta_reference=theta_ref_raw,
                    eta=rate,
                    B=batch_size,
                    max_epochs=max_epoch_count,
                    theta_initial=theta0_std_raw,
                    seed=seed,
                    J_tolerance=None,
                    gradient_tolerance=None,
                )
            seed_summaries.append(summary)

        with np.errstate(all="ignore"):
            seed_histories = np.array([summary["J_history"] for summary in seed_summaries], dtype=float)
            raw_histories[name][rate] = seed_histories.mean(axis=0)

        initial_J = seed_summaries[0]["J_history"][0]
        final_Js = np.array([summary["final_J"] for summary in seed_summaries], dtype=float)
        validation_rmse = np.array([summary["validation_RMSE"] for summary in seed_summaries], dtype=float)
        distances = np.array([summary["theta_ref_distance"] for summary in seed_summaries], dtype=float)
        divergiu = (not np.all(np.isfinite(final_Js))) or np.any(final_Js > initial_J)
        with np.errstate(all="ignore"):
            raw_rows.append({
                "Variant": name,
                "η": rate,
                "Seeds": len(variant_seeds),
                "Epochs": max_epoch_count,
                "final J (mean)": final_Js.mean(),
                "val RMSE (mean)": validation_rmse.mean(),
                "‖θ − θ*‖ (mean)": distances.mean(),
                "Status": "diverges" if divergiu else "converges",
            })

raw_table = pd.DataFrame(raw_rows)
print("Grid of η on raw data (θ0 = 0; mini-batch and SGD: mean of 5 seeds)")
print(raw_table.to_string(index=False))

# One plot per variant.
for name, batch_size, max_epoch_count in raw_variants:
    figure_raw, axis_ = plt.subplots(figsize=(7, 4.8))
    for i, rate in enumerate(RAW_RATES):
        historico = np.array(raw_histories[name][rate], dtype=float)
        finito = np.isfinite(historico)
        divergiu = (not np.isfinite(historico[-1])) or (historico[-1] > historico[0])
        axis_.plot(
            np.arange(len(historico))[finito],
            historico[finito],
            linestyle="--" if divergiu else "-",
            color=SERIES_COLORS[i % len(SERIES_COLORS)],
            linewidth=1.8,
            label=f"η = {rate:g}" + (" (diverges)" if divergiu else ""),
        )
    axis_.set_yscale("log")
    axis_.set_ylim(5, 2e5)          # diverging rates leave through the top
    apply_theme(axis_, f"{name} (B = {batch_size}): learning rate, raw data",
                 "epoch", "J (training)", legend_loc="below")
    figure_raw.tight_layout()
    save_and_show(f"line_charts/09_learning_rate_raw_{name.lower().replace('-', '_')}")


# %% Mini-batch size
# B = 1, 8, 32, 128 and N, with the same rate η = 0.01 and the same 100 epochs, to
# isolate the effect of the batch (F32 and F33).


# %% Mini-batch size: epochs, updates, time, final J and validation error
# Tolerances off, so that all settings run the same epochs.
# 5 seeds (GD is deterministic).
theta0_batches = init_theta("zeros", 5, 0)

BATCH_ETA = 0.01
BATCH_EPOCHS = 100

batch_sizes = [
    # (label, B)
    ("SGD (B = 1)",        1),
    ("Mini-batch B = 8",   8),
    ("Mini-batch B = 32",  32),
    ("Mini-batch B = 128", 128),
    ("GD (B = N)",         N_train),
]

batch_histories = {}
batch_rows = []

for label_text, batch_size in batch_sizes:
    seed_summaries = []
    for seed in SEEDS:
        summary = train_and_summarise(
            Xtil_training=Xtil_train_std,
            Xtil_validation=Xtil_valid_std,
            theta_reference=theta_ref_std,
            eta=BATCH_ETA,
            B=batch_size,
            max_epochs=BATCH_EPOCHS,
            theta_initial=theta0_batches,
            seed=seed,
            J_tolerance=None,
            gradient_tolerance=None,
            record_every=1 if batch_size == N_train else 100,
        )
        seed_summaries.append(summary)
    batch_histories[label_text] = seed_summaries

    final_Js = np.array([summary["final_J"] for summary in seed_summaries])
    validation_rmse = np.array([summary["validation_RMSE"] for summary in seed_summaries])
    tempos = np.array([summary["time"] for summary in seed_summaries])
    batch_rows.append({
        "Setting": label_text,
        "Epochs": seed_summaries[0]["epochs"],
        "Updates": seed_summaries[0]["n_updates"],
        "Mean time (s)": tempos.mean(),
        "final J (mean)": final_Js.mean(),
        "val RMSE (mean)": validation_rmse.mean(),
        "val RMSE (std)": validation_rmse.std(),
    })

batch_table = pd.DataFrame(batch_rows)
print("Mini-batch size (η = 0.01, 100 epochs, 5 seeds)")
print(batch_table.round(4))


# %% Plots of J per epoch and per update for each B
# Per epoch, small batches go down faster, because they make more updates in each
# epoch. The plot per update uses J actually recorded every 100 updates (every 1 for
# GD), and not one point per epoch.
# First the curves of each B are gathered; then each plot is drawn, one at a time,
# because save_and_show closes the open figures.
batch_curves = []
for label_text, batch_size in batch_sizes:
    summaries = batch_histories[label_text]
    mean_history = np.array([summary["J_history"] for summary in summaries]).mean(axis=0)
    # Mean over the 5 seeds of J recorded per update (all record at the same points).
    seed_records = [summary["history_per_update"] for summary in summaries]
    update_numbers = np.array([point[0] for point in seed_records[0]])
    mean_J_per_update = np.array(
        [[point[1] for point in record] for record in seed_records]
    ).mean(axis=0)
    # (label, (epochs, J per epoch), (number of updates, J per update))
    batch_curves.append((label_text, (np.arange(len(mean_history)), mean_history),
                         (update_numbers[1:], mean_J_per_update[1:])))

batch_plots = [
    # (position of the curves in the tuple, title, x axis, x scale, file name)
    (1, "Mini-batch size: J per epoch", "epoch", "linear", "per_epoch"),
    (2, "Mini-batch size: J per update", "number of updates", "log", "per_update"),
]

for index_, title, x_label, x_scale, key_ in batch_plots:
    figure_, axis_ = plt.subplots(figsize=(7, 4.8))
    for i, curve in enumerate(batch_curves):
        rotulo_curva = curve[0]
        x_values = curve[index_][0]
        J_values = curve[index_][1]
        axis_.plot(x_values, J_values, color=SERIES_COLORS[i % len(SERIES_COLORS)], linewidth=1.8,
                  label=rotulo_curva)
    axis_.set_yscale("log")
    axis_.set_xscale(x_scale)
    apply_theme(axis_, title, x_label, "J (training)", legend_loc="below")
    figure_.tight_layout()
    save_and_show(f"line_charts/10_mini_batch_size_{key_}")


# %% Initialisation
# Three starting points, the same for all variants: θ0 = 0 and random normal values
# with mean 0 and standard deviation 0.01 or 100 (F34 and F35).


# %% Initialisation: effect of the starting point on each variant
# Since J is strictly convex (README, "Theoretical background"), every initialisation
# converges to the same θ*; only the path changes. Initialisations are generated with
# seed 0; for mini-batch and SGD, the order of the examples changes with the 5 seeds.
init_kinds = ["zeros", "small", "large"]

init_variants = [
    # (name, B, η, max epochs)
    ("GD",         N_train, 0.5,   300),
    ("Mini-batch", 32,       0.01,  60),
    ("SGD",        1,        0.005, 40),
]

init_histories = {}
init_rows = []

for name, batch_size, rate, max_epoch_count in init_variants:
    if batch_size == N_train:
        variant_seeds = [0]
    else:
        variant_seeds = SEEDS

    for init_kind in init_kinds:
        theta_initial = init_theta(init_kind, 5, 0)
        seed_summaries = []
        for seed in variant_seeds:
            summary = train_and_summarise(
                Xtil_training=Xtil_train_std,
                Xtil_validation=Xtil_valid_std,
                theta_reference=theta_ref_std,
                eta=rate,
                B=batch_size,
                max_epochs=max_epoch_count,
                theta_initial=theta_initial,
                seed=seed,
            )
            seed_summaries.append(summary)

        # Mean curve over the seeds, cut to the length of the shortest.
        min_length = min(len(summary["J_history"]) for summary in seed_summaries)
        seed_histories = np.array(
            [summary["J_history"][:min_length] for summary in seed_summaries]
        )
        init_histories[(name, init_kind)] = seed_histories.mean(axis=0)

        final_Js = np.array([summary["final_J"] for summary in seed_summaries])
        distances = np.array([summary["theta_ref_distance"] for summary in seed_summaries])
        init_rows.append({
            "Variant": name,
            "Initialisation": init_kind,
            "Seeds": len(variant_seeds),
            "initial J": seed_summaries[0]["J_history"][0],
            "Epochs (mean)": np.mean([summary["epochs"] for summary in seed_summaries]),
            "Stopping reason": seed_summaries[0]["stop_reason"],
            "final J (mean)": final_Js.mean(),
            "‖θ − θ*‖ (mean)": distances.mean(),
            "‖θ − θ*‖ (std)": distances.std(),
        })

init_table = pd.DataFrame(init_rows)
print("Effect of the initialisation (standardised data)")
print(init_table.round(4))


# %% Plots of J per epoch for each initialisation
# One plot per variant. The three initialisations go down to the same minimum; for GD,
# the "large" one needs more epochs, as it starts further from θ* in the flattest
# direction. For mini-batch and SGD, each curve is the mean of the 5 seeds.
for name, batch_size, rate, max_epoch_count in init_variants:
    init_figure, axis_ = plt.subplots(figsize=(7, 4.8))
    for i, init_kind in enumerate(init_kinds):
        historico = init_histories[(name, init_kind)]
        axis_.plot(np.arange(len(historico)), historico, color=SERIES_COLORS[i], linewidth=1.8,
                  linestyle=["-", "--", ":"][i], label=f"θ0 = {init_kind}")
    axis_.set_yscale("log")
    apply_theme(axis_, f"{name} (η = {rate:g}): different initialisations, same minimum",
                 "epoch", "J (training)", legend_loc="below")
    init_figure.tight_layout()
    save_and_show(f"line_charts/11_initialisation_{name.lower().replace('-', '_')}")


# %% Learning rate decay
# In SGD, constant η compared with the decay ηk = η0 / (1 + γk) (F36 and F37).


# %% Learning rate decay: γ = 0, 0.1 and 0.5 in SGD
# SGD is the variant where a constant η leaves the highest noise floor.
# Mean of 5 seeds.
theta0_decay = init_theta("zeros", 5, 0)

DECAY_ETA = 0.01
DECAY_EPOCHS = 40
decay_values = [0.0, 0.1, 0.5]

decay_histories = {}
decay_rows = []

for gamma in decay_values:
    seed_summaries = []
    for seed in SEEDS:
        summary = train_and_summarise(
            Xtil_training=Xtil_train_std,
            Xtil_validation=Xtil_valid_std,
            theta_reference=theta_ref_std,
            eta=DECAY_ETA,
            B=1,
            max_epochs=DECAY_EPOCHS,
            theta_initial=theta0_decay,
            seed=seed,
            decay=gamma,
        )
        seed_summaries.append(summary)
    decay_histories[gamma] = np.array([summary["J_history"] for summary in seed_summaries])

    final_Js = np.array([summary["final_J"] for summary in seed_summaries])
    validation_rmse = np.array([summary["validation_RMSE"] for summary in seed_summaries])
    distances = np.array([summary["theta_ref_distance"] for summary in seed_summaries])
    decay_rows.append({
        "Decay γ": gamma,
        "final J (mean)": final_Js.mean(),
        "final J (std)": final_Js.std(),
        "val RMSE (mean)": validation_rmse.mean(),
        "‖θ − θ*‖ (mean)": distances.mean(),
    })

decay_table = pd.DataFrame(decay_rows)
print("Rate decay in SGD (η0 = 0.01, 40 epochs, 5 seeds)")
print(decay_table.round(4))


# %% Plots of J per epoch for each decay
# Mean J curve per epoch for each decay, with the min–max band of the 5 seeds shaded.
# First the full view (the initial descent is equal, because η0 is the same); then a
# zoom on the floor, where constant η oscillates higher and decay settles lower and
# tighter. The plots are made one at a time,
# because save_and_show closes the open figures.
for zoom in (False, True):
    decay_figure, axis_ = plt.subplots(figsize=(7, 4.8))
    for i, gamma in enumerate(decay_values):
        matriz = decay_histories[gamma]
        time_axis = np.arange(matriz.shape[1])
        color_ = SERIES_COLORS[i % len(SERIES_COLORS)]
        axis_.plot(time_axis, matriz.mean(axis=0), color=color_, linewidth=1.8,
                  label=f"γ = {gamma:g}")
        axis_.fill_between(time_axis, matriz.min(axis=0), matriz.max(axis=0),
                          color=light_tint(color_, alpha=0.35), linewidth=0)
    if zoom:
        axis_.set_ylim(10.15, 11.2)      # zoom on the noise floor
        axis_.set_xlim(1, DECAY_EPOCHS)
        # training J(θ*), computed in the reference solution
        axis_.axhline(10.2788, color="#999999", linestyle="--", linewidth=1, label="J(θ*) ≈ 10.28")
        apply_theme(axis_, "Rate decay (SGD, 5 seeds): zoom on the floor",
                     "epoch", "J (training)", grid_="major", legend_loc="below")
    else:
        axis_.set_yscale("log")
        apply_theme(axis_, "Rate decay (SGD, 5 seeds): full view",
                     "epoch", "J (training)", legend_loc="below")
    decay_figure.tight_layout()
    save_and_show("line_charts/12_decay_" + ("zoom_on_floor" if zoom else "full_view"))


# %% Experimental comparison
# One setting per variant, chosen on validation from the previous experiments,
# evaluated on training, validation and test with 5 seeds (F38).


# %% Experimental comparison: metrics on training, validation and test
# Each setting runs with the 5 seeds. The test set is only used from here on.
theta0_comparison = init_theta("zeros", 5, 0)

final_settings = [
    # (name, B, η, max epochs, decay)
    ("GD",         N_train, 0.5,  500, 0.0),
    ("Mini-batch", 32,       0.01, 150, 0.0),
    ("SGD",        1,        0.01,  60, 0.5),
]

evaluation_sets = [
    # (name, Xtil, y)
    ("train",    Xtil_train_std, y_train_np),
    ("validation", Xtil_valid_std, y_valid_np),
    ("test",     Xtil_test_std,  y_test_np),
]

final_results = {}
final_metric_rows = []

for name, batch_size, rate, max_epoch_count, gamma in final_settings:
    seed_summaries = []
    for seed in SEEDS:
        summary = train_and_summarise(
            Xtil_training=Xtil_train_std,
            Xtil_validation=Xtil_valid_std,
            theta_reference=theta_ref_std,
            eta=rate,
            B=batch_size,
            max_epochs=max_epoch_count,
            theta_initial=theta0_comparison,
            seed=seed,
            decay=gamma,
            record_every=1 if batch_size == N_train else 100,
        )
        seed_summaries.append(summary)
    final_results[name] = seed_summaries

    for set_name, Xtil_conjunto, y_set in evaluation_sets:
        seed_metrics = [
            metrics(summary["theta_final"], Xtil_conjunto, y_set, theta_ref_std)
            for summary in seed_summaries
        ]
        final_metric_rows.append({
            "Algorithm": name,
            "Set": set_name,
            "MSE": np.mean([m["MSE"] for m in seed_metrics]),
            "RMSE": np.mean([m["RMSE"] for m in seed_metrics]),
            "R2": np.mean([m["R2"] for m in seed_metrics]),
            "‖θ − θ*‖": np.mean([m["theta_ref_distance"] for m in seed_metrics]),
        })

final_metrics_table = pd.DataFrame(final_metric_rows)
print("Final metrics per algorithm and set (mean of 5 seeds)")
print(final_metrics_table.round(4).to_string(index=False))


# %% Plots of J per epoch, per update and per time (seed 0)
# The reading changes with the scale: per epoch GD needs more; per update J actually
# recorded is used (every 100, or every 1 for GD); per time the cost of each update
# matters.
comparison_curves = []
for name, batch_size, rate, max_epoch_count, gamma in final_settings:
    summary = final_results[name][0]           # seed 0
    historico = np.array(summary["J_history"])
    record = summary["history_per_update"]
    update_numbers = np.array([point[0] for point in record])
    J_per_update = np.array([point[1] for point in record])
    # (name, (epochs, J), (number of updates, J), (time, J))
    comparison_curves.append((name, (np.arange(len(historico)), historico),
                              (update_numbers[1:], J_per_update[1:]),
                              (np.array(summary["time_history"]), historico)))

comparison_plots = [
    # (position of the curves in the tuple, title, x axis, x scale, file name)
    (1, "GD vs mini-batch vs SGD: J per epoch", "epoch", "linear", "per_epoch"),
    (2, "GD vs mini-batch vs SGD: J per update", "number of updates", "log", "per_update"),
    (3, "GD vs mini-batch vs SGD: J per time", "time (s)", "linear", "per_time"),
]

for index_, title, x_label, x_scale, key_ in comparison_plots:
    comparison_figure, axis_ = plt.subplots(figsize=(7, 4.8))
    for curve in comparison_curves:
        algorithm_name = curve[0]
        x_values = curve[index_][0]
        J_values = curve[index_][1]
        axis_.plot(x_values, J_values, color=ALGORITHM_COLORS[algorithm_name], linewidth=1.8,
                  label=algorithm_name)
    axis_.set_yscale("log")
    axis_.set_xscale(x_scale)
    apply_theme(axis_, title, x_label, "J (training, seed 0)", legend_loc="below")
    comparison_figure.tight_layout()
    save_and_show(f"line_charts/13_comparison_{key_}")


# %% Variability of the test RMSE over the 5 seeds
# Mean, standard deviation, best and worst test RMSE. GD is deterministic (zero std).
variability_rows = []
for name, batch_size, rate, max_epoch_count, gamma in final_settings:
    summaries = final_results[name]
    test_rmse = np.array([
        metrics(summary["theta_final"], Xtil_test_std, y_test_np, theta_ref_std)["RMSE"]
        for summary in summaries
    ])
    variability_rows.append({
        "Algorithm": name,
        "test RMSE (mean)": test_rmse.mean(),
        "Std. dev.": test_rmse.std(),
        "Best": test_rmse.min(),
        "Worst": test_rmse.max(),
    })

variability_table = pd.DataFrame(variability_rows)
print("Variability of the test RMSE over 5 seeds")
print(variability_table.round(4).to_string(index=False))


# %% Required results
# Variability between seeds, observed vs predicted, test residuals (F39) and summary
# table of the settings and final results.


# %% Variability of the validation RMSE over the 5 seeds
# Boxplot with the violin of the distribution behind, as in the combined boxplots.
# The dashed line is the RMSE of the reference θ*.
validation_rmse_by_algorithm = {}
for name, batch_size, rate, max_epoch_count, gamma in final_settings:
    validation_rmse_by_algorithm[name] = [
        metrics(summary["theta_final"], Xtil_valid_std, y_valid_np, theta_ref_std)["RMSE"]
        for summary in final_results[name]
    ]

seed_figure, seed_axis = plt.subplots(figsize=(9, 4.8))
for k, (name, values_) in enumerate(validation_rmse_by_algorithm.items()):
    color_ = ALGORITHM_COLORS[name]
    values_ = np.array(values_, dtype=float)
    # Violin: density mirrored around the position of the algorithm. GD is deterministic
    # (the 5 seeds give the same value), so it has no violin.
    if values_.std() > 0:
        margin = 3 * 1.06 * values_.std() * len(values_) ** (-1 / 5)
        grid_v = np.linspace(values_.min() - margin, values_.max() + margin, 200)
        density = kde_density(values_, grid_v)
        density = 0.42 * density / density.max()
        seed_axis.fill_between(grid_v, k - density, k + density, color=light_tint(color_),
                                   linewidth=0, zorder=0)
        seed_axis.plot(grid_v, k - density, color="#999999", alpha=0.75, linewidth=1, zorder=1)
        seed_axis.plot(grid_v, k + density, color="#999999", alpha=0.75, linewidth=1, zorder=1)
    seed_axis.boxplot([values_], positions=[k], vert=False, widths=0.3, whis=1.5,
                          patch_artist=True, zorder=2,
                          boxprops=dict(facecolor=color_ + "33", edgecolor=color_, linewidth=1.5),
                          medianprops=dict(color=color_, linewidth=2.5),
                          whiskerprops=dict(color=color_, linewidth=1.5),
                          capprops=dict(color=color_, linewidth=1.5),
                          flierprops=dict(marker="o", markersize=5, markerfacecolor="none",
                                          markeredgecolor=color_, alpha=0.7))
    seed_axis.scatter([values_.mean()], [k], marker="D", s=40, color="#191919",
                          edgecolor="white", linewidth=1.5, zorder=3)
seed_axis.axvline(reference_validation_rmse, color="#999999", linestyle="--", linewidth=1,
                      zorder=0)
seed_axis.set_yticks(range(len(validation_rmse_by_algorithm)), list(validation_rmse_by_algorithm),
                         color="#191919")
seed_axis.set_ylim(len(validation_rmse_by_algorithm) - 0.5, -0.5)   # GD on top
apply_theme(seed_axis, "Variability of the validation RMSE over 5 seeds",
             "validation RMSE (MW)", None, grid_="major", legend_=False)
seed_axis.grid(False, axis="y")
seed_axis.tick_params(axis="y", length=0)
seed_axis.legend(handles=[
    plt.Line2D([], [], marker="D", linestyle="none", markersize=7, color="#191919",
               markeredgecolor="white", label="mean"),
    plt.Line2D([], [], color="#666666", linewidth=2.5, label="median"),
    plt.Line2D([], [], marker="o", linestyle="none", markersize=6, markerfacecolor="none",
               markeredgecolor="#666666", label="outlier"),
    plt.Rectangle((0, 0), 1, 1, facecolor=light_tint("#666666"), edgecolor="#999999",
                  label="violin: distribution"),
    plt.Line2D([], [], color="#999999", linestyle="--", linewidth=1,
               label=f"θ* ({reference_validation_rmse:.4f} MW)")],
    loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5, frameon=False, fontsize=9,
    labelcolor="#666666", handletextpad=0.4, columnspacing=1.2)
seed_figure.tight_layout()
save_and_show("boxplots/14_rmse_seed_variability")


# %% Observed vs predicted on the test set
# With the final model: GD, which converged to θ*.
final_model_theta = final_results["GD"][0]["theta_final"]
test_predictions = Xtil_test_std @ final_model_theta

observed_figure, observed_axis = plt.subplots(figsize=(6.5, 6.5))
observed_axis.scatter(y_test_np, test_predictions, s=6, alpha=0.25, color=VARIABLE_COLORS["PE"],
                       linewidth=0)
pe_limits = [y_test_np.min(), y_test_np.max()]
observed_axis.plot(pe_limits, pe_limits, color="#191919", alpha=0.5, linewidth=1.5,
                    label="perfect prediction (ŷ = y)")
apply_theme(observed_axis, "Observed vs predicted (test)", "observed PE (MW)", "predicted PE (MW)",
             grid_="major", legend_loc="below")
observed_figure.tight_layout()
save_and_show("scatter_plots/15_observed_vs_predicted_test")


# %% Test residuals: residual vs prediction and distribution
test_residuals = test_predictions - y_test_np   # e = ŷ − y (F39)

# Two plots: residual vs prediction and the boxplot of the residuals with the
# distribution behind and the statistics below, in the style of the variable boxplots.
residual_figure, scatter_axis = plt.subplots(figsize=(7, 4.8))
scatter_axis.scatter(test_predictions, test_residuals, s=6, alpha=0.25, color=VARIABLE_COLORS["PE"],
                  linewidth=0)
scatter_axis.axhline(0, color="#191919", alpha=0.5, linewidth=1.5,
                  label="perfect prediction (residual = 0)")
apply_theme(scatter_axis, "Residual vs prediction (test)", "predicted PE (MW)", "residual (MW)",
             grid_="major", legend_loc="below")
residual_figure.tight_layout()
save_and_show("scatter_plots/16_residuals_vs_prediction")

residual_series = pd.Series(test_residuals)
residual_stats = residual_series.describe()
residual_stats["range"] = residual_stats["max"] - residual_stats["min"]
residual_stats["kurtosis"] = residual_series.kurt()
boxplot_with_distribution(test_residuals, VARIABLE_COLORS["PE"], "Test residuals (ŷ − y)", "residual (MW)",
                         residual_stats.round(4), "boxplots/16_boxplot_test_residuals")


# %% Summary table of the settings and final results
# The reference θ*, the three chosen settings and GD on raw data (η = 1e-6), to show
# the effect of standardisation.
summary_rows = []

reference_metrics = {
    set_name: metrics(theta_ref_std, Xtil_conjunto, y_set, theta_ref_std)
    for set_name, Xtil_conjunto, y_set in evaluation_sets
}
summary_rows.append({
    "Setting": "Reference θ* (QR)",
    "η": "—",
    "B": "—",
    "Epochs": "—",
    "Updates": "—",
    "Time (s)": "—",
    "training RMSE": reference_metrics["train"]["RMSE"],
    "validation RMSE": reference_metrics["validation"]["RMSE"],
    "test RMSE": reference_metrics["test"]["RMSE"],
    "test R²": reference_metrics["test"]["R2"],
    "‖θ − θ*‖": 0.0,
})

for name, batch_size, rate, max_epoch_count, gamma in final_settings:
    # Mean of 5 seeds: a conclusion about SGD or mini-batch cannot come from a single run.
    seed_summaries = final_results[name]
    seed_train_rmse = []
    seed_validation_rmse = []
    seed_test_rmse = []
    seed_test_r2 = []
    for summary in seed_summaries:
        theta_final = summary["theta_final"]
        seed_train_rmse.append(metrics(theta_final, Xtil_train_std, y_train_np, theta_ref_std)["RMSE"])
        seed_validation_rmse.append(metrics(theta_final, Xtil_valid_std, y_valid_np, theta_ref_std)["RMSE"])
        test_metrics = metrics(theta_final, Xtil_test_std, y_test_np, theta_ref_std)
        seed_test_rmse.append(test_metrics["RMSE"])
        seed_test_r2.append(test_metrics["R2"])

    summary_rows.append({
        "Setting": name + " (mean of 5 seeds)",
        "η": rate,
        "B": batch_size,
        "Epochs": np.mean([summary["epochs"] for summary in seed_summaries]),
        "Updates": np.mean([summary["n_updates"] for summary in seed_summaries]),
        "Time (s)": round(np.mean([summary["time"] for summary in seed_summaries]), 4),
        "training RMSE": np.mean(seed_train_rmse),
        "validation RMSE": np.mean(seed_validation_rmse),
        "test RMSE": np.mean(seed_test_rmse),
        "test R²": np.mean(seed_test_r2),
        "‖θ − θ*‖": np.mean([summary["theta_ref_distance"] for summary in seed_summaries]),
    })

theta0_raw_summary = init_theta("zeros", 5, 0)
with np.errstate(all="ignore"):
    raw_summary = train_and_summarise(
        Xtil_training=Xtil_train_raw,
        Xtil_validation=Xtil_valid_raw,
        theta_reference=theta_ref_raw,
        eta=1e-6,
        B=N_train,
        max_epochs=300,
        theta_initial=theta0_raw_summary,
        seed=0,
        J_tolerance=None,
        gradient_tolerance=None,
    )
theta_raw_final = raw_summary["theta_final"]
summary_rows.append({
    "Setting": "raw GD, η = 1e-6",
    "η": 1e-6,
    "B": N_train,
    "Epochs": raw_summary["epochs"],
    "Updates": raw_summary["n_updates"],
    "Time (s)": round(raw_summary["time"], 4),
    "training RMSE": metrics(theta_raw_final, Xtil_train_raw, y_train_np, theta_ref_raw)["RMSE"],
    "validation RMSE": metrics(theta_raw_final, Xtil_valid_raw, y_valid_np, theta_ref_raw)["RMSE"],
    "test RMSE": metrics(theta_raw_final, Xtil_test_raw, y_test_np, theta_ref_raw)["RMSE"],
    "test R²": metrics(theta_raw_final, Xtil_test_raw, y_test_np, theta_ref_raw)["R2"],
    "‖θ − θ*‖": raw_summary["theta_ref_distance"],
})

final_summary_table = pd.DataFrame(summary_rows)
numeric_columns = ["training RMSE", "validation RMSE", "test RMSE", "test R²", "‖θ − θ*‖"]
final_summary_table[numeric_columns] = final_summary_table[numeric_columns].round(4)
print("Summary table of the settings and final results")
print(final_summary_table.to_string(index=False))


# %% Integration and validation
# The script runs from start to end without manual changes. The file structure, the
# versions used and the conclusion are in the README, in the sections "Integration and
# validation" and "Conclusion".
