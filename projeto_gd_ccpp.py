# -*- coding: utf-8 -*-
"""
Gradiente Descendente: teoria, implementação e análise experimental
=====================================================================

Trabalho computacional de MMIA - Métodos Matemáticos em Inteligência Artificial
Mestrado em Matemática Aplicada para a Indústria - ISEL

Grupo: Luan Ribeiro (54993) · Artur Albuquerque (55793)

GD, SGD e mini-batch GD implementados de raiz em NumPy para regressão linear
no dataset Combined Cycle Power Plant (UCI).

Como executar (a partir de qualquer pasta):

    python projeto_gd_ccpp.py

O ficheiro está dividido em células "# %%": no VS Code ou no Spyder cada célula
pode ser executada à parte, como num notebook. As anotações e conclusões de cada
secção estão no README.md, na secção "Solução".
"""



# %% Parte A: dados, teoria e implementação


# %% [ARTUR] A1. Carregar os dados


# %%
import os

# Pasta onde está este ficheiro: os dados são lidos de data/ relativo a ela,
# por isso o script corre a partir de qualquer pasta, sem Google Colab.
PASTA_DO_PROJETO = os.path.dirname(os.path.abspath(__file__))
CAMINHO_DOS_DADOS = os.path.join(PASTA_DO_PROJETO, "data", "dados_ccpp.csv")

print("Pasta do projeto:", PASTA_DO_PROJETO)
print("Ficheiro de dados:", CAMINHO_DOS_DADOS)

# Todas as figuras são guardadas em figures/<tipo de gráfico>/ (PNG) antes de serem mostradas.
PASTA_FIGURAS = os.path.join(PASTA_DO_PROJETO, "figures")
os.makedirs(PASTA_FIGURAS, exist_ok=True)


def guardar_e_mostrar(nome_ficheiro):
    import matplotlib.pyplot as plt
    # nome_ficheiro inclui a subpasta do tipo de gráfico, por exemplo "boxplots/01_boxplot_at".
    caminho = os.path.join(PASTA_FIGURAS, nome_ficheiro + ".png")
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    plt.savefig(caminho, dpi=150, bbox_inches="tight")
    print("Figura guardada em:", caminho)
    plt.show()
    plt.close("all")   # a figura seguinte começa sempre numa tela nova


def texto_rotulo_valor(rotulo, valor, tamanho=9.5, cor="#666666"):
    # Um elemento de texto "rótulo: valor", com o rótulo em negrito e o valor normal.
    from matplotlib.offsetbox import HPacker, TextArea
    pedacos = [TextArea(valor, textprops=dict(fontsize=tamanho, color=cor))]
    if rotulo:
        pedacos.insert(0, TextArea(rotulo, textprops=dict(fontsize=tamanho, color=cor,
                                                          fontweight="bold")))
    return HPacker(children=pedacos, align="baseline", pad=0, sep=4)


def linha_distribuida(eixo, elementos, y, x0=0.0, x1=1.0, espaco_abaixo=6):
    # Coloca os elementos numa linha por baixo do gráfico, entre x0 e x1 (fração do eixo),
    # com o mesmo espaço entre eles e metade desse espaço nas margens.
    # y é o topo da linha; devolve o topo da linha seguinte (espaco_abaixo em pontos).
    from matplotlib.offsetbox import AnnotationBbox
    fig = eixo.figure
    caixas = [AnnotationBbox(e, (x0, y), xycoords="axes fraction", box_alignment=(0, 1),
                             frameon=False, pad=0) for e in elementos]
    for caixa in caixas:
        eixo.add_artist(caixa)
    fig.canvas.draw()
    area = eixo.get_window_extent()
    larguras = [caixa.get_window_extent().width / area.width for caixa in caixas]
    altura = max(caixa.get_window_extent().height for caixa in caixas) / area.height
    espaco = (x1 - x0 - sum(larguras)) / len(caixas)
    x = x0 + espaco / 2
    for caixa, largura in zip(caixas, larguras):
        caixa.xy = caixa.xybox = (x, y)
        x += largura + espaco
    return y - altura - espaco_abaixo * fig.dpi / 72 / area.height


# %%
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


df = pd.read_csv(CAMINHO_DOS_DADOS)


# %%
#Validação de dados

def val_dados(df):
    print("Shape:",df.shape, "\n")
    print("Valores omissos:", df.isna().sum(), "\n")
    print("Valores duplicados:", df.duplicated().sum())

val_dados(df)


# %%
dup = df[df.duplicated(keep=False)]
print(dup.sort_values(list(df.columns)))


# %%
colunas_x = ["AT", "V", "AP", "RH"]

repetidas_so_x = df.duplicated(subset = colunas_x, keep=False).sum()
repetidas_todas = df.duplicated(keep=False).sum()

print("Linhas repetidas só em AT, V, AP, RH:", repetidas_so_x)
print("Linhas repetidas nas 5 colunas:      ", repetidas_todas)

resultado = repetidas_so_x - repetidas_todas

if resultado > 0:
    print(f"Há {resultado} linhas com AT, V, AP e RH iguais mas PE diferente.")
else:
    print("\n Não há linhas com AT, V, AP e RH iguais e PE diferente.")


# %% Conclusões do carregamento e da validação


# %% [ARTUR] A2. Análise exploratória


# %%
explotatoria = df.describe().T
explotatoria["amplitude"]= explotatoria["max"] - explotatoria["min"]
explotatoria["curtose"] = df.kurt()   # curtose em excesso (Fisher): 0 na normal

explotatoria = explotatoria.round(4)

print(explotatoria)

# %%
# Um boxplot por variável, com as estatísticas descritivas por baixo do gráfico.
# Bigodes pela regra de Tukey (1,5·IQR); os pontos fora deles são os outliers.
CORES_VARIAVEIS = {"AT": "#e09b00",   # amarelo
                   "V": "#e4572e",    # laranja avermelhado
                   "AP": "#9467bd",   # roxo médio
                   "RH": "#257de0",   # azul
                   "PE": "#008a17"}   # verde
UNIDADES = {"AT": "°C", "V": "cm Hg", "AP": "mbar", "RH": "%", "PE": "MW"}
NOMES_VARIAVEIS = {"AT": "Temperatura ambiente", "V": "Vácuo de exaustão",
                   "AP": "Pressão ambiente", "RH": "Humidade relativa",
                   "PE": "Produção líquida de energia elétrica"}

# Tema comum dos gráficos de linhas, superfícies e dispersão (ver figures/temas_graficos.md).
CORES_SERIES = ["#257de0", "#e4572e", "#008a17", "#9467bd", "#e09b00", "#666666"]
CORES_ALGORITMOS = {"GD": "#257de0", "Mini-batch": "#008a17", "SGD": "#e4572e"}


def aplicar_tema(eixo, titulo=None, rotulo_x=None, rotulo_y=None, grelha="both", legenda=True,
                 legenda_loc="best"):
    # Título centrado a negrito, eixos e textos de apoio a cinzento, sem as margens de cima e
    # da direita, grelha clara por baixo dos dados e legenda sem caixa.
    if titulo:
        eixo.set_title(titulo, loc="center", fontsize=13.8, color="#191919",
                       fontweight="bold", pad=12)
    if rotulo_x:
        eixo.set_xlabel(rotulo_x, color="#666666", fontsize=10)
    if rotulo_y:
        eixo.set_ylabel(rotulo_y, color="#666666", fontsize=10)
    for lado in ("top", "right"):
        eixo.spines[lado].set_visible(False)
    for lado in ("bottom", "left"):
        eixo.spines[lado].set_color("#666666")
    eixo.tick_params(colors="#666666", labelsize=9.5, which="both")
    if grelha:
        eixo.grid(True, which="major", color="#e6e6e6", linewidth=0.8)
        if grelha == "both":
            eixo.grid(True, which="minor", color="#f2f2f2", linewidth=0.5)
    eixo.set_axisbelow(True)
    entradas = eixo.get_legend_handles_labels()[0]
    if legenda and entradas:
        if legenda_loc == "abaixo":
            # Por baixo do gráfico, centrada, para não tapar as curvas.
            eixo.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=min(len(entradas), 3),
                        frameon=False, fontsize=9.5, labelcolor="#666666", columnspacing=1.5)
        else:
            eixo.legend(loc=legenda_loc, frameon=False, fontsize=9.5, labelcolor="#666666")


def tom_claro(cor, mistura=0.6, alpha=0.25):
    # Tom claro de uma cor (mistura com branco), usado no fundo das distribuições.
    rgb = np.array(matplotlib.colors.to_rgb(cor))
    return tuple(rgb + (1 - rgb) * mistura) + (alpha,)


def densidade_kde(valores, grelha):
    # Densidade de probabilidade (KDE gaussiano, largura de banda de Silverman), com área 1.
    valores = np.asarray(valores, dtype=float)
    h = 1.06 * valores.std() * len(valores) ** (-1 / 5)
    nucleos = np.exp(-0.5 * ((grelha[:, None] - valores[None, :]) / h) ** 2)
    return nucleos.sum(axis=1) / (len(valores) * h * np.sqrt(2 * np.pi))



def tipo_curtose(k, tolerancia=0.25):
    # Curtose em excesso: perto de 0 é mesocúrtica (como a normal).
    if k < -tolerancia:
        return "platicúrtica"
    if k > tolerancia:
        return "leptocúrtica"
    return "mesocúrtica"


import matplotlib.colors

def boxplot_com_distribuicao(valores_c, cor, titulo, unidade, estat_c, nome_ficheiro):
    # Boxplot horizontal com a distribuição (KDE) ao fundo e as estatísticas descritivas por
    # baixo. estat_c tem mean, std, amplitude, curtose, min, 25%, 50%, 75%, max e count.
    valores_c = np.asarray(valores_c, dtype=float)
    iqr = estat_c["75%"] - estat_c["25%"]
    n_outliers = int(((valores_c < estat_c["25%"] - 1.5 * iqr) | (valores_c > estat_c["75%"] + 1.5 * iqr)).sum())

    fig, eixo = plt.subplots(figsize=(9, 3.4))
    # Distribuição ao fundo, a cinzento: densidade estimada por núcleo gaussiano (KDE),
    # feita em NumPy, com a largura de banda da regra de Silverman.
    largura = 1.06 * valores_c.std() * len(valores_c) ** (-1 / 5)
    grelha = np.linspace(valores_c.min(), valores_c.max(), 300)
    densidade = np.exp(-0.5 * ((grelha[:, None] - valores_c[None, :]) / largura) ** 2).sum(axis=1)
    densidade = 0.75 * densidade / densidade.max()          # altura máxima da curva
    # Só para cima, a partir da base do gráfico (sem espelho).
    # Preenchimento num tom claro da cor da variável (mistura com branco) com alpha 0,25,
    # e contorno a cinzento.
    rgb = np.array(matplotlib.colors.to_rgb(cor))
    cor_clara = tuple(rgb + (1 - rgb) * 0.6) + (0.25,)
    eixo.fill_between(grelha, 0.6, 0.6 + densidade, color=cor_clara, linewidth=0, zorder=0)
    eixo.plot(grelha, 0.6 + densidade, color="#999999", alpha=0.75, linewidth=1.2, zorder=1)
    eixo.boxplot([valores_c], vert=False, widths=0.5, whis=1.5, patch_artist=True, zorder=2,
                 boxprops=dict(facecolor=cor + "33", edgecolor=cor, linewidth=1.5),
                 medianprops=dict(color=cor, linewidth=2.5),
                 whiskerprops=dict(color=cor, linewidth=1.5),
                 capprops=dict(color=cor, linewidth=1.5),
                 flierprops=dict(marker="o", markersize=5, markerfacecolor="none",
                                 markeredgecolor=cor, alpha=0.7))
    eixo.scatter([estat_c["mean"]], [1], marker="D", s=45, color="#191919",
                 edgecolor="white", linewidth=1.5, zorder=3)
    # Legenda da média, da mediana, dos outliers e da distribuição: por baixo do gráfico, na linha dos outliers, à direita.
    eixo.legend(handles=[
        plt.Line2D([], [], marker="D", linestyle="none", markersize=7,
                   color="#191919", markeredgecolor="white", label="média"),
        plt.Line2D([], [], marker="|", linestyle="none", markersize=11, markeredgewidth=2.5,
                   color=cor, label="mediana"),
        plt.Line2D([], [], marker="o", linestyle="none", markersize=6,
                   markerfacecolor="none", markeredgecolor=cor, label="outlier"),
        plt.Rectangle((0, 0), 1, 1, facecolor=cor_clara, edgecolor="#999999", label="distribuição")],
        loc="upper right", bbox_to_anchor=(1, -0.445), ncol=4, frameon=False,
        fontsize=9.5, labelcolor="#666666", handletextpad=0.4, columnspacing=1.2,
        borderaxespad=0, borderpad=0)

    eixo.set_title(titulo, loc="left", fontsize=13,
                   color="#191919", fontweight="bold", pad=10)
    eixo.set_yticks([])
    eixo.set_ylim(0.6, 1.4)
    for lado in ("top", "right", "left"):
        eixo.spines[lado].set_visible(False)
    eixo.spines["bottom"].set_color("#666666")
    eixo.tick_params(colors="#666666", labelsize=10)
    eixo.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    eixo.set_axisbelow(True)
    eixo.set_xlabel(unidade, color="#666666", fontsize=10)
    # Estatísticas por baixo da unidade: rótulo em negrito, valor normal.
    linhas = [
        [("média:", f"{estat_c['mean']:.2f}"), ("desvio-padrão:", f"{estat_c['std']:.2f}"),
         ("amplitude:", f"{estat_c['amplitude']:.2f}"),
         ("curtose:", f"{estat_c['curtose']:.2f} ({tipo_curtose(estat_c['curtose'])})")],
        [("mín:", f"{estat_c['min']:.2f}"), ("Q1:", f"{estat_c['25%']:.2f}"),
         ("mediana:", f"{estat_c['50%']:.2f}"), ("Q3:", f"{estat_c['75%']:.2f}"),
         ("máx:", f"{estat_c['max']:.2f}")],
        [("outliers (regra 1,5·IQR):", f"{n_outliers}"), ("N:", f"{int(estat_c['count'])}")],
    ]
    # Cada linha ocupa a largura do gráfico, com o mesmo espaço entre os elementos e
    # meio espaço nas margens; a última usa só o espaço à esquerda da legenda.
    fig.canvas.draw()
    area = eixo.get_window_extent()
    limite_legenda = (eixo.get_legend().get_window_extent().x0 - area.x0) / area.width
    for k, pares in enumerate(linhas):
        linha_distribuida(eixo, [texto_rotulo_valor(rotulo, valor) for rotulo, valor in pares],
                          -0.24 - 0.1 * k, x1=limite_legenda - 0.02 if k == len(linhas) - 1 else 1.0)
    guardar_e_mostrar(nome_ficheiro)


for c in ["AT", "V", "AP", "RH", "PE"]:
    boxplot_com_distribuicao(df[c].to_numpy(), CORES_VARIAVEIS[c], f"{c} - {NOMES_VARIAVEIS[c]}",
                             UNIDADES[c], explotatoria.loc[c], f"boxplots/01_boxplot_{c.lower()}")


# %% Conclusões das estatísticas descritivas (o fundo de cada boxplot mostra a distribuição, no lugar dos histogramas)


# %%
matriz_corr = df.corr()
print(matriz_corr.round(4))


# %%
corr_pe = matriz_corr["PE"].drop("PE")
corr_pe = corr_pe.sort_values(key=abs, ascending=False)
print(corr_pe.round(4))


# %%
classificacao = []

for valor in corr_pe:
    if abs(valor) >= 0.7:
        forca = "forte"
    elif abs(valor) >= 0.3:
        forca = "moderada"
    else:
        forca = "fraca"

    if valor > 0:
        sentido = "positiva"
    else:
        sentido = "negativa"

    classificacao.append(f"{forca} {sentido}")

tabela_corr = pd.DataFrame({"correlação com PE": corr_pe.round(4),
                            "classificação": classificacao})
print(tabela_corr)


# %%
nomes = matriz_corr.columns

plt.figure(figsize=(6.5, 5.5))
plt.imshow(matriz_corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Correlação")

plt.xticks(range(len(nomes)), nomes)
plt.yticks(range(len(nomes)), nomes)

for linha in range(len(nomes)):
    for coluna in range(len(nomes)):
        valor = matriz_corr.iloc[linha, coluna]
        plt.text(coluna, linha, f"{valor:.3f}", ha="center", va="center")

plt.title("Matriz de correlações")
guardar_e_mostrar("heatmaps/02_matriz_correlacoes")


# %%
# Dispersão da PE contra cada variável explicativa (uma figura por variável),
# com a reta dos mínimos quadrados. Os pontos usam a cor da variável (CORES_VARIAVEIS).
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea, VPacker

for c in ["AT", "V", "AP", "RH"]:
    cor = CORES_VARIAVEIS[c]
    x, y = df[c].to_numpy(), df["PE"].to_numpy()
    r = matriz_corr.loc[c, "PE"]
    declive, ordenada = np.polyfit(x, y, 1)
    grelha_x = np.linspace(x.min(), x.max(), 200)

    # Banda de predição de 95 %: onde se espera uma nova observação de PE para cada x,
    # ŷ ± t·s·√(1 + 1/n + (x − x̄)² / Sxx). Com n = 9568, t ≈ 1,96.
    # (A banda de confiança da reta, sem o "1 +", teria só ±0,3 a ±1 MW e não se veria.)
    n = len(x)
    s_res = np.sqrt(np.sum((y - (declive * x + ordenada)) ** 2) / (n - 2))
    Sxx = np.sum((x - x.mean()) ** 2)
    meia_banda = 1.96 * s_res * np.sqrt(1 + 1 / n + (grelha_x - x.mean()) ** 2 / Sxx)
    reta = declive * grelha_x + ordenada

    fig, eixo = plt.subplots(figsize=(9, 5.5))
    eixo.scatter(x, y, s=6, color=cor, alpha=0.25, linewidths=0, zorder=2)
    eixo.fill_between(grelha_x, reta - meia_banda, reta + meia_banda, color="black",
                      alpha=0.10, linewidth=0, zorder=1)
    eixo.plot(grelha_x, reta, color=CORES_VARIAVEIS["PE"], linewidth=2, zorder=3)   # reta na cor da PE

    eixo.set_title(f"Correlação de PE - {NOMES_VARIAVEIS['PE']}\ne {c} - {NOMES_VARIAVEIS[c]}",
                   loc="center", fontsize=13.8, color="#191919", fontweight="bold", pad=18)
    for lado in ("top", "right"):
        eixo.spines[lado].set_visible(False)
    for lado in ("bottom", "left"):
        eixo.spines[lado].set_color("#666666")
    eixo.tick_params(colors="#666666", labelsize=10)
    eixo.grid(color="#e6e6e6", linewidth=0.8)
    eixo.set_axisbelow(True)
    eixo.set_xlabel(f"{c} ({UNIDADES[c]})", color="#666666", fontsize=10)
    eixo.set_ylabel("PE (MW)", color="#666666", fontsize=10)

    # Por baixo do gráfico, centrado: correlação com a PE, r² e classificação
    # (rótulo em negrito, valor normal) e, na linha seguinte, a legenda da reta.
    forca = "forte" if abs(r) >= 0.7 else ("moderada" if abs(r) >= 0.3 else "fraca")
    sentido = "positiva" if r > 0 else "negativa"
    linha_dados = [texto_rotulo_valor(rotulo, valor, tamanho=10)
                   for rotulo, valor in [("correlação com PE:", f"{r:.3f}"), ("r²:", f"{r ** 2:.3f}"),
                                         ("classificação:", f"{forca} {sentido}")]]
    traco = DrawingArea(26, 10)
    traco.add_artist(plt.Line2D([0, 26], [5, 5], color=CORES_VARIAVEIS["PE"], linewidth=2))
    faixa = DrawingArea(26, 10)
    faixa.add_artist(plt.Rectangle((0, 0), 26, 10, facecolor="black", alpha=0.10, linewidth=0))
    linha_legenda = [HPacker(children=[traco, TextArea("reta dos mínimos quadrados",
                                                       textprops=dict(fontsize=10, color="#666666"))],
                             align="center", pad=0, sep=6),
                     HPacker(children=[faixa, TextArea(f"banda de predição de 95 % (± {1.96 * s_res * np.sqrt(1 + 1 / n):.1f} MW)",
                                                       textprops=dict(fontsize=10, color="#666666"))],
                             align="center", pad=0, sep=6)]
    nota_mw = TextArea("MW: megawatt, a unidade da PE (produção líquida de energia elétrica por hora)",
                       textprops=dict(fontsize=9, color="#666666", style="italic", alpha=0.5))
    # Em cada linha, o mesmo espaço entre os elementos e meio espaço nas margens.
    y_linha = -0.14
    for elementos in (linha_dados, linha_legenda, [nota_mw]):
        y_linha = linha_distribuida(eixo, elementos, y_linha, espaco_abaixo=8)
    guardar_e_mostrar(f"scatter_plots/03_correlacao_pe_{c.lower()}")


# %% Correlação com a PE · Correlação entre as variáveis explicativas


# %% [ARTUR] A3. Divisão treino / validação / teste


# %%
def train_validation_test (df):
    n = len(df)
    n_train = round(0.70 * n)
    n_valid = round(0.15 * n)
    n_test = n - n_train - n_valid

    assert n_train + n_valid + n_test == n

    print(f"Tamanho de n = {n}")
    print(f"Tamanho do treino = {n_train}")
    print(f"Tamanho da validação = {n_valid}")
    print(f"Tamanho do teste = {n_test}")

    return n, n_train, n_valid, n_test

n, n_train, n_valid, n_test = train_validation_test(df)


# %%
rng = np.random.default_rng(42)

indice = rng.permutation(n)

idx_train = indice[:n_train]
idx_valid = indice[n_train: n_train+n_valid]
idx_test = indice[n_train + n_valid:]

print(len(idx_train), len(idx_valid), len(idx_test))


# %%
colunas_x = ["AT", "V", "AP", "RH"]
coluna_y = "PE"

X_train = df.iloc[idx_train][colunas_x]
y_train = df.iloc[idx_train][coluna_y]

X_valid = df.iloc[idx_valid][colunas_x]
y_valid = df.iloc[idx_valid][coluna_y]

X_test = df.iloc[idx_test][colunas_x]
y_test = df.iloc[idx_test][coluna_y]

print(X_train.shape, y_train.shape)
print(X_valid.shape, y_valid.shape)
print(X_test.shape, y_test.shape)


# %%
treino = set(idx_train)
validacao = set(idx_valid)
teste = set(idx_test)

print("Treino ∩ validação:", len(treino & validacao))
print("Treino ∩ teste:    ", len(treino & teste))
print("Validação ∩ teste: ", len(validacao & teste))
print("Total de linhas diferentes:", len(treino | validacao | teste))


# %%
# Boxplot combinado das 5 variáveis em cada conjunto (treino, validação e teste).
# As variáveis têm escalas muito diferentes (AP ≈ 1013 mbar, AT ≈ 20 °C), por isso são
# padronizadas com μ e σ do treino: z = (x − μ_treino) / σ_treino. Assim cabem todas no
# mesmo eixo e os três gráficos usam a mesma escala, o que permite compará-los.
variaveis = ["AT", "V", "AP", "RH", "PE"]
dados_treino = df.iloc[idx_train][variaveis]
mu_z, sigma_z = dados_treino.mean(), dados_treino.std(ddof=0)
conjuntos = [("treino", "Treino", idx_train), ("validacao", "Validação", idx_valid),
             ("teste", "Teste", idx_test)]
z_todos = (df[variaveis] - mu_z) / sigma_z
limite_y = (np.floor(z_todos.min().min()) - 0.5, np.ceil(z_todos.max().max()) + 0.5)

for numero, (chave, nome, indices) in enumerate(conjuntos):
    dados = df.iloc[indices][variaveis]
    z = (dados - mu_z) / sigma_z

    def densidade_kde(valores, grelha):
        # Densidade de probabilidade (KDE gaussiano, largura de Silverman), com área 1.
        h = 1.06 * valores.std() * len(valores) ** (-1 / 5)
        nucleos = np.exp(-0.5 * ((grelha[:, None] - valores[None, :]) / h) ** 2)
        return nucleos.sum(axis=1) / (len(valores) * h * np.sqrt(2 * np.pi))

    fig, eixo = plt.subplots(figsize=(10, 5.2))
    for k, c in enumerate(variaveis):
        cor = CORES_VARIAVEIS[c]
        # Violino por trás da caixa: densidade espelhada à volta da posição da variável,
        # num tom claro da sua cor.
        valores_z = z[c].to_numpy()
        grelha_z = np.linspace(valores_z.min(), valores_z.max(), 200)
        densidade = densidade_kde(valores_z, grelha_z)
        densidade = 0.42 * densidade / densidade.max()
        rgb = np.array(matplotlib.colors.to_rgb(cor))
        eixo.fill_betweenx(grelha_z, k - densidade, k + densidade,
                           color=tuple(rgb + (1 - rgb) * 0.6) + (0.25,), linewidth=0, zorder=0)
        eixo.plot(k - densidade, grelha_z, color="#999999", alpha=0.75, linewidth=1, zorder=1)
        eixo.plot(k + densidade, grelha_z, color="#999999", alpha=0.75, linewidth=1, zorder=1)
        eixo.boxplot([z[c]], positions=[k], widths=0.3, whis=1.5, patch_artist=True, zorder=2,
                     boxprops=dict(facecolor=cor + "33", edgecolor=cor, linewidth=1.5),
                     medianprops=dict(color=cor, linewidth=2.5),
                     whiskerprops=dict(color=cor, linewidth=1.5),
                     capprops=dict(color=cor, linewidth=1.5),
                     flierprops=dict(marker="o", markersize=4, markerfacecolor="none",
                                     markeredgecolor=cor, alpha=0.6))
        eixo.scatter([k], [z[c].mean()], marker="D", s=40, color="#191919",
                     edgecolor="white", linewidth=1.5, zorder=3)

    eixo.set_xticks(range(len(variaveis)),
                    [f"{c}\n{NOMES_VARIAVEIS[c]}" if c != "PE" else "PE\nProdução de energia"
                     for c in variaveis], fontsize=9, color="#191919")
    eixo.axhline(0, color="#999999", linewidth=1, linestyle="--", zorder=0)
    eixo.set_xlim(-0.5, len(variaveis) - 0.5)   # meio espaço nas margens, um espaço entre variáveis
    eixo.set_ylim(limite_y)
    eixo.set_ylabel("valor padronizado z (μ e σ do treino)", color="#666666", fontsize=10)
    for lado in ("top", "right"):
        eixo.spines[lado].set_visible(False)
    for lado in ("bottom", "left"):
        eixo.spines[lado].set_color("#666666")
    eixo.tick_params(axis="y", colors="#666666", labelsize=9)
    eixo.tick_params(axis="x", length=0)
    eixo.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    eixo.set_axisbelow(True)
    eixo.set_title(f"Boxplot combinado do conjunto de {nome.lower()}", loc="center",
                   fontsize=13.8, color="#191919", fontweight="bold", pad=14)

    # Por baixo: tamanho, proporção e, para cada variável, média e desvio-padrão
    # na unidade original (rótulo em negrito, valor normal).
    linhas = [[("tamanho:", f"{len(indices)} observações"),
               ("proporção:", f"{len(indices) / n:.0%} de {n}"),
               ("variáveis:", "5")]]
    for c in variaveis:
        linhas.append([(f"{c}:", f"média {dados[c].mean():.2f} {UNIDADES[c]}"),
                       ("", f"mediana {dados[c].median():.2f}"),
                       ("", f"desvio-padrão {dados[c].std(ddof=0):.2f}"),
                       ("", f"mín {dados[c].min():.2f}"), ("", f"máx {dados[c].max():.2f}")])
    # Em cada linha, o mesmo espaço entre os elementos e meio espaço nas margens.
    legenda = [texto_rotulo_valor("", t, tamanho=9) for t in
               ("◆ média", "━ mediana", "○ outlier", "violino: distribuição",
                "- - -  média do treino (z = 0)")]
    y_linha = -0.2
    for elementos in [[texto_rotulo_valor(rotulo, valor) for rotulo, valor in pares]
                      for pares in linhas] + [legenda]:
        y_linha = linha_distribuida(eixo, elementos, y_linha)
    guardar_e_mostrar(f"boxplots/04_boxplot_combinado_{numero + 1}_{chave}")


# %% Conclusões da divisão dos dados


# %% [ARTUR] A4. Padronização e matriz X̃


# %%
mu_train = X_train.mean()
print(mu_train, "\n")


sigma_train = X_train.std(ddof=0)
print(sigma_train)


# %%
X_train_padro = ((X_train - mu_train) /sigma_train)
print(X_train_padro.round(4))


# %%
X_valid_padro = (X_valid - mu_train) / sigma_train
X_test_padro = (X_test - mu_train) / sigma_train


print("Médias do treino:")
print(X_train_padro.mean().round(4))
print("Desvios do treino:")
print(X_train_padro.std(ddof=0).round(4), "\n")

print("Médias da validação:")
print(X_valid_padro.mean().round(4))
print("Médias do teste:")
print(X_test_padro.mean().round(4))


# %%
def adicionar_uns(X):
    n_linhas = len(X)
    coluna_uns = np.ones((n_linhas, 1))
    X_np = X.to_numpy()
    return np.hstack([coluna_uns, X_np])


Xtil_train_bruto = adicionar_uns(X_train)
Xtil_valid_bruto = adicionar_uns(X_valid)
Xtil_test_bruto = adicionar_uns(X_test)

Xtil_train_padro = adicionar_uns(X_train_padro)
Xtil_valid_padro = adicionar_uns(X_valid_padro)
Xtil_test_padro = adicionar_uns(X_test_padro)


# %%
print(Xtil_train_bruto.shape, Xtil_valid_bruto.shape, Xtil_test_bruto.shape)
print(Xtil_train_padro.shape, Xtil_valid_padro.shape, Xtil_test_padro.shape)

print("\n", Xtil_train_padro[:3].round(4))


# %%
y_train_np = y_train.to_numpy()
y_valid_np = y_valid.to_numpy()
y_test_np = y_test.to_numpy()

print(y_train_np.shape, y_valid_np.shape, y_test_np.shape)
print(y_train_np[:3])


# %% Conclusões da padronização e da matriz X̃


# %% [ARTUR] A5. Fundamentação teórica


# %% Alínea 5. Consequências da convexidade


# %% [ARTUR] A6. Solução de referência θ*


# %%
Q, R = np.linalg.qr(Xtil_train_padro)

print(Q.shape, R.shape)
print(R.round(4))


# %%
decomp_qr = Q @ R

if np.array_equal(decomp_qr, Xtil_train_padro):
    print("Com array equal as matrizes são iguais \n")
else:
    print("Com array equal as matrizes não são iguais \n")

if np.allclose(decomp_qr, Xtil_train_padro): #verifica se os elementos são iguais com uma pequena tolerância de erro
    print("Com all close as matrizes são iguais \n")
else:
    print("Com all close as matrizes não são iguais \n")


diferenca = decomp_qr - Xtil_train_padro  
erro_absoluto = np.abs(diferenca)         
erro_maximo = np.max(erro_absoluto)          
print("Maior erro entre Q@R e X̃:", erro_maximo)


# %% Verificação da decomposição QR


# %%
#R_theta = Q^t*y

Qt_y = Q.T @ y_train_np
print(Qt_y.shape)
print(Qt_y.round(4))


# %% Lado direito do sistema


# %%
theta_ref_padro = np.linalg.solve(R, Qt_y)
print(theta_ref_padro.round(4))


# %%
# lstsq resolve os mínimos quadrados por outro método (SVD); se der o mesmo θ* que o QR, a referência fica confirmada
resultado_lstsq = np.linalg.lstsq(Xtil_train_padro, y_train_np, rcond=None)

theta_lstsq = resultado_lstsq[0]          # a solução θ
soma_residuos = resultado_lstsq[1]        # soma dos resíduos ao quadrado
rank = resultado_lstsq[2]                # nº de colunas independentes
valores_singulares = resultado_lstsq[3]   # valores singulares de X̃

print("θ* com lstsq:", theta_lstsq.round(4), "\n")
print("Rank de X̃:", rank)
print("Igual ao θ* do QR?", np.allclose(theta_ref_padro, theta_lstsq))


# %% Cálculo e verificação de θ\*


# %%
# Verificação da decomposição QR
print("QᵀQ = I?           ", np.allclose(Q.T @ Q, np.eye(5)))
print("R triangular sup.? ", np.allclose(R, np.triu(R)))
print("QR = X̃?            ", np.allclose(Q @ R, Xtil_train_padro), "\n") # Dupla Verificação

# Gradiente no θ* (deve ser praticamente zero)
N = len(y_train_np)
residuos = Xtil_train_padro @ theta_ref_padro - y_train_np
gradiente = Xtil_train_padro.T @ residuos / N

print("Gradiente em θ*:", gradiente)


# %% Verificação do QR e de θ\*


# %%
# --- Decomposição QR ---
Q_bruto, R_bruto = np.linalg.qr(Xtil_train_bruto)
print(Q_bruto.shape, R_bruto.shape)
print(R_bruto.round(4), "\n")

# --- Verificar Q·R = X̃ e o tamanho do erro ---
decomp_qr_bruto = Q_bruto @ R_bruto
erro_maximo_bruto = np.max(np.abs(decomp_qr_bruto - Xtil_train_bruto))

print("QᵀQ = I?           ", np.allclose(Q_bruto.T @ Q_bruto, np.eye(5)))
print("R triangular sup.? ", np.allclose(R_bruto, np.triu(R_bruto)))
print("QR = X̃?            ", np.allclose(decomp_qr_bruto, Xtil_train_bruto))
print("Maior erro entre Q@R e X̃ bruto:", erro_maximo_bruto, "\n")

# --- Lado direito do sistema e resolução de Rθ = Qᵀy ---
Qt_y_bruto = Q_bruto.T @ y_train_np
theta_ref_bruto = np.linalg.solve(R_bruto, Qt_y_bruto)
print("θ* bruto (QR):   ", theta_ref_bruto.round(4))

# --- Confirmar com lstsq ---
# lstsq resolve os mínimos quadrados por outro método (SVD); se der o mesmo θ* que o QR, a referência fica confirmada
resultado_lstsq_bruto = np.linalg.lstsq(Xtil_train_bruto, y_train_np, rcond=None)

theta_lstsq_bruto = resultado_lstsq_bruto[0]          # a solução θ
soma_residuos_bruto = resultado_lstsq_bruto[1]        # soma dos resíduos ao quadrado
rank_bruto = resultado_lstsq_bruto[2]                 # nº de colunas independentes
valores_singulares_bruto = resultado_lstsq_bruto[3]   # valores singulares de X̃

print("θ* bruto (lstsq):", theta_lstsq_bruto.round(4))
print("Rank de X̃ bruto:", rank_bruto)
print("Igual ao θ* do QR?", np.allclose(theta_ref_bruto, theta_lstsq_bruto), "\n")

# --- Gradiente no θ* (deve ser praticamente zero) ---
residuos_bruto = Xtil_train_bruto @ theta_ref_bruto - y_train_np
gradiente_bruto = Xtil_train_bruto.T @ residuos_bruto / N
print("Gradiente em θ*:", gradiente_bruto)


# %%
H_padro = Xtil_train_padro.T @ Xtil_train_padro / N
H_bruto = Xtil_train_bruto.T @ Xtil_train_bruto / N

valores_proprios_padro = np.linalg.eigvalsh(H_padro)
valores_proprios_bruto = np.linalg.eigvalsh(H_bruto)

print("Padronizado:", valores_proprios_padro)
print("Bruto:      ", valores_proprios_bruto)


# %%
# Número de condição: κ = λmax / λmin  (eigvalsh ordena do menor para o maior: [0] = λmin, [-1] = λmax)

kappa_padro = valores_proprios_padro[-1] / valores_proprios_padro[0]
kappa_bruto = valores_proprios_bruto[-1] / valores_proprios_bruto[0]

print(f"κ padronizado: {kappa_padro:.2f}")
print(f"κ bruto:       {kappa_bruto:.3e}")


# %% Valores próprios da Hessiana e número de condição


# %%
from mpl_toolkits.mplot3d import Axes3D  # ativa os gráficos 3D do Matplotlib


def custo_J(theta, Xtil, y):
    residuos = Xtil @ theta - y
    return np.sum(residuos ** 2) / (2 * len(y))


def corte_J(Xtil, y, theta_ref, largura_b, largura_ap, n_pontos=60):
    # Grelha de valores de b e w_AP à volta do θ*
    valores_b = np.linspace(theta_ref[0] - largura_b, theta_ref[0] + largura_b, n_pontos)
    valores_ap = np.linspace(theta_ref[3] - largura_ap, theta_ref[3] + largura_ap, n_pontos)
    B, AP = np.meshgrid(valores_b, valores_ap)

    # Calcular J em cada ponto, com w_AT, w_V e w_RH fixos no θ*
    Z = np.zeros_like(B)
    for i in range(n_pontos):
        for j in range(n_pontos):
            theta = theta_ref.copy()
            theta[0] = B[i, j]   # b
            theta[3] = AP[i, j]  # w_AP
            Z[i, j] = custo_J(theta, Xtil, y)

    return B, AP, Z


versoes = [
    ("Sem padronização", "sem_padronizacao", Xtil_train_bruto, theta_ref_bruto, 300, 0.3),
    ("Com padronização", "com_padronizacao", Xtil_train_padro, theta_ref_padro, 20, 20),
]

# Quatro gráficos: superfície e curvas de nível, sem e com padronização.
for titulo, chave, Xtil, theta_ref, largura_b, largura_ap in versoes:
    B, AP, Z = corte_J(Xtil, y_train_np, theta_ref, largura_b, largura_ap)

    # Superfície em ℝ³
    fig = plt.figure(figsize=(7, 6))
    ax3d = fig.add_subplot(projection="3d")
    ax3d.plot_surface(B, AP, Z, cmap="viridis", linewidth=0, antialiased=True)
    ax3d.set_title(f"Superfície de J {titulo.lower()}", fontsize=13.8, color="#191919",
                   fontweight="bold")
    for nome_eixo, rotulo in (("x", "b"), ("y", "w_AP"), ("z", "J")):
        getattr(ax3d, f"set_{nome_eixo}label")(rotulo, color="#666666", fontsize=10)
    ax3d.tick_params(colors="#666666", labelsize=8.5)
    for eixo_3d in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
        eixo_3d.pane.set_facecolor("#ffffff")
        eixo_3d.pane.set_edgecolor("#e6e6e6")
        eixo_3d._axinfo["grid"]["color"] = "#e6e6e6"
    guardar_e_mostrar(f"surfaces/05_superficie_{chave}")

    # Curvas de nível (a mesma superfície vista de cima)
    fig, ax2d = plt.subplots(figsize=(7, 5.6))
    curvas = ax2d.contour(B, AP, Z, levels=20, cmap="viridis", linewidths=1.1)
    ax2d.scatter([theta_ref[0]], [theta_ref[3]], marker="*", s=220, color="#191919",
                 edgecolor="white", linewidth=1, zorder=3, label="θ*")
    aplicar_tema(ax2d, f"Curvas de nível de J {titulo.lower()}", "b", "w_AP", grelha=False)
    barra = fig.colorbar(curvas, ax=ax2d)
    barra.set_label("J", color="#666666")
    barra.ax.tick_params(colors="#666666", labelsize=9)
    barra.outline.set_edgecolor("#e6e6e6")
    plt.tight_layout()
    guardar_e_mostrar(f"surfaces/05_curvas_de_nivel_{chave}")


# %% Visualização de J em ℝ³


# %% Conclusões da solução de referência e do condicionamento


# %% [ARTUR] A7. Implementação de GD, SGD e mini-batch


# %%
def gradiente_J(theta, Xtil, y):
    N = len(y)                        # nº de linhas recebidas (todas, ou só as de um mini-batch)
    residuos = Xtil @ theta - y       # r = X̃θ − y
    return Xtil.T @ residuos / N      # ∇J = X̃ᵀr / N

print("Fundo do vale", gradiente_J(theta_ref_padro, Xtil_train_padro, y_train_np), "\n")
print("Ponto de Partida", gradiente_J(np.zeros(5), Xtil_train_padro, y_train_np))


# %%
# Cortes de J em θ = 0: mexe-se num parâmetro de cada vez, com os outros fixos em 0
nomes = ["b", "w_AT", "w_V", "w_AP", "w_RH"]
theta0 = np.zeros(5)
J0 = custo_J(theta0, Xtil_train_padro, y_train_np)
grad0 = gradiente_J(theta0, Xtil_train_padro, y_train_np)
H_diag = np.diag(H_padro)                        # curvatura de cada corte (= 1 nos dados padronizados)

for k in range(5):
    # Um gráfico por parâmetro
    fig, eixo = plt.subplots(figsize=(6, 4.5))
    t_min = -grad0[k] / H_diag[k]                # mínimo deste corte
    largura = max(abs(t_min) * 1.3, 30)
    valores_t = np.linspace(-largura * 0.15, largura, 200) if t_min > 0 else np.linspace(-largura, largura * 0.15, 200)

    delta_J = []
    for t in valores_t:
        theta = theta0.copy()
        theta[k] = t                             # só o parâmetro k muda
        delta_J.append(custo_J(theta, Xtil_train_padro, y_train_np) - J0)

    eixo.plot(valores_t, delta_J, color=CORES_SERIES[0], linewidth=2, label="ΔJ")
    eixo.plot(valores_t, grad0[k] * valores_t, "--", color=CORES_SERIES[1], linewidth=1.5,
              label="tangente em 0")
    eixo.scatter([t_min], [-(grad0[k] ** 2) / (2 * H_diag[k])], color=CORES_SERIES[2], s=45,
                 edgecolor="white", linewidth=1, zorder=3, label="mínimo")
    eixo.scatter([0], [0], marker="D", color="#191919", s=40, edgecolor="white", linewidth=1,
                 zorder=3, label="ponto de partida (θ = 0)")
    eixo.set_ylim(-(grad0[k] ** 2) / (2 * H_diag[k]) * 1.15, max(delta_J))
    aplicar_tema(eixo, f"{nomes[k]}: gradiente = {grad0[k]:.2f}", nomes[k], "ΔJ = J(θ) − J(0)",
                 grelha="major")
    plt.tight_layout()
    guardar_e_mostrar(f"line_charts/06_{nomes[k].lower()}")


# %% Cortes de J no ponto de partida θ = 0


# %%
def inicializar_theta(tipo, n_parametros, semente):
    rng = np.random.default_rng(semente)                # mesma semente → mesmo θ₀
    if tipo == "zeros":
        return np.zeros(n_parametros)
    elif tipo == "pequena":
        return rng.normal(0, 0.01, size=n_parametros)   # média 0, desvio-padrão 0.01
    elif tipo == "grande":
        return rng.normal(0, 100, size=n_parametros)    # média 0, desvio-padrão 100
    else:
        raise ValueError("tipo tem de ser 'zeros', 'pequena' ou 'grande'")

print("Inicializar c/ 0s:", inicializar_theta("zeros", 5, 0), "\n")
print("Inicializar c/ pequena:",inicializar_theta("pequena", 5, 0), "\n")
print("Inicializar c/ grande:", inicializar_theta("grande", 5, 0))


# %%
# Versão de validação: GD simples, só com η e número de épocas.
# Serve para confirmar que o GD chega a θ*. A função final é a da célula 63.
def treinar_gd(Xtil, y, eta, max_epocas, theta_inicial):
    theta = theta_inicial.copy()
    historico_J = [custo_J(theta, Xtil, y)] # lista de valores de J (J = MSE/2)

    for epoca in range(max_epocas):
        grad = gradiente_J(theta, Xtil, y)
        theta = theta - eta * grad
        historico_J.append(custo_J(theta, Xtil, y)) # valor de J

    return theta, historico_J


theta0 = inicializar_theta("zeros", 5, 0)
theta_final, historico_J = treinar_gd(Xtil_train_padro, y_train_np, eta=0.5, max_epocas=200, theta_inicial=theta0)

print("θ final:", theta_final.round(4))
print("θ*:     ", theta_ref_padro.round(4))

if np.allclose(theta_final, theta_ref_padro, rtol=1e-3, atol=1e-3):
    print("Valores quase idênticos entre o Gradient Descent e a Solução de Referência \n")
else:
    print("Avaliar re-teste \n")


print("‖θ − θ*‖:", np.linalg.norm(theta_final - theta_ref_padro), "\n")
print("J inicial:", historico_J[0], " J final:", historico_J[-1])


# %% Primeiro teste do gradiente descendente (lote completo)


# %%
# Versão de validação: GD, SGD e mini-batch numa só função, ainda sem critérios de paragem.
# Serve para uma primeira comparação. A função final é a da célula 63.
def treinar_mix_gd_s_criterios(Xtil, y, eta, max_epocas, theta_inicial, B, embaralhar=True, semente=0):
    rng = np.random.default_rng(semente)
    N = len(y)
    theta = theta_inicial.copy()
    historico_J = [custo_J(theta, Xtil, y)]
    n_atualizacoes = 0

    for epoca in range(max_epocas):
        if embaralhar:
            ordem = rng.permutation(N)
        else:
            ordem = np.arange(N) #organiza os indíces

        for inicio in range (0, N, B):
            idx = ordem[inicio:inicio + B]
            grad = gradiente_J(theta, Xtil[idx], y[idx])
            theta = theta - eta * grad
            n_atualizacoes += 1

        historico_J.append(custo_J(theta, Xtil, y)) 

    return theta, historico_J, n_atualizacoes



N_treino = len(y_train_np)
theta0 = inicializar_theta("zeros", 5, 0)

testes = [
    ("GD",         N_treino),
    ("Mini-batch", 32),
    ("SGD",        1),
]

for nome, tamanho_lote in testes:
    inicio = time.time()

    theta_final, historico_J, n_atualizacoes = treinar_mix_gd_s_criterios(
        Xtil_train_padro,
        y_train_np,
        eta=0.01,
        max_epocas=20,
        theta_inicial=theta0,
        B=tamanho_lote,
        embaralhar=True,
        semente=0,
    )

    tempo = time.time() - inicio
    distancia = np.linalg.norm(theta_final - theta_ref_padro)

    print(f"--- {nome} (B = {tamanho_lote}) ---")
    print(f"Atualizações: {n_atualizacoes}")
    print(f"J final:      {historico_J[-1]:.4f}")
    print(f"‖θ − θ*‖:     {distancia:.4f}")
    print(f"Tempo:        {tempo:.2f} s")
    print()


# %% Teste da função de treino com mini-batches


# %% [ARTUR] A8. Critérios de paragem e métricas


# %%
def treinar_mix_gd_c_criterios(Xtil, y, eta, max_epocas, 
theta_inicial, B, embaralhar=True, semente=0, tolerancia_J=None, 
tolerancia_gradiente=None, Xtil_validacao=None, y_validacao=None, decaimento=0.0,
historico_por_atualizacao=None, registar_cada=100):
    # historico_por_atualizacao: lista opcional. Se for dada, a função junta-lhe
    # (número de atualizações, J no treino) de registar_cada em registar_cada atualizações.
    # Serve para desenhar J por atualização com pontos reais, e não só um por época.

    rng = np.random.default_rng(semente)
    N = len(y)
    theta = theta_inicial.copy()
    historico_J = [custo_J(theta, Xtil, y)]
    n_atualizacoes = 0
    motivo_paragem = "máximo de épocas"

    # O cronómetro só conta as atualizações de θ.
    # O cálculo de J e da validação no fim de cada época fica de fora.
    tempo_atualizacoes = 0.0
    historico_tempo = [0.0]
    if historico_por_atualizacao is not None:
        historico_por_atualizacao.append((0, historico_J[0]))
    historico_J_validacao = []
    if Xtil_validacao is not None:
        historico_J_validacao.append(custo_J(theta, Xtil_validacao, y_validacao))

    for epoca in range(max_epocas):
        eta_epoca = eta / (1 + decaimento * epoca)

        if embaralhar:
            ordem = rng.permutation(N)
        else:
            ordem = np.arange(N)

        inicio_bloco = time.perf_counter()
        for inicio in range(0, N, B):
            idx = ordem[inicio:inicio + B]
            grad = gradiente_J(theta, Xtil[idx], y[idx])
            theta = theta - eta_epoca * grad
            n_atualizacoes += 1

            if historico_por_atualizacao is not None and n_atualizacoes % registar_cada == 0:
                # O cálculo de J fica fora do cronómetro.
                tempo_atualizacoes += time.perf_counter() - inicio_bloco
                J_neste_ponto = custo_J(theta, Xtil, y)
                historico_por_atualizacao.append((n_atualizacoes, J_neste_ponto))
                inicio_bloco = time.perf_counter()
        tempo_atualizacoes += time.perf_counter() - inicio_bloco

        J_anterior = historico_J[-1]
        J_atual = custo_J(theta, Xtil, y)
        historico_J.append(J_atual)

        historico_tempo.append(tempo_atualizacoes)
        if Xtil_validacao is not None:
            historico_J_validacao.append(custo_J(theta, Xtil_validacao, y_validacao))

        if tolerancia_J is not None:
            variacao_J = abs(J_atual - J_anterior)
            if variacao_J < tolerancia_J:
                motivo_paragem = "variação de J"
                break

        if tolerancia_gradiente is not None:
            gradiente_completo = gradiente_J(theta, Xtil, y)
            norma_gradiente = np.linalg.norm(gradiente_completo)
            if norma_gradiente < tolerancia_gradiente:
                motivo_paragem = "norma do gradiente"
                break

    return theta, historico_J, n_atualizacoes, motivo_paragem, historico_tempo, historico_J_validacao


# %%
theta0 = inicializar_theta("zeros", 5, 0)
N_treino = len(y_train_np)

testes_paragem = [
    ("Teste 1: só variação de J",      1e-6, None),
    ("Teste 2: só norma do gradiente", None, 1e-3),
    ("Teste 3: sem critérios",         None, None),
]

for nome, tol_J, tol_gradiente in testes_paragem:
    theta_final, historico_J, n_atualizacoes, motivo_paragem, historico_tempo, historico_J_validacao = treinar_mix_gd_c_criterios(
        Xtil_train_padro,
        y_train_np,
        eta=0.5,
        max_epocas=1000,
        theta_inicial=theta0,
        B=N_treino,
        embaralhar=True,
        semente=0,
        tolerancia_J=tol_J,
        tolerancia_gradiente=tol_gradiente,
    )

    epocas_feitas = len(historico_J) - 1
    distancia = np.linalg.norm(theta_final - theta_ref_padro)

    print(f"--- {nome} ---")
    print(f"Motivo da paragem: {motivo_paragem}")
    print(f"Épocas feitas:     {epocas_feitas}")
    print(f"J final:           {historico_J[-1]:.6f}")
    print(f"‖θ − θ*‖:          {distancia:.6f}")
    print()


# %% Critérios de paragem · Registos e decaimento da taxa de aprendizagem


# %%
def metricas(theta, Xtil, y, theta_ref):
    previsoes = Xtil @ theta
    residuos = previsoes - y

    mse = np.mean(residuos ** 2)
    rmse = np.sqrt(mse)

    soma_quadrados_residuos = np.sum(residuos ** 2)
    soma_quadrados_total = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - soma_quadrados_residuos / soma_quadrados_total

    distancia_theta_ref = np.linalg.norm(theta - theta_ref)

    resultado = {
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "distancia_theta_ref": distancia_theta_ref,
    }
    return resultado


# %%
metricas_treino = metricas(theta_ref_padro, Xtil_train_padro, y_train_np, theta_ref_padro)
metricas_validacao = metricas(theta_ref_padro, Xtil_valid_padro, y_valid_np, theta_ref_padro)

tabela_metricas = pd.DataFrame(
    [metricas_treino, metricas_validacao],
    index=["Treino", "Validação"],
)

print(tabela_metricas.round(4))


# %% Métricas de avaliação


# %%
theta0 = inicializar_theta("zeros", 5, 0)
N_treino = len(y_train_np)

# (nome, B, eta, máximo de épocas)
configuracoes = [
    ("GD",         N_treino, 0.5,   1000),
    ("Mini-batch", 32,       0.05,  200),
    ("SGD",        1,        0.005, 30),
]

linhas_tabela = []

for nome, tamanho_lote, taxa, epocas_maximas in configuracoes:
    theta_final, historico_J, n_atualizacoes, motivo_paragem, historico_tempo, historico_J_validacao = treinar_mix_gd_c_criterios(
        Xtil_train_padro,
        y_train_np,
        eta=taxa,
        max_epocas=epocas_maximas,
        theta_inicial=theta0,
        B=tamanho_lote,
        embaralhar=True,
        semente=0,
        tolerancia_J=1e-6,
        tolerancia_gradiente=1e-3,
        Xtil_validacao=Xtil_valid_padro,
        y_validacao=y_valid_np,
    )

    metricas_validacao = metricas(theta_final, Xtil_valid_padro, y_valid_np, theta_ref_padro)

    linha = {
        "Algoritmo": nome,
        "Motivo da paragem": motivo_paragem,
        "Épocas": len(historico_J) - 1,
        "Atualizações": n_atualizacoes,
        "Tempo (s)": historico_tempo[-1],
        "J treino": historico_J[-1],
        "RMSE validação": metricas_validacao["RMSE"],
        "R2 validação": metricas_validacao["R2"],
        "‖θ − θ*‖": metricas_validacao["distancia_theta_ref"],
    }
    linhas_tabela.append(linha)

tabela_9a = pd.DataFrame(linhas_tabela)
print(tabela_9a.round(4))


# %%
theta0_bruto = inicializar_theta("zeros", 5, 0)

theta_final_bruto, historico_J_bruto, n_atualizacoes_bruto, motivo_bruto, historico_tempo_bruto, historico_J_validacao_bruto = treinar_mix_gd_c_criterios(
    Xtil_train_bruto,
    y_train_np,
    eta=0.01,
    max_epocas=10,
    theta_inicial=theta0_bruto,
    B=len(y_train_np),
    embaralhar=True,
    semente=0,
)

for numero_epoca, valor_J in enumerate(historico_J_bruto):
    print(f"Época {numero_epoca}: J = {valor_J:.3e}")


# %%
theta0 = inicializar_theta("zeros", 5, 0)

# (nome, decaimento)
versoes_sgd = [
    ("SGD com η constante",   0.0),
    ("SGD com decaimento 0.2", 0.2),
]

linhas_tabela_9c = []

for nome, valor_decaimento in versoes_sgd:
    theta_final, historico_J, n_atualizacoes, motivo_paragem, historico_tempo, historico_J_validacao = treinar_mix_gd_c_criterios(
        Xtil_train_padro,
        y_train_np,
        eta=0.005,
        max_epocas=30,
        theta_inicial=theta0,
        B=1,
        embaralhar=True,
        semente=0,
        tolerancia_J=1e-6,
        tolerancia_gradiente=1e-3,
        Xtil_validacao=Xtil_valid_padro,
        y_validacao=y_valid_np,
        decaimento=valor_decaimento,
    )

    metricas_validacao = metricas(theta_final, Xtil_valid_padro, y_valid_np, theta_ref_padro)

    linha = {
        "Versão": nome,
        "Épocas": len(historico_J) - 1,
        "J treino": historico_J[-1],
        "RMSE validação": metricas_validacao["RMSE"],
        "‖θ − θ*‖": metricas_validacao["distancia_theta_ref"],
    }
    linhas_tabela_9c.append(linha)

tabela_9c = pd.DataFrame(linhas_tabela_9c)
print(tabela_9c.round(4))


# %% Síntese da implementação (A7 e A8)


# %% Objetos usados na Parte B


# %% Parte B: experiências


# %% [LUAN] B1. Taxa de aprendizagem (com e sem padronização)


# %%
# Infraestrutura partilhada por B1–B6: fixa as sementes e define treinar_e_resumir,
# que corre uma configuração e devolve o resumo numérico e as trajetórias para os gráficos.
import warnings
warnings.filterwarnings("ignore", message="overflow encountered in power")

SEMENTES = [0, 1, 2, 3, 4]
N_treino = len(y_train_np)

rmse_referencia_validacao = metricas(
    theta_ref_padro,
    Xtil_valid_padro,
    y_valid_np,
    theta_ref_padro,
)["RMSE"]

print("Linhas de treino (N_treino):", N_treino)
print("Sementes das experiências aleatórias:", SEMENTES)
print("RMSE de validação da referência θ*:", round(rmse_referencia_validacao, 4), "MW")


def treinar_e_resumir(
    Xtil_treino,
    Xtil_validacao,
    theta_referencia,
    eta,
    B,
    max_epocas,
    theta_inicial,
    semente=0,
    decaimento=0.0,
    tolerancia_J=1e-6,
    tolerancia_gradiente=1e-3,
    registar_cada=None,
):
    # registar_cada: se for um número, guarda J no treino de registar_cada em registar_cada
    # atualizações, para o gráfico de J por atualização. None deixa tudo como antes.
    if registar_cada is not None:
        historico_por_atualizacao = []
    else:
        historico_por_atualizacao = None

    theta_final, historico_J, n_atualizacoes, motivo_paragem, historico_tempo, historico_J_validacao = treinar_mix_gd_c_criterios(
        Xtil_treino,
        y_train_np,
        eta=eta,
        max_epocas=max_epocas,
        theta_inicial=theta_inicial,
        B=B,
        embaralhar=True,
        semente=semente,
        tolerancia_J=tolerancia_J,
        tolerancia_gradiente=tolerancia_gradiente,
        Xtil_validacao=Xtil_validacao,
        y_validacao=y_valid_np,
        decaimento=decaimento,
        historico_por_atualizacao=historico_por_atualizacao,
        registar_cada=registar_cada if registar_cada is not None else 100,
    )

    metricas_validacao = metricas(theta_final, Xtil_validacao, y_valid_np, theta_referencia)

    return {
        "theta_final": theta_final,
        "epocas": len(historico_J) - 1,
        "n_atualizacoes": n_atualizacoes,
        "motivo_paragem": motivo_paragem,
        "tempo": historico_tempo[-1],
        "J_final": historico_J[-1],
        "RMSE_validacao": metricas_validacao["RMSE"],
        "R2_validacao": metricas_validacao["R2"],
        "distancia_theta_ref": metricas_validacao["distancia_theta_ref"],
        "historico_J": historico_J,
        "historico_J_validacao": historico_J_validacao,
        "historico_tempo": historico_tempo,
        "historico_por_atualizacao": historico_por_atualizacao,
    }


# %%
# B1 · taxa de aprendizagem por variante (dados padronizados). As grelhas atravessam de
# propósito o limite η < 2/λmax ≈ 0,821; as tolerâncias ficam desligadas para ver a
# trajetória completa num número fixo de épocas. O mini-batch e o SGD correm cada η
# com as 5 sementes; o GD corre uma vez, porque não depende da semente.
theta0_B1 = inicializar_theta("zeros", 5, 0)

variantes_B1 = [
    # (nome, B, máx. épocas, taxas)
    ("GD",         N_treino, 300, [0.001, 0.01, 0.1, 0.5, 0.8, 1.0]),
    ("Mini-batch", 32,        60, [0.001, 0.01, 0.05, 0.1, 0.2]),
    ("SGD",        1,         30, [0.0001, 0.001, 0.005, 0.01, 0.05]),
]

historicos_B1 = {}
linhas_B1 = []

for nome, tamanho_lote, epocas_maximas, taxas in variantes_B1:
    historicos_B1[nome] = {}
    if tamanho_lote == N_treino:
        sementes_desta_variante = [0]
    else:
        sementes_desta_variante = SEMENTES

    for taxa in taxas:
        resumos_sementes = []
        for semente in sementes_desta_variante:
            with np.errstate(all="ignore"):
                resumo = treinar_e_resumir(
                    Xtil_treino=Xtil_train_padro,
                    Xtil_validacao=Xtil_valid_padro,
                    theta_referencia=theta_ref_padro,
                    eta=taxa,
                    B=tamanho_lote,
                    max_epocas=epocas_maximas,
                    theta_inicial=theta0_B1,
                    semente=semente,
                    tolerancia_J=None,
                    tolerancia_gradiente=None,
                )
            resumos_sementes.append(resumo)

        # Curva média das sementes, para o gráfico da célula seguinte.
        with np.errstate(all="ignore"):
            historicos_sementes = np.array([resumo["historico_J"] for resumo in resumos_sementes], dtype=float)
            historicos_B1[nome][taxa] = historicos_sementes.mean(axis=0)

        J_inicial = resumos_sementes[0]["historico_J"][0]
        J_finais = np.array([resumo["J_final"] for resumo in resumos_sementes], dtype=float)
        rmse_validacao = np.array([resumo["RMSE_validacao"] for resumo in resumos_sementes], dtype=float)
        distancias = np.array([resumo["distancia_theta_ref"] for resumo in resumos_sementes], dtype=float)
        divergiu = (not np.all(np.isfinite(J_finais))) or np.any(J_finais > J_inicial)
        with np.errstate(all="ignore"):
            linhas_B1.append({
                "Variante": nome,
                "η": taxa,
                "Sementes": len(sementes_desta_variante),
                "Épocas": resumos_sementes[0]["epocas"],
                "J final (média)": J_finais.mean(),
                "RMSE val (média)": rmse_validacao.mean(),
                "RMSE val (desvio)": rmse_validacao.std(),
                "‖θ − θ*‖ (média)": distancias.mean(),
                "‖θ − θ*‖ (desvio)": distancias.std(),
                "Estado": "diverge" if divergiu else "converge",
            })

tabela_B1 = pd.DataFrame(linhas_B1)
print("Varrimento da taxa de aprendizagem (dados padronizados, θ0 = 0; mini-batch e SGD: média de 5 sementes)")
print(tabela_B1.round(4))


# %%
# Trajetórias de J por época, uma subfigura por variante, com escala
# logarítmica no eixo de J. No mini-batch e no SGD, cada curva é a média das 5
# sementes. As taxas que divergem aparecem a tracejado.
# Um gráfico por variante.
for nome, tamanho_lote, epocas_maximas, taxas in variantes_B1:
    figura_B1, eixo = plt.subplots(figsize=(7, 4.8))
    for i, taxa in enumerate(taxas):
        historico = np.array(historicos_B1[nome][taxa], dtype=float)
        finito = np.isfinite(historico)
        divergiu = (not np.isfinite(historico[-1])) or (historico[-1] > historico[0])
        eixo.plot(
            np.arange(len(historico))[finito],
            historico[finito],
            linestyle="--" if divergiu else "-",
            color=CORES_SERIES[i % len(CORES_SERIES)],
            linewidth=1.8,
            label=f"η = {taxa:g}" + (" (diverge)" if divergiu else ""),
        )
    eixo.set_yscale("log")
    eixo.set_ylim(5, 2e5)          # as taxas que divergem saem pelo topo
    aplicar_tema(eixo, f"{nome} (B = {tamanho_lote}): taxa de aprendizagem, dados padronizados",
                 "época", "J (treino)", legenda_loc="abaixo")
    figura_B1.tight_layout()
    guardar_e_mostrar(f"line_charts/07_taxa_aprendizagem_padronizado_{nome.lower().replace('-', '_')}")


# %%
# B1 · padronização vs dados brutos (GD). Nos brutos λmax ≈ 1,035e6, logo η < 1,9e-6:
# a taxa que converge nos padronizados explode nos brutos, e a maior taxa estável nos
# brutos quase não progride (κ ≈ 4,4e10).
theta0_B1_bruto = inicializar_theta("zeros", 5, 0)

configuracoes_padro_bruto = [
    # (rótulo, Xtil treino, Xtil validação, θ*, η)
    ("Padronizado, η = 0,5", Xtil_train_padro, Xtil_valid_padro, theta_ref_padro, 0.5),
    ("Bruto, η = 0,5",       Xtil_train_bruto, Xtil_valid_bruto, theta_ref_bruto, 0.5),
    ("Bruto, η = 1e-6",      Xtil_train_bruto, Xtil_valid_bruto, theta_ref_bruto, 1e-6),
]

historicos_padro_bruto = {}
linhas_B1_pb = []

for rotulo, Xtil_tr, Xtil_val, theta_ref, taxa in configuracoes_padro_bruto:
    with np.errstate(all="ignore"):
        resumo = treinar_e_resumir(
            Xtil_treino=Xtil_tr,
            Xtil_validacao=Xtil_val,
            theta_referencia=theta_ref,
            eta=taxa,
            B=N_treino,
            max_epocas=300,
            theta_inicial=theta0_B1_bruto,
            semente=0,
            tolerancia_J=None,
            tolerancia_gradiente=None,
        )
    historicos_padro_bruto[rotulo] = resumo["historico_J"]
    linhas_B1_pb.append({
        "Configuração": rotulo,
        "J inicial": resumo["historico_J"][0],
        "J final": resumo["J_final"],
        "RMSE validação": resumo["RMSE_validacao"],
        "‖θ − θ*‖": resumo["distancia_theta_ref"],
    })

tabela_B1_pb = pd.DataFrame(linhas_B1_pb)
print("Padronização vs dados brutos (GD, θ0 = 0, 300 épocas)")
print(tabela_B1_pb.round(4))

figura_B1pb, eixo_B1pb = plt.subplots(figsize=(7.5, 4.6))
for i, rotulo in enumerate(historicos_padro_bruto):
    historico = np.array(historicos_padro_bruto[rotulo], dtype=float)
    finito = np.isfinite(historico)
    eixo_B1pb.plot(
        np.arange(len(historico))[finito],
        historico[finito],
        marker="o" if finito.sum() <= 3 else None,
        color=CORES_SERIES[i],
        linewidth=1.8,
        label=rotulo,
    )
eixo_B1pb.set_yscale("log")
eixo_B1pb.set_ylim(5, 1e6)
aplicar_tema(eixo_B1pb, "Padronização vs dados brutos (GD, θ0 = 0)", "época", "J (treino)", legenda_loc="abaixo")
figura_B1pb.tight_layout()
guardar_e_mostrar("line_charts/08_padronizado_vs_bruto")

# Grelha de η nos dados brutos para as três variantes. O limite teórico é
# η < 2/λmax ≈ 1,9e-6; o último valor fica de propósito acima dele.
TAXAS_BRUTO = [1e-8, 1e-7, 5e-7, 1e-6, 2e-6]

variantes_bruto = [
    # (nome, B, máx. épocas): as mesmas épocas da B1 padronizada
    ("GD",         N_treino, 300),
    ("Mini-batch", 32,        60),
    ("SGD",        1,         30),
]

historicos_bruto = {}
linhas_bruto = []

for nome, tamanho_lote, epocas_maximas in variantes_bruto:
    if tamanho_lote == N_treino:
        sementes_desta_variante = [0]
    else:
        sementes_desta_variante = SEMENTES

    historicos_bruto[nome] = {}
    for taxa in TAXAS_BRUTO:
        resumos_sementes = []
        for semente in sementes_desta_variante:
            with np.errstate(all="ignore"):
                resumo = treinar_e_resumir(
                    Xtil_treino=Xtil_train_bruto,
                    Xtil_validacao=Xtil_valid_bruto,
                    theta_referencia=theta_ref_bruto,
                    eta=taxa,
                    B=tamanho_lote,
                    max_epocas=epocas_maximas,
                    theta_inicial=theta0_B1_bruto,
                    semente=semente,
                    tolerancia_J=None,
                    tolerancia_gradiente=None,
                )
            resumos_sementes.append(resumo)

        with np.errstate(all="ignore"):
            historicos_sementes = np.array([resumo["historico_J"] for resumo in resumos_sementes], dtype=float)
            historicos_bruto[nome][taxa] = historicos_sementes.mean(axis=0)

        J_inicial = resumos_sementes[0]["historico_J"][0]
        J_finais = np.array([resumo["J_final"] for resumo in resumos_sementes], dtype=float)
        rmse_validacao = np.array([resumo["RMSE_validacao"] for resumo in resumos_sementes], dtype=float)
        distancias = np.array([resumo["distancia_theta_ref"] for resumo in resumos_sementes], dtype=float)
        divergiu = (not np.all(np.isfinite(J_finais))) or np.any(J_finais > J_inicial)
        with np.errstate(all="ignore"):
            linhas_bruto.append({
                "Variante": nome,
                "η": taxa,
                "Sementes": len(sementes_desta_variante),
                "Épocas": epocas_maximas,
                "J final (média)": J_finais.mean(),
                "RMSE val (média)": rmse_validacao.mean(),
                "‖θ − θ*‖ (média)": distancias.mean(),
                "Estado": "diverge" if divergiu else "converge",
            })

tabela_bruto = pd.DataFrame(linhas_bruto)
print("Grelha de η nos dados brutos (θ0 = 0; mini-batch e SGD: média de 5 sementes)")
print(tabela_bruto.to_string(index=False))

# Um gráfico por variante.
for nome, tamanho_lote, epocas_maximas in variantes_bruto:
    figura_bruto, eixo = plt.subplots(figsize=(7, 4.8))
    for i, taxa in enumerate(TAXAS_BRUTO):
        historico = np.array(historicos_bruto[nome][taxa], dtype=float)
        finito = np.isfinite(historico)
        divergiu = (not np.isfinite(historico[-1])) or (historico[-1] > historico[0])
        eixo.plot(
            np.arange(len(historico))[finito],
            historico[finito],
            linestyle="--" if divergiu else "-",
            color=CORES_SERIES[i % len(CORES_SERIES)],
            linewidth=1.8,
            label=f"η = {taxa:g}" + (" (diverge)" if divergiu else ""),
        )
    eixo.set_yscale("log")
    eixo.set_ylim(5, 2e5)          # as taxas que divergem saem pelo topo
    aplicar_tema(eixo, f"{nome} (B = {tamanho_lote}): taxa de aprendizagem, dados brutos",
                 "época", "J (treino)", legenda_loc="abaixo")
    figura_bruto.tight_layout()
    guardar_e_mostrar(f"line_charts/09_taxa_aprendizagem_bruto_{nome.lower().replace('-', '_')}")


# %% Conclusões da taxa de aprendizagem


# %% [LUAN] B2. Dimensão do mini-batch


# %%
# B2 · dimensão do mini-batch. Mesma taxa η = 0,01 e mesmas épocas para isolar o efeito
# do lote; tolerâncias desligadas para que todas corram as mesmas épocas. 5 sementes
# (o GD é determinista).
theta0_B2 = inicializar_theta("zeros", 5, 0)

ETA_B2 = 0.01
EPOCAS_B2 = 100

tamanhos_lote_B2 = [
    # (rótulo, B)
    ("SGD (B = 1)",        1),
    ("Mini-batch B = 8",   8),
    ("Mini-batch B = 32",  32),
    ("Mini-batch B = 128", 128),
    ("GD (B = N)",         N_treino),
]

historicos_B2 = {}
linhas_B2 = []

for rotulo, tamanho_lote in tamanhos_lote_B2:
    resumos_sementes = []
    for semente in SEMENTES:
        resumo = treinar_e_resumir(
            Xtil_treino=Xtil_train_padro,
            Xtil_validacao=Xtil_valid_padro,
            theta_referencia=theta_ref_padro,
            eta=ETA_B2,
            B=tamanho_lote,
            max_epocas=EPOCAS_B2,
            theta_inicial=theta0_B2,
            semente=semente,
            tolerancia_J=None,
            tolerancia_gradiente=None,
            registar_cada=1 if tamanho_lote == N_treino else 100,
        )
        resumos_sementes.append(resumo)
    historicos_B2[rotulo] = resumos_sementes

    J_finais = np.array([resumo["J_final"] for resumo in resumos_sementes])
    rmse_validacao = np.array([resumo["RMSE_validacao"] for resumo in resumos_sementes])
    tempos = np.array([resumo["tempo"] for resumo in resumos_sementes])
    linhas_B2.append({
        "Configuração": rotulo,
        "Épocas": resumos_sementes[0]["epocas"],
        "Atualizações": resumos_sementes[0]["n_atualizacoes"],
        "Tempo médio (s)": tempos.mean(),
        "J final (média)": J_finais.mean(),
        "RMSE val (média)": rmse_validacao.mean(),
        "RMSE val (desvio)": rmse_validacao.std(),
    })

tabela_B2 = pd.DataFrame(linhas_B2)
print("Dimensão do mini-batch (η = 0,01, 100 épocas, 5 sementes)")
print(tabela_B2.round(4))


# %%
# A mesma descida vista por época e por atualização. Por época, os lotes
# pequenos descem mais depressa, porque fazem mais atualizações em cada época.
# O painel por atualização usa J registado de facto de 100 em 100 atualizações
# (de 1 em 1 no GD), e não um ponto por época.
# Dois gráficos: J por época e J por atualização. Primeiro reúnem-se as curvas de cada B;
# depois desenha-se cada gráfico (guardar_e_mostrar fecha as figuras abertas).
curvas_B2 = []
for rotulo, tamanho_lote in tamanhos_lote_B2:
    resumos = historicos_B2[rotulo]
    historico_medio = np.array([resumo["historico_J"] for resumo in resumos]).mean(axis=0)
    # Média das 5 sementes do J registado por atualização (todas registam nos mesmos pontos).
    registos_sementes = [resumo["historico_por_atualizacao"] for resumo in resumos]
    numeros_atualizacao = np.array([ponto[0] for ponto in registos_sementes[0]])
    J_por_atualizacao_medio = np.array(
        [[ponto[1] for ponto in registo] for registo in registos_sementes]
    ).mean(axis=0)
    curvas_B2.append((rotulo, (np.arange(len(historico_medio)), historico_medio),
                      (numeros_atualizacao[1:], J_por_atualizacao_medio[1:])))

for indice, titulo, rotulo_x, escala_x, chave in [
    (1, "Dimensão do mini-batch: J por época", "época", "linear", "por_epoca"),
    (2, "Dimensão do mini-batch: J por atualização", "nº de atualizações", "log", "por_atualizacao"),
]:
    figura, eixo = plt.subplots(figsize=(7, 4.8))
    for i, curva in enumerate(curvas_B2):
        eixo.plot(*curva[indice], color=CORES_SERIES[i % len(CORES_SERIES)], linewidth=1.8,
                  label=curva[0])
    eixo.set_yscale("log")
    eixo.set_xscale(escala_x)
    aplicar_tema(eixo, titulo, rotulo_x, "J (treino)", legenda_loc="abaixo")
    figura.tight_layout()
    guardar_e_mostrar(f"line_charts/10_dimensao_mini_batch_{chave}")


# %% Conclusões da dimensão do mini-batch


# %% [LUAN] B3. Inicialização


# %%
# B3 · inicialização. Três pontos de partida (zeros, N(0;0,01), N(0;100)). Como J é
# convexa (A5), todas convergem para o mesmo θ*; só muda o caminho. As inicializações
# são as mesmas em todas as variantes (semente 0); no mini-batch e no SGD, a ordem
# dos exemplos muda com as 5 sementes.
inicializacoes_B3 = ["zeros", "pequena", "grande"]

variantes_B3 = [
    # (nome, B, η, máx. épocas)
    ("GD",         N_treino, 0.5,   300),
    ("Mini-batch", 32,       0.01,  60),
    ("SGD",        1,        0.005, 40),
]

historicos_B3 = {}
linhas_B3 = []

for nome, tamanho_lote, taxa, epocas_maximas in variantes_B3:
    if tamanho_lote == N_treino:
        sementes_desta_variante = [0]
    else:
        sementes_desta_variante = SEMENTES

    for tipo_init in inicializacoes_B3:
        theta_inicial = inicializar_theta(tipo_init, 5, 0)
        resumos_sementes = []
        for semente in sementes_desta_variante:
            resumo = treinar_e_resumir(
                Xtil_treino=Xtil_train_padro,
                Xtil_validacao=Xtil_valid_padro,
                theta_referencia=theta_ref_padro,
                eta=taxa,
                B=tamanho_lote,
                max_epocas=epocas_maximas,
                theta_inicial=theta_inicial,
                semente=semente,
            )
            resumos_sementes.append(resumo)

        # Curva média das sementes, cortada ao comprimento da mais curta.
        comprimento_minimo = min(len(resumo["historico_J"]) for resumo in resumos_sementes)
        historicos_sementes = np.array(
            [resumo["historico_J"][:comprimento_minimo] for resumo in resumos_sementes]
        )
        historicos_B3[(nome, tipo_init)] = historicos_sementes.mean(axis=0)

        J_finais = np.array([resumo["J_final"] for resumo in resumos_sementes])
        distancias = np.array([resumo["distancia_theta_ref"] for resumo in resumos_sementes])
        linhas_B3.append({
            "Variante": nome,
            "Inicialização": tipo_init,
            "Sementes": len(sementes_desta_variante),
            "J inicial": resumos_sementes[0]["historico_J"][0],
            "Épocas (média)": np.mean([resumo["epocas"] for resumo in resumos_sementes]),
            "Motivo da paragem": resumos_sementes[0]["motivo_paragem"],
            "J final (média)": J_finais.mean(),
            "‖θ − θ*‖ (média)": distancias.mean(),
            "‖θ − θ*‖ (desvio)": distancias.std(),
        })

tabela_B3 = pd.DataFrame(linhas_B3)
print("Efeito da inicialização (dados padronizados)")
print(tabela_B3.round(4))


# %%
# Trajetórias por inicialização. A inicialização "grande" começa com um J
# enorme, mas desce para o mesmo mínimo das outras. No mini-batch e no SGD, cada
# curva é a média das 5 sementes.
# Um gráfico por variante.
for nome, tamanho_lote, taxa, epocas_maximas in variantes_B3:
    figura_B3, eixo = plt.subplots(figsize=(7, 4.8))
    for i, tipo_init in enumerate(inicializacoes_B3):
        historico = historicos_B3[(nome, tipo_init)]
        eixo.plot(np.arange(len(historico)), historico, color=CORES_SERIES[i], linewidth=1.8,
                  linestyle=["-", "--", ":"][i], label=f"θ0 = {tipo_init}")
    eixo.set_yscale("log")
    aplicar_tema(eixo, f"{nome} (η = {taxa:g}): inicializações diferentes, mesmo mínimo",
                 "época", "J (treino)", legenda_loc="abaixo")
    figura_B3.tight_layout()
    guardar_e_mostrar(f"line_charts/11_inicializacao_{nome.lower().replace('-', '_')}")


# %% Conclusões da inicialização


# %% [LUAN] B4. Decaimento da taxa de aprendizagem


# %%
# B4 · decaimento da taxa: ηk = η / (1 + γk). Compara η constante (γ = 0) com dois
# decaimentos, no SGD, onde o η constante deixa um patamar de ruído. Média de 5 sementes.
theta0_B4 = inicializar_theta("zeros", 5, 0)

ETA_B4 = 0.01
EPOCAS_B4 = 40
decaimentos_B4 = [0.0, 0.1, 0.5]

historicos_B4 = {}
linhas_B4 = []

for gamma in decaimentos_B4:
    resumos_sementes = []
    for semente in SEMENTES:
        resumo = treinar_e_resumir(
            Xtil_treino=Xtil_train_padro,
            Xtil_validacao=Xtil_valid_padro,
            theta_referencia=theta_ref_padro,
            eta=ETA_B4,
            B=1,
            max_epocas=EPOCAS_B4,
            theta_inicial=theta0_B4,
            semente=semente,
            decaimento=gamma,
        )
        resumos_sementes.append(resumo)
    historicos_B4[gamma] = np.array([resumo["historico_J"] for resumo in resumos_sementes])

    J_finais = np.array([resumo["J_final"] for resumo in resumos_sementes])
    rmse_validacao = np.array([resumo["RMSE_validacao"] for resumo in resumos_sementes])
    distancias = np.array([resumo["distancia_theta_ref"] for resumo in resumos_sementes])
    linhas_B4.append({
        "Decaimento γ": gamma,
        "J final (média)": J_finais.mean(),
        "J final (desvio)": J_finais.std(),
        "RMSE val (média)": rmse_validacao.mean(),
        "‖θ − θ*‖ (média)": distancias.mean(),
    })

tabela_B4 = pd.DataFrame(linhas_B4)
print("Decaimento da taxa no SGD (η0 = 0,01, 40 épocas, 5 sementes)")
print(tabela_B4.round(4))


# %%
# Curva média de J por época para cada decaimento, com a banda min–max das 5
# sementes a sombreado. À esquerda, a vista completa (a descida inicial é igual,
# porque o η0 é o mesmo); à direita, um zoom no patamar, onde se vê que o η
# constante oscila mais alto e o decaimento assenta mais baixo e mais apertado.
# Dois gráficos: vista completa e zoom no patamar (um de cada vez, porque guardar_e_mostrar
# fecha as figuras abertas).
for zoom in (False, True):
    figura_B4, eixo = plt.subplots(figsize=(7, 4.8))
    for i, gamma in enumerate(decaimentos_B4):
        matriz = historicos_B4[gamma]
        eixo_tempo = np.arange(matriz.shape[1])
        cor = CORES_SERIES[i % len(CORES_SERIES)]
        eixo.plot(eixo_tempo, matriz.mean(axis=0), color=cor, linewidth=1.8,
                  label=f"γ = {gamma:g}")
        eixo.fill_between(eixo_tempo, matriz.min(axis=0), matriz.max(axis=0),
                          color=tom_claro(cor, alpha=0.35), linewidth=0)
    if zoom:
        eixo.set_ylim(10.15, 11.2)      # zoom no patamar de ruído
        eixo.set_xlim(1, EPOCAS_B4)
        eixo.axhline(10.2788, color="#999999", linestyle="--", linewidth=1, label="J(θ*) ≈ 10,28")
        aplicar_tema(eixo, "Decaimento da taxa (SGD, 5 sementes): zoom no patamar",
                     "época", "J (treino)", grelha="major", legenda_loc="abaixo")
    else:
        eixo.set_yscale("log")
        aplicar_tema(eixo, "Decaimento da taxa (SGD, 5 sementes): vista completa",
                     "época", "J (treino)", legenda_loc="abaixo")
    figura_B4.tight_layout()
    guardar_e_mostrar("line_charts/12_decaimento_" + ("zoom_no_patamar" if zoom else "vista_completa"))


# %% Conclusões do decaimento


# %% [LUAN] B5. Comparação experimental


# %%
# B5 · comparação experimental. A partir de B1–B4 escolhe-se uma configuração razoável
# por variante; cada uma corre com 5 sementes e avalia-se em treino, validação e teste
# (o teste só é usado aqui).
theta0_B5 = inicializar_theta("zeros", 5, 0)

configuracoes_B5 = [
    # (nome, B, η, máx. épocas, decaimento)
    ("GD",         N_treino, 0.5,  500, 0.0),
    ("Mini-batch", 32,       0.01, 150, 0.0),
    ("SGD",        1,        0.01,  60, 0.5),
]

conjuntos_B5 = [
    # (nome, Xtil, y)
    ("treino",    Xtil_train_padro, y_train_np),
    ("validação", Xtil_valid_padro, y_valid_np),
    ("teste",     Xtil_test_padro,  y_test_np),
]

resultados_B5 = {}
linhas_metricas_B5 = []

for nome, tamanho_lote, taxa, epocas_maximas, gamma in configuracoes_B5:
    resumos_sementes = []
    for semente in SEMENTES:
        resumo = treinar_e_resumir(
            Xtil_treino=Xtil_train_padro,
            Xtil_validacao=Xtil_valid_padro,
            theta_referencia=theta_ref_padro,
            eta=taxa,
            B=tamanho_lote,
            max_epocas=epocas_maximas,
            theta_inicial=theta0_B5,
            semente=semente,
            decaimento=gamma,
            registar_cada=1 if tamanho_lote == N_treino else 100,
        )
        resumos_sementes.append(resumo)
    resultados_B5[nome] = resumos_sementes

    for nome_conjunto, Xtil_conjunto, y_conjunto in conjuntos_B5:
        metricas_sementes = [
            metricas(resumo["theta_final"], Xtil_conjunto, y_conjunto, theta_ref_padro)
            for resumo in resumos_sementes
        ]
        linhas_metricas_B5.append({
            "Algoritmo": nome,
            "Conjunto": nome_conjunto,
            "MSE": np.mean([m["MSE"] for m in metricas_sementes]),
            "RMSE": np.mean([m["RMSE"] for m in metricas_sementes]),
            "R2": np.mean([m["R2"] for m in metricas_sementes]),
            "‖θ − θ*‖": np.mean([m["distancia_theta_ref"] for m in metricas_sementes]),
        })

tabela_metricas_B5 = pd.DataFrame(linhas_metricas_B5)
print("B5 · Métricas finais por algoritmo e conjunto (média de 5 sementes)")
print(tabela_metricas_B5.round(4).to_string(index=False))


# %%
# A mesma descida vista por época, por atualização e por tempo (semente 0). A
# leitura muda com a escala: por época o GD precisa de mais; por atualização
# usa-se J registado de facto (de 100 em 100, ou de 1 em 1 no GD); por tempo
# pesa o custo de cada atualização.
# Três gráficos, um por escala: época, atualização e tempo.
curvas_B5 = []
for nome, tamanho_lote, taxa, epocas_maximas, gamma in configuracoes_B5:
    resumo = resultados_B5[nome][0]           # semente 0
    historico = np.array(resumo["historico_J"])
    registo = resumo["historico_por_atualizacao"]
    numeros_atualizacao = np.array([ponto[0] for ponto in registo])
    J_por_atualizacao = np.array([ponto[1] for ponto in registo])
    curvas_B5.append((nome, (np.arange(len(historico)), historico),
                      (numeros_atualizacao[1:], J_por_atualizacao[1:]),
                      (np.array(resumo["historico_tempo"]), historico)))

for indice, titulo, rotulo_x, escala_x, chave in [
    (1, "GD vs mini-batch vs SGD: J por época", "época", "linear", "por_epoca"),
    (2, "GD vs mini-batch vs SGD: J por atualização", "nº de atualizações", "log", "por_atualizacao"),
    (3, "GD vs mini-batch vs SGD: J por tempo", "tempo (s)", "linear", "por_tempo"),
]:
    figura_B5, eixo = plt.subplots(figsize=(7, 4.8))
    for curva in curvas_B5:
        eixo.plot(*curva[indice], color=CORES_ALGORITMOS[curva[0]], linewidth=1.8, label=curva[0])
    eixo.set_yscale("log")
    eixo.set_xscale(escala_x)
    aplicar_tema(eixo, titulo, rotulo_x, "J (treino, semente 0)", legenda_loc="abaixo")
    figura_B5.tight_layout()
    guardar_e_mostrar(f"line_charts/13_comparacao_{chave}")


# %%
# Variabilidade entre as 5 sementes: média, desvio-padrão, melhor e pior RMSE de
# teste. O GD é determinista (desvio nulo).
linhas_B5c = []
for nome, tamanho_lote, taxa, epocas_maximas, gamma in configuracoes_B5:
    resumos = resultados_B5[nome]
    rmse_teste = np.array([
        metricas(resumo["theta_final"], Xtil_test_padro, y_test_np, theta_ref_padro)["RMSE"]
        for resumo in resumos
    ])
    linhas_B5c.append({
        "Algoritmo": nome,
        "RMSE teste (média)": rmse_teste.mean(),
        "Desvio-padrão": rmse_teste.std(),
        "Melhor": rmse_teste.min(),
        "Pior": rmse_teste.max(),
    })

tabela_B5c = pd.DataFrame(linhas_B5c)
print("B5 · Variabilidade do RMSE de teste entre 5 sementes")
print(tabela_B5c.round(4).to_string(index=False))


# %% Conclusões da comparação experimental


# %% [LUAN] B6. Resultados obrigatórios


# %%
# Variabilidade entre sementes: boxplot com o violino da distribuição por trás, como nos
# boxplots combinados. A linha a tracejado é o RMSE da referência θ*.
rmse_validacao_por_algoritmo = {}
for nome, tamanho_lote, taxa, epocas_maximas, gamma in configuracoes_B5:
    rmse_validacao_por_algoritmo[nome] = [
        metricas(resumo["theta_final"], Xtil_valid_padro, y_valid_np, theta_ref_padro)["RMSE"]
        for resumo in resultados_B5[nome]
    ]

figura_B6a, eixo_B6a = plt.subplots(figsize=(9, 4.8))
for k, (nome, valores) in enumerate(rmse_validacao_por_algoritmo.items()):
    cor = CORES_ALGORITMOS[nome]
    valores = np.array(valores, dtype=float)
    # Violino: densidade espelhada à volta da posição do algoritmo. O GD é determinista
    # (as 5 sementes dão o mesmo valor), por isso não tem violino.
    if valores.std() > 0:
        margem = 3 * 1.06 * valores.std() * len(valores) ** (-1 / 5)
        grelha_v = np.linspace(valores.min() - margem, valores.max() + margem, 200)
        densidade = densidade_kde(valores, grelha_v)
        densidade = 0.42 * densidade / densidade.max()
        eixo_B6a.fill_between(grelha_v, k - densidade, k + densidade, color=tom_claro(cor),
                              linewidth=0, zorder=0)
        eixo_B6a.plot(grelha_v, k - densidade, color="#999999", alpha=0.75, linewidth=1, zorder=1)
        eixo_B6a.plot(grelha_v, k + densidade, color="#999999", alpha=0.75, linewidth=1, zorder=1)
    eixo_B6a.boxplot([valores], positions=[k], vert=False, widths=0.3, whis=1.5,
                     patch_artist=True, zorder=2,
                     boxprops=dict(facecolor=cor + "33", edgecolor=cor, linewidth=1.5),
                     medianprops=dict(color=cor, linewidth=2.5),
                     whiskerprops=dict(color=cor, linewidth=1.5),
                     capprops=dict(color=cor, linewidth=1.5),
                     flierprops=dict(marker="o", markersize=5, markerfacecolor="none",
                                     markeredgecolor=cor, alpha=0.7))
    eixo_B6a.scatter([valores.mean()], [k], marker="D", s=40, color="#191919",
                     edgecolor="white", linewidth=1.5, zorder=3)
eixo_B6a.axvline(rmse_referencia_validacao, color="#999999", linestyle="--", linewidth=1,
                 zorder=0)
eixo_B6a.set_yticks(range(len(rmse_validacao_por_algoritmo)), list(rmse_validacao_por_algoritmo),
                    color="#191919")
eixo_B6a.set_ylim(len(rmse_validacao_por_algoritmo) - 0.5, -0.5)   # GD em cima
aplicar_tema(eixo_B6a, "Variabilidade do RMSE de validação entre 5 sementes",
             "RMSE validação (MW)", None, grelha="major", legenda=False)
eixo_B6a.grid(False, axis="y")
eixo_B6a.tick_params(axis="y", length=0)
eixo_B6a.legend(handles=[
    plt.Line2D([], [], marker="D", linestyle="none", markersize=7, color="#191919",
               markeredgecolor="white", label="média"),
    plt.Line2D([], [], color="#666666", linewidth=2.5, label="mediana"),
    plt.Line2D([], [], marker="o", linestyle="none", markersize=6, markerfacecolor="none",
               markeredgecolor="#666666", label="outlier"),
    plt.Rectangle((0, 0), 1, 1, facecolor=tom_claro("#666666"), edgecolor="#999999",
                  label="violino: distribuição"),
    plt.Line2D([], [], color="#999999", linestyle="--", linewidth=1,
               label=f"θ* ({rmse_referencia_validacao:.4f} MW)")],
    loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5, frameon=False, fontsize=9,
    labelcolor="#666666", handletextpad=0.4, columnspacing=1.2)
figura_B6a.tight_layout()
guardar_e_mostrar("boxplots/14_variabilidade_rmse_sementes")


# %%
# Observado vs previsto no teste, com o modelo final (o GD convergiu para θ*).
theta_modelo_final = resultados_B5["GD"][0]["theta_final"]
previsoes_teste = Xtil_test_padro @ theta_modelo_final

figura_B6b, eixo_B6b = plt.subplots(figsize=(6.5, 6.5))
eixo_B6b.scatter(y_test_np, previsoes_teste, s=6, alpha=0.25, color=CORES_VARIAVEIS["PE"],
                 linewidth=0)
limites_pe = [y_test_np.min(), y_test_np.max()]
eixo_B6b.plot(limites_pe, limites_pe, color="#191919", alpha=0.5, linewidth=1.5,
              label="previsão perfeita (ŷ = y)")
aplicar_tema(eixo_B6b, "Observado vs previsto (teste)", "PE observado (MW)", "PE previsto (MW)",
             grelha="major", legenda_loc="abaixo")
figura_B6b.tight_layout()
guardar_e_mostrar("scatter_plots/15_observado_vs_previsto_teste")


# %%
# Análise dos resíduos no teste: resíduo vs previsão e distribuição.
residuos_teste = previsoes_teste - y_test_np

# Dois gráficos: resíduo vs previsão e o boxplot dos resíduos com a distribuição ao fundo
# e as estatísticas por baixo, no mesmo estilo dos boxplots das variáveis.
figura_B6c, eixo_disp = plt.subplots(figsize=(7, 4.8))
eixo_disp.scatter(previsoes_teste, residuos_teste, s=6, alpha=0.25, color=CORES_VARIAVEIS["PE"],
                  linewidth=0)
eixo_disp.axhline(0, color="#191919", alpha=0.5, linewidth=1.5,
                  label="previsão perfeita (resíduo = 0)")
aplicar_tema(eixo_disp, "Resíduo vs previsão (teste)", "PE previsto (MW)", "resíduo (MW)",
             grelha="major", legenda_loc="abaixo")
figura_B6c.tight_layout()
guardar_e_mostrar("scatter_plots/16_residuos_vs_previsao")

serie_residuos = pd.Series(residuos_teste)
estat_residuos = serie_residuos.describe()
estat_residuos["amplitude"] = estat_residuos["max"] - estat_residuos["min"]
estat_residuos["curtose"] = serie_residuos.kurt()
boxplot_com_distribuicao(residuos_teste, CORES_VARIAVEIS["PE"], "Resíduos no teste (ŷ − y)", "MW",
                         estat_residuos.round(4), "boxplots/16_boxplot_residuos_teste")


# %%
# Tabela-resumo final: a referência θ*, as três configurações escolhidas e o GD
# nos dados brutos (η = 1e-6), para mostrar o efeito da padronização.
linhas_resumo = []

metricas_referencia = {
    nome_conjunto: metricas(theta_ref_padro, Xtil_conjunto, y_conjunto, theta_ref_padro)
    for nome_conjunto, Xtil_conjunto, y_conjunto in conjuntos_B5
}
linhas_resumo.append({
    "Configuração": "Referência θ* (QR)",
    "η": "—",
    "B": "—",
    "Épocas": "—",
    "Atualizações": "—",
    "Tempo (s)": "—",
    "RMSE treino": metricas_referencia["treino"]["RMSE"],
    "RMSE validação": metricas_referencia["validação"]["RMSE"],
    "RMSE teste": metricas_referencia["teste"]["RMSE"],
    "R² teste": metricas_referencia["teste"]["R2"],
    "‖θ − θ*‖": 0.0,
})

for nome, tamanho_lote, taxa, epocas_maximas, gamma in configuracoes_B5:
    # Média das 5 sementes: uma conclusão sobre SGD ou mini-batch não pode vir de uma só execução.
    resumos_sementes = resultados_B5[nome]
    rmse_treino_sementes = []
    rmse_validacao_sementes = []
    rmse_teste_sementes = []
    r2_teste_sementes = []
    for resumo in resumos_sementes:
        theta_final = resumo["theta_final"]
        rmse_treino_sementes.append(metricas(theta_final, Xtil_train_padro, y_train_np, theta_ref_padro)["RMSE"])
        rmse_validacao_sementes.append(metricas(theta_final, Xtil_valid_padro, y_valid_np, theta_ref_padro)["RMSE"])
        metricas_teste = metricas(theta_final, Xtil_test_padro, y_test_np, theta_ref_padro)
        rmse_teste_sementes.append(metricas_teste["RMSE"])
        r2_teste_sementes.append(metricas_teste["R2"])

    linhas_resumo.append({
        "Configuração": nome + " (média de 5 sementes)",
        "η": taxa,
        "B": tamanho_lote,
        "Épocas": np.mean([resumo["epocas"] for resumo in resumos_sementes]),
        "Atualizações": np.mean([resumo["n_atualizacoes"] for resumo in resumos_sementes]),
        "Tempo (s)": round(np.mean([resumo["tempo"] for resumo in resumos_sementes]), 4),
        "RMSE treino": np.mean(rmse_treino_sementes),
        "RMSE validação": np.mean(rmse_validacao_sementes),
        "RMSE teste": np.mean(rmse_teste_sementes),
        "R² teste": np.mean(r2_teste_sementes),
        "‖θ − θ*‖": np.mean([resumo["distancia_theta_ref"] for resumo in resumos_sementes]),
    })

theta0_bruto_resumo = inicializar_theta("zeros", 5, 0)
with np.errstate(all="ignore"):
    resumo_bruto = treinar_e_resumir(
        Xtil_treino=Xtil_train_bruto,
        Xtil_validacao=Xtil_valid_bruto,
        theta_referencia=theta_ref_bruto,
        eta=1e-6,
        B=N_treino,
        max_epocas=300,
        theta_inicial=theta0_bruto_resumo,
        semente=0,
        tolerancia_J=None,
        tolerancia_gradiente=None,
    )
theta_bruto_final = resumo_bruto["theta_final"]
linhas_resumo.append({
    "Configuração": "GD bruto, η = 1e-6",
    "η": 1e-6,
    "B": N_treino,
    "Épocas": resumo_bruto["epocas"],
    "Atualizações": resumo_bruto["n_atualizacoes"],
    "Tempo (s)": round(resumo_bruto["tempo"], 4),
    "RMSE treino": metricas(theta_bruto_final, Xtil_train_bruto, y_train_np, theta_ref_bruto)["RMSE"],
    "RMSE validação": metricas(theta_bruto_final, Xtil_valid_bruto, y_valid_np, theta_ref_bruto)["RMSE"],
    "RMSE teste": metricas(theta_bruto_final, Xtil_test_bruto, y_test_np, theta_ref_bruto)["RMSE"],
    "R² teste": metricas(theta_bruto_final, Xtil_test_bruto, y_test_np, theta_ref_bruto)["R2"],
    "‖θ − θ*‖": resumo_bruto["distancia_theta_ref"],
})

tabela_resumo_final = pd.DataFrame(linhas_resumo)
colunas_numericas = ["RMSE treino", "RMSE validação", "RMSE teste", "R² teste", "‖θ − θ*‖"]
tabela_resumo_final[colunas_numericas] = tabela_resumo_final[colunas_numericas].round(4)
print("B6 · Tabela-resumo das configurações e resultados finais")
print(tabela_resumo_final.to_string(index=False))


# %% Conclusões dos resultados finais


# %% Parte C: integração e conclusões


# %% C1. Integração e validação


# %% C2. Conclusões
