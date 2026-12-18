# Temas dos gráficos

Cores e estilo padronizados para as figuras geradas por [`projeto_gd_ccpp.py`](../projeto_gd_ccpp.py). As figuras são gravadas nesta pasta, em PNG (150 dpi), ao correr o script.

## Cor de cada variável

Cada variável do CCPP tem sempre a mesma cor, em todos os gráficos onde aparece sozinha. No código, as cores estão em `CORES_VARIAVEIS`.

| Variável | Nome | Unidade | Cor | Hex |
| :---: | --- | :---: | --- | :---: |
| AT | Temperatura ambiente | °C | amarelo | `#e09b00` |
| V | Vácuo de exaustão | cm Hg | laranja avermelhado | `#e4572e` |
| AP | Pressão ambiente | mbar | roxo médio | `#9467bd` |
| RH | Humidade relativa | % | azul | `#257de0` |
| PE | Produção líquida de energia elétrica | MW | verde | `#008a17` |

## Espaçamento das linhas de texto

- Os elementos de cada linha por baixo de um gráfico (estatísticas, legendas, notas) ficam com o mesmo espaço entre eles e metade desse espaço nas margens, na largura do gráfico (`linha_distribuida` em `projeto_gd_ccpp.py`).
- A legenda no canto inferior direito dos boxplots individuais fica fora desta regra; os outros elementos da mesma linha seguem a regra no espaço que sobra à esquerda dela.

## Cores neutras

| Uso | Hex |
| --- | :---: |
| Títulos, média (◆) | `#191919` |
| Eixos, unidades, textos de apoio | `#666666` |
| Grelha | `#e6e6e6` |
| Contorno da distribuição nos boxplots | `#999999` |
| Fundo | `#ffffff` |

## Estilo dos boxplots (`01_boxplot_*.png`)

- Título por cima, alinhado à esquerda, no formato `sigla - nome` (por exemplo, `AT - Temperatura ambiente`).
- Caixa de Q1 a Q3 com a cor da variável e preenchimento a 20 % de opacidade (sufixo `33` no hex); a mediana é um traço mais grosso na mesma cor.
- Bigodes pela regra de Tukey (1,5·IQR); os outliers são círculos vazios na cor da variável.
- A média é um losango ◆ escuro com contorno branco.
- Ao fundo, a distribuição real da variável, só para cima, a partir da base do gráfico: densidade por núcleo gaussiano (KDE) com a largura de banda de Silverman. Preenchimento num tom claro da cor da variável (60 % misturada com branco, alpha 0,25) e contorno cinzento `#999999` com alpha 0,75.
- Só a grelha vertical; sem as margens de cima, da direita e da esquerda.
- Legenda da média (◆), dos outliers (○) e da distribuição, por baixo do gráfico, alinhada à direita na linha dos outliers.
- Por baixo da unidade: média, desvio-padrão, amplitude, curtose (com o tipo), mínimo, Q1, mediana, Q3, máximo, número de outliers e N, no formato **rótulo:** valor (rótulo em negrito, valor normal).

## Estilo da dispersão PE vs explicativas (`03_correlacao_pe_*.png`)

- Uma figura por variável explicativa (AT, V, AP e RH).
- Título centrado, a negrito, 15 % maior (13,8 pt), quebrado em duas linhas antes da segunda variável: `Correlação de PE - Produção líquida de energia elétrica` / `e <sigla> - <nome>`, com espaço por baixo.
- Pontos na cor da variável (`CORES_VARIAVEIS`), tamanho 6, alpha 0,25, para mostrar a densidade.
- Reta dos mínimos quadrados na cor da PE (`#008a17`).
- Banda de predição de 95 % a preto com transparência 0,10: $\hat y \pm 1{,}96\, s \sqrt{1 + 1/n + (x - \bar x)^2 / S_{xx}}$. A banda de confiança da reta não é usada porque, com n = 9568, teria só ±0,3 a ±1 MW.
- Por baixo do gráfico, centrado: correlação com PE, r² e classificação (**rótulo:** valor) e, na linha seguinte, a legenda da reta e da banda, com a meia-largura da banda na média de x (por exemplo, ± 10.6 MW no AT); por baixo, uma nota em itálico, com alpha 0,5, a explicar que MW (megawatt) é a unidade da PE.

## Estilo dos boxplots combinados (`04_boxplot_combinado_*.png`)

- Um gráfico por conjunto (treino, validação e teste), com as cinco variáveis lado a lado, cada uma na sua cor.
- Por trás de cada caixa, o violino da distribuição (KDE espelhado), num tom claro da cor da variável (alpha 0,25) com contorno cinzento `#999999` (alpha 0,75); a caixa fica mais estreita (0,3) para caber dentro do violino.
- Por trás do violino, uma sombra cinzenta (`#999999`, alpha 0,22) com a distribuição de referência, na mesma escala: no treino, o dataset completo; na validação e no teste, o treino.
- As cinco variáveis ficam com um espaço igual entre elas e meio espaço nas margens (eixo x de −0,5 a 4,5).
- Valores padronizados com μ e σ do treino, $z = (x - \mu_{\text{treino}})/\sigma_{\text{treino}}$, e o mesmo eixo y nos três gráficos, para se poderem comparar; linha tracejada cinzenta em $z = 0$.
- Título centrado, a negrito, 13,8 pt: `Boxplot combinado do conjunto de <nome>`.
- Por baixo, centrado: tamanho, proporção e, por variável, média, desvio-padrão, mínimo e máximo na unidade original (**rótulo:** valor), e a legenda dos símbolos.

## Organização das pastas

Cada tipo de gráfico tem a sua subpasta. Os ficheiros chamam-se `NN_descricao.png`, numerados pela ordem em que aparecem no trabalho.

| Pasta | Tipo de gráfico | Figuras |
| --- | --- | --- |
| `boxplots/` | boxplot | `01_boxplot_at` … `01_boxplot_pe`, `04_boxplot_combinado_1_treino` … `04_boxplot_combinado_3_teste`, `14_variabilidade_rmse_sementes` |
| `heatmaps/` | mapa de calor | `02_matriz_correlacoes` |
| `surfaces/` | superfície 3D e curvas de nível | `05_superficie_e_curvas_de_nivel_de_j` |
| `line_charts/` | gráfico de linhas | `06_cortes_de_j_em_theta_zero` a `13_comparacao_gd_sgd_mini_batch` |
| `scatter_plots/` | gráfico de dispersão | `03_correlacao_pe_at` … `03_correlacao_pe_rh`, `15_observado_vs_previsto_teste`, `16_residuos_teste` |
