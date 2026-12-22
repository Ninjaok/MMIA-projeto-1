# Temas dos gráficos

[English](plot_theme.md)

Cores e estilo padronizados para as figuras geradas por [`gd_ccpp.pt.py`](../gd_ccpp.pt.py). As figuras são gravadas em [`figures_pt/`](../figures_pt), em PNG (150 dpi), ao correr o script.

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

- Os elementos de cada linha por baixo de um gráfico (estatísticas, legendas, notas) ficam com o mesmo espaço entre eles e metade desse espaço nas margens, na largura do gráfico (`linha_distribuida` em `gd_ccpp.pt.py`).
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

- Título por cima, centrado, no formato `sigla - nome` (por exemplo, `AT - Temperatura ambiente`).
- Caixa de Q1 a Q3 com a cor da variável e preenchimento a 20 % de opacidade (sufixo `33` no hex); a mediana é um traço mais grosso na mesma cor.
- Bigodes pela regra de Tukey (1,5·IQR); os outliers são círculos vazios na cor da variável.
- A média é um losango ◆ escuro com contorno branco.
- Ao fundo, a distribuição real da variável, só para cima, a partir da base do gráfico: densidade por núcleo gaussiano (KDE) com a largura de banda de Silverman. Preenchimento num tom claro da cor da variável (60 % misturada com branco, alpha 0,25) e contorno cinzento `#999999` com alpha 0,75.
- Só a grelha vertical; sem as margens de cima, da direita e da esquerda.
- Legenda da média (◆), da mediana (traço na cor da variável), dos outliers (○) e da distribuição, por baixo do gráfico, alinhada à direita na linha dos outliers.
- Eixo x com o nome da variável e a unidade abreviada, por exemplo `Humidade relativa (%)` ou `resíduo (MW)`.
- Por baixo do rótulo do eixo: média, desvio-padrão, amplitude, curtose (com o tipo), mínimo, Q1, mediana, Q3, máximo, número de outliers e N, no formato **rótulo:** valor (rótulo em negrito, valor normal).

## Estilo da matriz de correlações (`02_matriz_correlacoes.png`)

- Só o triângulo de baixo, sem a diagonal: a matriz é simétrica e a diagonal vale sempre 1. Fica uma grelha 4 × 4, com V, AP, RH e PE nas linhas e AT, V, AP e RH nas colunas (10 pares).
- Escala de −1 a +1 com três cores (`CORES_CORRELACAO`): −1 vermelho `#f52b2b`, 0 amarelo claro `#fffa96` e +1 verde `#008a17`.
- Células separadas por linhas brancas, com o valor (3 casas decimais) a `#191919`.
- Título centrado, a negrito, 13,8 pt (`aplicar_tema`); nomes das variáveis a `#666666`, sem margens nem marcas nos eixos.
- Barra de cores à direita, com a altura da matriz, os números a `#666666` e o contorno `#e6e6e6`, como nas curvas de nível.
- Por baixo, uma nota em itálico, com alpha 0,5, a explicar porque falta metade da matriz.

## Estilo da dispersão PE vs explicativas (`03_correlacao_pe_*.png`)

- Uma figura por variável explicativa (AT, V, AP e RH).
- Título centrado, a negrito, 15 % maior (13,8 pt), quebrado em duas linhas antes da segunda variável: `Correlação de PE - Produção líquida de energia elétrica` / `e <sigla> - <nome>`, com espaço por baixo.
- Pontos na cor da variável (`CORES_VARIAVEIS`), tamanho 6, alpha 0,25, para mostrar a densidade.
- Reta dos mínimos quadrados na cor da PE (`#008a17`).
- Banda de predição de 95 % a preto com transparência 0,10: $`\hat y \pm 1{,}96\, s \sqrt{1 + 1/n + (x - \bar x)^2 / S_{xx}}`$. A banda de confiança da reta não é usada porque, com n = 9568, teria só ±0,3 a ±1 MW.
- Por baixo do gráfico, centrado: correlação com PE, r² e classificação (**rótulo:** valor) e, na linha seguinte, a legenda da reta e da banda, com a meia-largura da banda na média de x (por exemplo, ± 10.6 MW no AT); por baixo, uma nota em itálico, com alpha 0,5, a explicar que MW (megawatt) é a unidade da PE.

## Estilo dos boxplots combinados (`04_boxplot_combinado_*.png`)

- Um gráfico por conjunto (treino, validação e teste), com as cinco variáveis lado a lado, cada uma na sua cor.
- Por trás de cada caixa, o violino da distribuição (KDE espelhado), num tom claro da cor da variável (alpha 0,25) com contorno cinzento `#999999` (alpha 0,75); a caixa fica mais estreita (0,3) para caber dentro do violino.
- As cinco variáveis ficam com um espaço igual entre elas e meio espaço nas margens (eixo x de −0,5 a 4,5).
- Valores padronizados com μ e σ do treino, $z = (x - \mu_{\text{treino}})/\sigma_{\text{treino}}$, e o mesmo eixo y nos três gráficos, para se poderem comparar; linha tracejada cinzenta em $z = 0$.
- Título centrado, a negrito, 13,8 pt: `Boxplot combinado do conjunto de <nome>`.
- Por baixo, centrado: tamanho, proporção e, por variável, média, desvio-padrão, mínimo e máximo na unidade original (**rótulo:** valor), e a legenda dos símbolos.

## Tema dos gráficos de linhas, superfícies e dispersão (`05_*` a `16_*`)

Aplicado pela função `aplicar_tema` em `gd_ccpp.pt.py`.

- Título centrado, a negrito, 13,8 pt, em `#191919`, sem prefixos de secção (nada de "B1 ·").
- Eixos, unidades e números a cinzento `#666666`; sem as margens de cima e da direita.
- Grelha `#e6e6e6` por baixo dos dados; nos eixos logarítmicos, a grelha secundária fica em `#f2f2f2`.
- Legenda sem caixa, com texto `#666666`. Nos cortes de J (`06_*`, com as 4 entradas numa linha) e nos gráficos de convergência (`07_*` a `13_*`) fica por baixo do gráfico, centrada, para não tapar as curvas.
- Séries pela ordem de `CORES_SERIES`: `#257de0`, `#e4572e`, `#008a17`, `#9467bd`, `#e09b00`, `#666666`. As taxas que divergem ficam a tracejado, com "(diverge)" na legenda.
- Algoritmos sempre com a mesma cor (`CORES_ALGORITMOS`): GD `#257de0`, mini-batch `#008a17`, SGD `#e4572e`.
- Bandas entre sementes (mínimo–máximo) num tom claro da cor da série.
- Superfícies e curvas de nível com o mapa de cores `viridis`; θ\* é uma estrela `#191919` com contorno branco.
- Um gráfico por ficheiro sempre que a figura tinha painéis independentes (por variante, por versão dos dados ou por escala). No README, os gráficos da mesma figura ficam numa `<table>` de duas colunas; o último, se sobrar, fica centrado a 50 %.

## Estilo da variabilidade entre sementes (`14_variabilidade_rmse_sementes.png`)

- Horizontal: os algoritmos no eixo y (GD em cima) e o RMSE de validação no eixo x.
- Um boxplot por algoritmo, na cor do algoritmo, com o violino da distribuição por trás (KDE espelhado, largura de Silverman), como nos boxplots combinados.
- O GD é determinista (as 5 sementes dão o mesmo valor), por isso não tem violino.
- A média é um losango ◆ escuro com contorno branco; o RMSE de θ\* é uma linha tracejada cinzenta.
- Legenda por baixo do gráfico: média, mediana, outlier, violino e θ\*.

## Estilo dos resíduos no teste (`16_*.png`)

- `scatter_plots/16_residuos_vs_previsao`: resíduo contra previsão, com pontos na cor da PE (alpha 0,25) e a linha do zero a `#191919` com alpha 0,5; legenda por baixo do gráfico.
- `boxplots/16_boxplot_residuos_teste`: o mesmo estilo dos boxplots `01_boxplot_*` (função `boxplot_com_distribuicao`), na cor da PE. Ao fundo, a distribuição real dos resíduos (KDE); por baixo, média, desvio-padrão, amplitude, curtose, mínimo, Q1, mediana, Q3, máximo, outliers e N. Não se usa histograma.

## Estilo do observado vs previsto (`15_observado_vs_previsto_teste.png`)

- Pontos na cor da PE (alpha 0,25) e a reta ŷ = y a `#191919` com alpha 0,5, para não pesar sobre os pontos; legenda por baixo do gráfico.

## Organização das pastas

Cada tipo de gráfico tem a sua subpasta. Os ficheiros chamam-se `NN_descricao.png`, numerados pela ordem em que aparecem no trabalho.

| Pasta | Tipo de gráfico | Figuras |
| --- | --- | --- |
| `boxplots/` | boxplot | `01_boxplot_at` … `01_boxplot_pe`, `04_boxplot_combinado_1_treino` … `04_boxplot_combinado_3_teste`, `14_variabilidade_rmse_sementes`, `16_boxplot_residuos_teste` |
| `heatmaps/` | mapa de calor | `02_matriz_correlacoes` |
| `surfaces/` | superfície 3D e curvas de nível | `05_superficie_sem_padronizacao`, `05_curvas_de_nivel_sem_padronizacao`, `05_superficie_com_padronizacao`, `05_curvas_de_nivel_com_padronizacao` |
| `line_charts/` | gráfico de linhas | `06_b` … `06_w_rh` (um por parâmetro), `07_taxa_aprendizagem_padronizado_{gd,mini_batch,sgd}`, `08_padronizado_vs_bruto`, `09_taxa_aprendizagem_bruto_{gd,mini_batch,sgd}`, `10_dimensao_mini_batch_{por_epoca,por_atualizacao}`, `11_inicializacao_{gd,mini_batch,sgd}`, `12_decaimento_{vista_completa,zoom_no_patamar}`, `13_comparacao_{por_epoca,por_atualizacao,por_tempo}` |
| `scatter_plots/` | gráfico de dispersão | `03_correlacao_pe_at` … `03_correlacao_pe_rh`, `10_dimensao_mini_batch_multiplos_minimos` (ilustração com dados simulados, não gerada pelo script), `15_observado_vs_previsto_teste`, `16_residuos_vs_previsao` |
