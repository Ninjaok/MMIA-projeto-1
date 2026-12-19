# MMIA - Métodos Matemáticos em Inteligência Artificial

<p align="center">
  <img src="documents/logo/logo_isel.png" alt="Logótipo do ISEL" width="100%">
</p>

---

**Instituição:** [Instituto Politécnico de Lisboa](https://www.ipl.pt/)  
**Faculdade:** [ISEL - Instituto Superior de Engenharia de Lisboa](https://www.isel.pt/)  
**Repositório:** [MMIA-projeto-1](https://github.com/Ninjaok/MMIA-projeto-1)  
**Curso:** [Mestrado em Matemática Aplicada para a Indústria](https://www.isel.pt/curso/mestrado/mestrado-em-matematica-aplicada-para-industria)  
**Unidade Curricular:** [MMIA - Métodos Matemáticos em Inteligência Artificial](https://www.isel.pt/mmai/metodos-matematicos-em-inteligencia-artificial)  
**Professor:** [Luís Silva](https://www.isel.pt/docentes/luis-manuel-ferreira-da-silva)  

## Índice

1. [Elementos da Equipa](#elementos-da-equipa)
2. [Palavras-Chave](#palavras-chave)
3. [Descrição](#descrição)
4. [Como Executar o Projeto](#como-executar-o-projeto)
   - [Windows](#windows)
   - [Linux / macOS](#linux--macos)
5. [Objetivo](#objetivo)
6. [Introducao](#introducao)
   - [Preparação e validação do dataset](#preparação-e-validação-do-dataset)
   - [Análise das estatísticas descritivas](#análise-das-estatísticas-descritivas)
   - [Correlações](#correlações)
   - [Correlação com a PE](#correlação-com-a-pe)
   - [Divisão do dataset](#divisão-do-dataset)
7. [Padronização e matriz X̃](#padronização-e-matriz-x̃)
   - [Desenvolvimento](#desenvolvimento)
   - [Fundamentação teórica](#fundamentação-teórica)
8. [Solução de referência θ\*](#solução-de-referência-θ)
   - [Resolução por QR](#resolução-por-qr)
   - [Verificação da decomposição QR](#verificação-da-decomposição-qr)
   - [Lado direito do sistema](#lado-direito-do-sistema)
   - [Cálculo e verificação de θ\*](#cálculo-e-verificação-de-θ)
   - [Verificação do QR e de θ\*](#verificação-do-qr-e-de-θ)
   - [Fórmulas da Hessiana e do condicionamento](#fórmulas-da-hessiana-e-do-condicionamento)
   - [Valores próprios da Hessiana e número de condição](#valores-próprios-da-hessiana-e-número-de-condição)
   - [Visualização de J em ℝ³](#visualização-de-j-em-ℝ³)
9. [Implementação de GD, SGD e mini-batch](#implementação-de-gd-sgd-e-mini-batch)
   - [Cortes de J no ponto de partida θ = 0](#cortes-de-j-no-ponto-de-partida-θ--0)
   - [Primeiro teste do gradiente descendente (lote completo)](#primeiro-teste-do-gradiente-descendente-lote-completo)
   - [Teste da função de treino com mini-batches](#teste-da-função-de-treino-com-mini-batches)
   - [Critérios de paragem e métricas](#critérios-de-paragem-e-métricas)
   - [Registos e decaimento da taxa de aprendizagem](#registos-e-decaimento-da-taxa-de-aprendizagem)
   - [Métricas de avaliação](#métricas-de-avaliação)
   - [Síntese da implementação](#síntese-da-implementação)
10. [Taxa de aprendizagem](#taxa-de-aprendizagem)
11. [Dimensão do mini-batch](#dimensão-do-mini-batch)
    - [Curiosidade: o tamanho do lote quando há vários mínimos](#curiosidade-o-tamanho-do-lote-quando-há-vários-mínimos)
12. [Inicialização](#inicialização)
13. [Decaimento da taxa de aprendizagem](#decaimento-da-taxa-de-aprendizagem)
14. [Comparação experimental](#comparação-experimental)
15. [Resultados obrigatórios](#resultados-obrigatórios)
16. [Integração e validação](#integração-e-validação)
17. [Conclusão](#conclusão)
18. [Plano de Trabalho](#plano-de-trabalho)
19. [Referências](#referências)

## Elementos da Equipa

- [Luan Ribeiro](https://github.com/Ninjaok) - 54993
- [Artur Albuquerque](https://www.linkedin.com/in/artur-albuquerque/) - 55793

## Palavras-Chave

Palavras-chave: Gradient Descent; Linear Regression; Convex Optimization; Convergence Analysis; Mean Squared Error (MSE); Stochastic Gradient Descent; Learning Rate; Condition Number; Moore-Penrose Pseudoinverse.

## Descrição

O projeto de [MMIA-projeto-1](https://github.com/Ninjaok/MMIA-projeto-1) tem como objetivo apresentar a implementação de métodos matemáticos de raiz, a exploração sistemática de hiperparâmetros, o processamento e a análise de bases de dados, bem como a avaliação crítica dos resultados obtidos. Pretende-se, assim, demonstrar competências em otimização numérica e análise de dados, aplicando conhecimentos matemáticos e computacionais na formulação de problemas de regressão como problemas de otimização.

## Como Executar o Projeto

O projeto corre localmente, sem Google Colab nem Jupyter. Todo o código está em [`projeto_gd_ccpp.py`](projeto_gd_ccpp.py), dividido em células `# %%` que também se podem correr uma a uma no VS Code ou no Spyder. As anotações e conclusões de cada secção estão na [Introducao](#introducao). O enunciado está em [`documents/enunciado_trabalho_computacional.pdf`](documents/enunciado_trabalho_computacional.pdf).

**Requisitos:** Python 3.9 ou superior, com `numpy`, `pandas` e `matplotlib` (ver [`requirements.txt`](requirements.txt)).

<p align="center">
  <img hspace="12" alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
  <img hspace="12" alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white">
  <img hspace="12" alt="Pandas" src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white">
  <img hspace="12" alt="Matplotlib" src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0iVVRGLTgiPz4KPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIyNTYiIGhlaWdodD0iMjU2Ij4KPGcgZmlsbD0ibm9uZSI%2BCjxjaXJjbGUgY3g9IjEyOCIgY3k9IjEyOCIgcj0iMTEyIiBmaWxsPSIjZmZmIi8%2BCjxnIHN0cm9rZT0iI2U2ZTZlNiIgc3Ryb2tlLWxpbmVjYXA9InNxdWFyZSIgc3Ryb2tlLXdpZHRoPSIyIj4KPHBhdGggZD0iTTEyOCAxMjhoMTA1TTEyOCAxMjhsNzQuMi03NC4yTTEyOCAxMjhWMjNNMTI4IDEyOCA1My44IDUzLjhNMTI4IDEyOEgyM00xMjggMTI4bC03NC4yIDc0LjJNMTI4IDEyOHYxMDVNMTI4IDEyOGw3NC4yIDc0LjJNMTM5LjcgMTI4YTExLjcgMTEuNyAwIDEgMC0yMy40IDAgMTEuNyAxMS43IDAgMCAwIDIzLjQgMCIvPgo8cGF0aCBkPSJNMTY0IDEyOGEzNiAzNiAwIDEgMC03MiAwIDM2IDM2IDAgMCAwIDcyIDAiLz4KPHBhdGggZD0iTTE4NyAxMjhhNTkgNTkgMCAxIDAtMTE4IDAgNTkgNTkgMCAwIDAgMTE4IDAiLz4KPHBhdGggZD0iTTIxMCAxMjhhODIgODIgMCAxIDAtMTY0IDAgODIgODIgMCAwIDAgMTY0IDAiLz4KPC9nPgo8ZyBvcGFjaXR5PSIuNiI%2BCjxwYXRoIGZpbGw9IiNmZjY4MDAiIGQ9Im0xMDcuOCAzNiAuMS43IDIwLjggOTEuMS0xLjMuNy01OS45LTcxLjgtLjUtLjYuNi0uNUE5NCA5NCAwIDAgMSAxMDcgMzYuMXoiLz4KPHBhdGggZmlsbD0iI2ZmYzQwMCIgZD0ibTU0IDkxLjUuNi4zIDczLjcgMzUuNS0uMiAxLjQtODAuNSAxNC42LS43LjItLjEtLjhhODMgODMgMCAwIDEgNi44LTUwLjV6Ii8%2BCjxwYXRoIGZpbGw9IiMyOWZmY2UiIGQ9Im0xMjcuNyAxMjcuMy43IDEuM0w5MCAxNTUuMmwtLjYuNS0uNC0uNmE0OCA0OCAwIDAgMS0zLjgtNi41bC0uMy0uNy43LS4zeiIvPgo8cGF0aCBmaWxsPSIjN2RmZjdhIiBkPSJtMTI4LjcgMTI3LjkgOS44IDU3LjYuMi43LS44LjJhNTkgNTkgMCAwIDEtMjMtLjdsLS44LS4yLjItLjcgMTMtNTd6Ii8%2BCjxwYXRoIGZpbGw9IiNmZjY4MDAiIGQ9Im0xMjguNSAxMjcuNCA3My43IDU3LjUuNi40LS41LjZhOTQgOTQgMCAwIDEtMTUuNSAxNS44bC0uNi41LS41LS42LTU4LjMtNzMuMXoiLz4KPHBhdGggZmlsbD0iIzAwNGNmZiIgZD0ibTE1MC43IDExOS44LjIuN2EyNCAyNCAwIDAgMSAxLjIgNy41di44aC0yMy42bC4xLTEuOCAyMS40LTd6Ii8%2BCjxwYXRoIGZpbGw9IiNjZWZmMjkiIGQ9Im0xNTIuMiA2MS40LjcuMmE3MSA3MSAwIDAgMSAxOS4zIDExbC42LjUtLjUuNS00My43IDU0LjktMS4zLS44IDI0LjYtNjUuNnoiLz4KPC9nPgo8ZyBmaWxsPSIjMDAwIiBvcGFjaXR5PSIuNyI%2BCjxwYXRoIGQ9Im0xMDcuOCAzNiAuMS43IDIwLjggOTEuMS0xLjMuNy01OS45LTcxLjgtLjUtLjYuNi0uNUE5NCA5NCAwIDAgMSAxMDcgMzYuMXptLTEuMiAxLjctLjMuMWE5MyA5MyAwIDAgMC0zNy43IDE5bC41LS41IDU3LjUgNjguOHoiLz4KPHBhdGggZD0ibTU0IDkxLjUuNi4zIDczLjcgMzUuNS0uMiAxLjQtODAuNSAxNC42LS43LjItLjEtLjhhODMgODMgMCAwIDEgNi44LTUwLjV6bS42IDJ2LjJhODEgODEgMCAwIDAtNi40IDQ4Ljh2LS44bDc3LjQtMTR6Ii8%2BCjxwYXRoIGQ9Im0xMjcuNyAxMjcuMy43IDEuM0w5MCAxNTUuMmwtLjYuNS0uNC0uNmE0OCA0OCAwIDAgMS0zLjgtNi41bC0uMy0uNy43LS4zem0tOCA1LjVMODcgMTQ4LjZ2LjJsLjkgMS42LjQuNyAyIDMuMS0uNC0uNnoiLz4KPHBhdGggZD0ibTEyOC43IDEyOC45IDkuOCA1Ny42LjIuNy0uOC4yYTU5IDU5IDAgMCAxLTIzLS43bC0uOC0uMi4yLS43IDEzLTU3em0tLjggNC0xMiA1Mi41aC4ycTQuNiAxIDkuMyAxLjJoMXE1LjcuMyAxMS4zLS43aC0uOHoiLz4KPHBhdGggZD0ibTEyOC41IDEyNy40IDczLjcgNTcuNS42LjQtLjUuNmE5NCA5NCAwIDAgMS0xNS41IDE1LjhsLS42LjUtLjUtLjYtNTguMy03My4xem00IDUgNTQgNjcuNi4zLS4ycTMuMy0yLjcgNi4zLTUuN2wuOS0uOXEzLjgtMy45IDcuMi04LjJsLS41LjZ6Ii8%2BCjxwYXRoIGQ9Im0xNTAuNyAxMTkuOC4yLjdhMjQgMjQgMCAwIDEgMS4yIDcuNXYuOEgxMjhsLS4yLTEuNUwxNTAgMTIwem0tMSAyLTE3IDUuNGgxOGwtLjEtLjRxMC0uOS0uMi0xLjh2LS41bC0uNS0yLjR6Ii8%2BCjxwYXRoIGQ9Im0xNTIuMiA2MS40LjcuMmE3MSA3MSAwIDAgMSAxOS4zIDExbC42LjUtLjUuNS00My43IDU0LjktMS4zLS44IDI0LjYtNjUuNnptLjkgMi0yMi43IDYwLjQgNDAuMy01MC41LS4yLS4yYTY5IDY5IDAgMCAwLTcuNC01bC0uOS0uNGE2OSA2OSAwIDAgMC05LjgtNC43eiIvPgo8L2c%2BCjxjaXJjbGUgY3g9IjEyOCIgY3k9IjEyOCIgcj0iMyIgZmlsbD0iIzRjNGM0YyIvPgo8cGF0aCBzdHJva2U9IiMxMTU1N2MiIHN0cm9rZS13aWR0aD0iNCIgZD0iTTIzMyAxMjhhMTA1IDEwNSAwIDEgMC0yMTAgMCAxMDUgMTA1IDAgMCAwIDIxMCAwIi8%2BCjwvZz4KPC9zdmc%2BCg%3D%3D">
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

python projeto_gd_ccpp.py
```

### Linux / macOS

```bash
git clone https://github.com/Ninjaok/MMIA-projeto-1.git
cd MMIA-projeto-1

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python projeto_gd_ccpp.py
```

## Objetivo

O projeto tem como objetivo compreender o comportamento dos métodos de gradiente descendente no contexto da regressão, analisando os fundamentos matemáticos que sustentam a sua aplicação em problemas de otimização. Pretende-se aprofundar a relação entre o gradiente, a matriz Hessiana e as propriedades da função de custo, em particular a convexidade e as condições que influenciam a convergência dos métodos.

Adicionalmente, procura-se avaliar a influência dos diferentes hiperparâmetros no processo de aprendizagem, identificando as condições que favorecem uma convergência eficiente e estável. Por fim, pretende-se comparar os resultados obtidos pelas três variantes, analisando as diferenças no desempenho computacional, na qualidade das soluções e na capacidade de generalização, de forma a identificar as vantagens e limitações de cada abordagem.

## Introducao

As fórmulas do relatório estão reunidas em [`documents/formulas.md`](documents/formulas.md), cada uma com um identificador (F01, F02, …). No texto, cada fórmula aparece por extenso, seguida do identificador, que liga à entrada correspondente do catálogo. As contas numéricas, passo a passo, estão em [`documents/calculos.md`](documents/calculos.md).

### Preparação e validação do dataset

Carregámos o dataset CCPP e confirmámos que contém **N = 9568 observações**, sem valores em falta. Os dados foram obtidos a partir da primeira folha do ficheiro original [`Folds5x2_pp.xlsx`](data/Folds5x2_pp.xlsx), tendo sido posteriormente exportados para [`data/dados_ccpp.csv`](data/dados_ccpp.csv).

Durante o processo de validação, identificámos **41 linhas duplicadas**, correspondentes a aproximadamente **0,43% das observações**. Estas linhas apresentam valores idênticos nas cinco colunas. Verificámos ainda que não existem observações com valores iguais nas variáveis AT, V, AP e RH, mas com valores diferentes na variável PE.

Optámos por **não remover as observações duplicadas**, uma vez que, de acordo com o enunciado, a sua remoção altera as médias e os desvios-padrão em menos de 0,03. Esta variação é considerada pouco significativa, pelo que a manutenção de todas as observações não compromete de forma relevante os resultados da análise.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 2; dados [[6]](#referências).

### Análise das estatísticas descritivas

Calculamos as estatísticas descritivas, as distribuições das 5 variáveis e a matriz de correlações. Depois identificamos as diferenças de escala e as suas consequências para a otimização.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="figures/boxplots/01_boxplot_ap.png" alt="Boxplot da AP (pressão ambiente, mbar) com a distribuição ao fundo, a média, a mediana, os outliers e as estatísticas descritivas" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="figures/boxplots/01_boxplot_at.png" alt="Boxplot da AT (temperatura ambiente, °C) com a distribuição ao fundo, a média, a mediana, os outliers e as estatísticas descritivas" width="100%">
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="figures/boxplots/01_boxplot_v.png" alt="Boxplot do V (vácuo de exaustão, cm Hg) com a distribuição ao fundo, a média, a mediana, os outliers e as estatísticas descritivas" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="figures/boxplots/01_boxplot_rh.png" alt="Boxplot da RH (humidade relativa, %) com a distribuição ao fundo, a média, a mediana, os outliers e as estatísticas descritivas" width="100%">
    </td>
  </tr>
<tr>
  <td colspan="2" align="center" valign="top">
    <img src="figures/boxplots/01_boxplot_pe.png" alt="Boxplot da PE (produção líquida de energia elétrica, MW) com a distribuição ao fundo, a média, a mediana, os outliers e as estatísticas descritivas" width="50%">
  </td>
</tr>
</table>

Os boxplots e a curtose mostram seis pontos fortes:

- **Escalas muito diferentes.** O AP concentra-se perto de 1013 mbar, enquanto o AT, o V e a RH ficam entre 0 e 100. A média do AP é 51,56 vezes a do AT. Com esta diferença, um passo adequado para um peso pode ser grande demais para outro, e por isso a secção [Padronização e matriz X̃](#padronização-e-matriz-x̃) padroniza os dados.
- **O AP quase não varia.** A caixa do AP (de Q1 a Q3) tem só 8,16 mbar, e a razão desvio/média é 0,0059, contra 0,1992 a 0,3792 nas outras explicativas. Sem padronização, a coluna do AP fica quase proporcional à coluna de 1s do termo independente b, e o efeito de b mistura-se com o do peso do AP.
- **Poucos outliers.** Só o AP (88: 15 abaixo e 73 acima) e a RH (12, todos de humidade baixa) os têm. O AT, o V e a PE não têm nenhum. Ao todo são 100 observações, cerca de 1 % dos dados.
- **Distribuições sem grande assimetria.** Em todas as variáveis a média fica perto da mediana, com uma diferença máxima de 2,82 MW na PE.
- **Nenhuma variável tem caudas pesadas.** A curtose em excesso, $k = \frac{m_4}{m_2^2} - 3$, vale 0 na normal; abaixo de 0 a distribuição é **platicúrtica** (achatada, caudas leves) e acima de 0 é **leptocúrtica** (pontiaguda, caudas pesadas). Nenhuma variável é leptocúrtica, por isso não há valores extremos a dominar o custo quadrático J nem o gradiente.
  - **AT, V e PE são platicúrticas** ($k$ = −1,04, −1,44 e −1,05). A distribuição ao fundo dos boxplots é larga e tem dois picos, que achatam a forma. O V é a variável mais achatada.
  - **AP é mesocúrtica** ($k$ = 0,09), a mais próxima da normal, com um só pico. Os seus 88 outliers não vêm de caudas pesadas, mas de a caixa ser muito estreita, o que encurta os bigodes.
  - **RH é ligeiramente platicúrtica** ($k$ = −0,44). Tem um só pico e uma cauda mais longa para a humidade baixa, onde estão os seus 12 outliers.
- **A distribuição ao fundo mostra formas que a média e a mediana escondem.**
  - **AT e PE têm dois picos**: no AT, perto de 14 °C e de 25 °C (o maior); na PE, perto de 440 MW (o maior) e de 465 MW. Os picos principais ficam em lados opostos da escala, a temperatura nos valores altos e a energia nos baixos, o que é coerente com a correlação negativa entre as duas (−0,9481).
  - **O V tem um pico estreito** perto de 41 cm Hg e uma zona larga entre 60 e 72 cm Hg. Há 13 observações entre 25,36 e 27,2 cm Hg, separadas das restantes, que começam acima de 32,8 cm Hg.
  - **O AP tem um só pico**, perto de 1013 mbar.
  - **A RH concentra-se entre 60 % e 90 %**, com uma cauda à esquerda até 25,56 %.
  - A regressão linear não exige variáveis com distribuição normal, por isso nenhuma destas formas impede o ajuste.

A RH chega a 100,16 %, com 55 observações acima de 100 %, o que não é fisicamente esperado. O dataset não documenta a causa; a explicação mais provável é ruído do sensor.

### Correlações

Medimos a relação linear entre cada par de variáveis com o coeficiente de correlação de Pearson,

```math
r_{xy} = \frac{\sum_i (x_i - \bar x)(y_i - \bar y)}{\sqrt{\sum_i (x_i - \bar x)^2}\,\sqrt{\sum_i (y_i - \bar y)^2}}, \qquad -1 \le r_{xy} \le 1.
```

> Fórmula **[F01](documents/formulas.md#f01-coeficiente-de-correlação-de-pearson)**: Coeficiente de correlação de Pearson.

Perto de 1, as duas variáveis sobem juntas; perto de −1, quando uma sobe a outra desce; perto de 0, não há relação linear. A matriz de correlações das cinco variáveis, calculada nas 9568 observações, é:

<table>
  <tr>
    <td align="center">
      <img src="figures/heatmaps/02_matriz_correlacoes.png" alt="Mapa de calor das correlações de Pearson entre AT, V, AP, RH e PE, só com os pares abaixo da diagonal" width="100%">
    </td>
  </tr>
</table>

Como a matriz é simétrica e a diagonal vale sempre 1, o mapa mostra só os 10 pares abaixo da diagonal, numa escala que vai do vermelho (−1) ao verde (+1), a passar pelo amarelo (0).

### Correlação com a PE

A tabela classifica a correlação de cada variável explicativa com a PE. O quadrado $r^2$ indica a fração da variação da PE que essa variável, sozinha, explica por uma reta.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="figures/scatter_plots/03_correlacao_pe_at.png" alt="Dispersão da PE em função da AT, com a reta dos mínimos quadrados e a banda de predição de 95 %" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="figures/scatter_plots/03_correlacao_pe_v.png" alt="Dispersão da PE em função do V, com a reta dos mínimos quadrados e a banda de predição de 95 %" width="100%">
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="figures/scatter_plots/03_correlacao_pe_ap.png" alt="Dispersão da PE em função da AP, com a reta dos mínimos quadrados e a banda de predição de 95 %" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="figures/scatter_plots/03_correlacao_pe_rh.png" alt="Dispersão da PE em função da RH, com a reta dos mínimos quadrados e a banda de predição de 95 %" width="100%">
    </td>
  </tr>
</table>

Cada gráfico mostra a nuvem de pontos da PE contra uma variável explicativa, a reta dos mínimos quadrados (a verde, a cor da PE) e a **banda de predição de 95 %** (a cinzento). A banda indica onde se espera que caia uma nova observação de PE para cada valor da variável:

```math
\hat y(x) \pm t_{0{,}975;\,n-2}\; s\, \sqrt{1 + \frac{1}{n} + \frac{(x - \bar x)^2}{S_{xx}}}, \qquad s = \sqrt{\frac{\sum_i (y_i - \hat y_i)^2}{n - 2}}, \qquad S_{xx} = \sum_i (x_i - \bar x)^2,
```

> Fórmula **[F02](documents/formulas.md#f02-banda-de-predição-de-95-)**: Banda de predição de 95 %.

com $`t_{0{,}975;\,n-2} \approx 1{,}96`$, porque $n = 9568$. O termo $1$ dentro da raiz é o ruído de cada observação; os outros dois são a incerteza da própria reta.

| Variável | Meia-largura da banda (na média de x) | Pontos dentro da banda |
| :---: | :---: | :---: |
| AT | ± 10,6 MW | 95,3 % |
| V | ± 16,5 MW | 94,2 % |
| AP | ± 28,6 MW | 95,8 % |
| RH | ± 30,8 MW | 97,5 % |

- **A largura da banda acompanha a força da correlação.** Com o AT, uma reta prevê a PE com um erro de cerca de ±10,6 MW; com a RH, o erro chega a ±30,8 MW, quase a amplitude da PE inteira (75,5 MW). Uma correlação fraca deixa a PE quase por explicar.
- **A cobertura confirma a banda.** Entre 94,2 % e 97,5 % dos pontos ficam dentro dela, perto dos 95 % esperados. Os desvios vêm de os resíduos não serem exatamente normais nem terem a mesma dispersão ao longo de x: no V, por exemplo, os pontos formam grupos verticais.
- **Porque não a banda de confiança.** A banda de confiança mostra só a incerteza da reta (sem o termo $1$). Com 9568 observações é muito estreita, de ±0,3 MW no AT a ±1 MW no AP, e ficaria escondida por baixo da linha.

- **AT é a variável com a relação linear mais forte** com a energia produzida: quando a temperatura sobe, a PE tende a descer. Sozinha, explica cerca de 90 % da variação da PE. Os boxplots mostram o mesmo: os picos principais do AT e da PE ficam em lados opostos da escala, a temperatura nos valores altos e a energia nos baixos.
- **V tem uma relação do mesmo sentido, um pouco mais fraca**, e explica cerca de 76 % da variação da PE.
- **AP e RH têm relações positivas e moderadas**: quando sobem, a PE tende a subir, mas explicam só cerca de 27 % e 15 % da variação.
- **Estes valores não se somam.** O AT e o V estão fortemente correlacionados entre si (0,8441), por isso grande parte do que o V explica já está no AT.

A classificação usa os limites |r| ≥ 0,7 (forte) e 0,3 ≤ |r| < 0,7 (moderada), escolhidos por nós como convenção.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 5.1; Aggarwal [[1]](#referências), secção 4.5.5.

### Divisão do dataset

As 9568 observações foram baralhadas com `np.random.default_rng(42).permutation` e divididas em três conjuntos, como pede o enunciado:

```math
n_{\text{treino}} = \mathrm{round}(0{,}70\, n) = 6698, \qquad n_{\text{validação}} = \mathrm{round}(0{,}15\, n) = 1435, \qquad n_{\text{teste}} = n - n_{\text{treino}} - n_{\text{validação}} = 1435.
```

> Fórmula **[F03](documents/formulas.md#f03-tamanhos-dos-conjuntos-de-treino-validação-e-teste)**: Tamanhos dos conjuntos de treino, validação e teste.

<table>
  <tr>
    <td colspan="2" align="center" valign="top">
      <img src="figures/boxplots/04_boxplot_combinado_1_treino.png" alt="Boxplots e violinos das cinco variáveis padronizadas no conjunto de treino" width="80%">
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="figures/boxplots/04_boxplot_combinado_2_validacao.png" alt="Boxplots e violinos das cinco variáveis padronizadas no conjunto de validação" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="figures/boxplots/04_boxplot_combinado_3_teste.png" alt="Boxplots e violinos das cinco variáveis padronizadas no conjunto de teste" width="100%">
    </td>
  </tr>
</table>

Cada gráfico mostra as cinco variáveis de um conjunto, padronizadas com μ e σ do **treino** para caberem no mesmo eixo; a linha $z = 0$ é a média do treino. Os três conjuntos têm caixas e violinos quase iguais, ou seja, a divisão ao acaso manteve a mesma distribuição em todos.

| Conjunto | n | % | Média da PE (MW) | Uso |
| --- | :---: | :---: | :---: | --- |
| Treino | 6698 | 70 % | 454,41 | ajustar θ e calcular μ e σ |
| Validação | 1435 | 15 % | 454,77 | escolher η, B e decaimento |
| Teste | 1435 | 15 % | 453,76 | avaliação final |

- **Reprodutível.** A semente 42 fixa a permutação: correr o script outra vez dá exatamente os mesmos três conjuntos.
- **Sem perdas nem sobreposições.** O teste é calculado por subtração, para que os três tamanhos somem sempre 9568. As interseções treino ∩ validação, treino ∩ teste e validação ∩ teste têm 0 linhas, e a união tem 9568 linhas diferentes.
- **X e y alinhados.** Em cada conjunto, X e y saem dos mesmos índices, por isso cada linha de X corresponde ao seu valor de PE.
- **Conjuntos representativos.** A média e o desvio-padrão da PE são quase iguais nos três conjuntos (diferença máxima de 1,0 MW na média), por isso nenhum fica com uma parte "mais fácil" ou "mais difícil" dos dados.
- **O teste fica de fora até ao fim.** Nenhuma decisão (padronização, η, B, decaimento) usa o teste; só assim o erro de teste estima o desempenho em dados novos.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 5.2.

## Padronização e matriz X̃

Padronizámos as variáveis explicativas por causa das diferenças de escala encontradas na Análise exploratória. A média do AP é 51,56 vezes maior do que a do AT. O desvio-padrão do AP é pequeno em relação à sua média, por isso a coluna do AP fica quase proporcional à coluna de 1s de X̃. Com variáveis em escalas tão diferentes, um tamanho de passo adequado para um peso pode ser demasiado grande para outro, e o gradiente descendente pode oscilar e convergir devagar. O efeito no condicionamento de X̃ᵀX̃ será quantificado na Solução de referência θ*.

Cada valor foi transformado com a fórmula (x − μ) / σ, que subtrai a média da variável e divide pelo seu desvio-padrão. Um valor padronizado indica a quantos desvios-padrão a observação está da média: um valor positivo fica acima da média e um negativo fica abaixo. Por exemplo, a primeira observação do treino tem AT = 13,70 °C, que passa a −0,7966 depois da padronização.

A média e o desvio-padrão de AT, V, AP e RH foram calculados só no treino, com o desvio-padrão a dividir por n (`ddof=0`). Depois de padronizado, o treino tem média 0 e desvio-padrão 1 em todas as variáveis. A validação e o teste foram padronizados com os mesmos valores do treino, e as suas médias ficaram entre −0,0412 e 0,0536.

A coluna de 1s do termo independente foi acrescentada depois da padronização, por isso não foi padronizada. Obtivemos seis matrizes X̃ de 5 colunas (1, AT, V, AP, RH): treino, validação e teste, cada uma na versão bruta e na padronizada. A resposta PE não foi padronizada e mantém-se em MW.

### Desenvolvimento

### Fundamentação teórica

Antes de correr qualquer algoritmo, convém conhecer o "terreno" que ele vai percorrer. Esta secção mostra que a função de custo da regressão linear tem a forma de uma taça: tem um único ponto mais baixo e nenhum buraco secundário onde o gradiente descendente possa ficar preso. As provas completas, passo a passo e testadas num exemplo pequeno, estão em [`documents/fundamentacao_derivacao.md`](documents/fundamentacao_derivacao.md).

**A função de custo.** Para cada observação, o resíduo $r_i$ é a diferença entre a PE prevista pelo modelo e a PE real. A função de custo J é a média dos quadrados dos resíduos, a dividir por 2. O ½ serve só para simplificar a derivada.

```math
J(w, b) = \frac{1}{2N}\sum_{i=1}^{N}\left(w^\top x_i + b - y_i\right)^2 = \frac{1}{2N}\sum_{i=1}^{N} r_i^2, \qquad r_i = w^\top x_i + b - y_i
```

> Fórmula **[F06](documents/formulas.md#f06-função-de-custo-jw-b)**: Função de custo J(w, b).

Juntando o termo independente b e os pesos w num único vetor θ, a mesma função escreve-se de forma compacta com a matriz X̃:

```math
J(\theta) = \frac{1}{2N}\left\lVert \tilde X\theta - y \right\rVert_2^2
```

> Fórmula **[F07](documents/formulas.md#f07-função-de-custo-na-forma-matricial)**: Função de custo na forma matricial.

**O gradiente.** O gradiente indica, para cada parâmetro, para que lado J aumenta e com que rapidez. O gradiente descendente dá um passo no sentido contrário. Derivando a soma termo a termo:

```math
\frac{\partial J}{\partial w_j} = \frac{1}{2N}\sum_{i=1}^{N} 2\, r_i\, x_{ij} = \frac{1}{N}\sum_{i=1}^{N} r_i\, x_{ij}, \qquad \frac{\partial J}{\partial b} = \frac{1}{2N}\sum_{i=1}^{N} 2\, r_i = \frac{1}{N}\sum_{i=1}^{N} r_i
```

> Fórmula **[F08](documents/formulas.md#f08-derivadas-parciais-de-j)**: Derivadas parciais de J.

```math
\boxed{\nabla_w J(w, b) = \frac{1}{N}\sum_{i=1}^{N} r_i\, x_i, \qquad \frac{\partial J}{\partial b} = \frac{1}{N}\sum_{i=1}^{N} r_i}
```

> Fórmula **[F09](documents/formulas.md#f09-gradiente-de-j-em-relação-a-w-e-b)**: Gradiente de J em relação a w e b.

As fórmulas têm uma leitura direta. A derivada em ordem a b é a média dos resíduos: se o modelo prevê, em média, acima do real, b deve descer. A derivada em ordem a cada peso $w_j$ é a média dos resíduos multiplicados pela variável $x_j$, por isso as observações com maior erro e maior valor de $x_j$ pesam mais na correção.

Em forma matricial, abrindo o quadrado e derivando, chega-se ao mesmo resultado. É esta a fórmula que o código calcula em cada iteração:

```math
\left\lVert \tilde X\theta - y \right\rVert^2 = \theta^\top \tilde X^\top \tilde X\, \theta - 2\, y^\top \tilde X\, \theta + y^\top y
```

> Fórmula **[F10](documents/formulas.md#f10-expansão-do-quadrado-do-resíduo)**: Expansão do quadrado do resíduo.

```math
\nabla \left\lVert \tilde X\theta - y \right\rVert^2 = 2\tilde X^\top \tilde X\,\theta - 2\tilde X^\top y \qquad\Longrightarrow\qquad \boxed{\nabla J(\theta) = \frac{1}{N}\tilde X^\top\left(\tilde X\theta - y\right)}
```

> Fórmula **[F11](documents/formulas.md#f11-gradiente-na-forma-matricial)**: Gradiente na forma matricial.

**A Hessiana.** A Hessiana H reúne as segundas derivadas de J. Mede a curvatura da taça, ou seja, quão depressa o gradiente muda quando os parâmetros mudam:

```math
\boxed{H = \nabla^2 J(\theta) = \frac{1}{N}\tilde X^\top \tilde X}, \qquad H_{jk} = \frac{\partial^2 J}{\partial\theta_j\,\partial\theta_k} = \frac{1}{N}\sum_{i=1}^{N}\tilde x_{ij}\,\tilde x_{ik}
```

> Fórmula **[F12](documents/formulas.md#f12-hessiana-de-j)**: Hessiana de J.

H não depende de θ, só dos dados: a curvatura é a mesma em todos os pontos, como numa parábola. Com dados padronizados, a diagonal de H tem só 1s e, fora da diagonal, aparecem as correlações entre as variáveis explicativas ([prova](documents/padronizacao_derivacao.md#8-prova-com-dados-padronizados-a-hessiana-é-a-matriz-de-correlações)).

**Convexidade.** A curvatura numa direção qualquer $v$ é uma soma de quadrados, por isso nunca é negativa:

```math
v^\top H\, v = \frac{1}{N}\, v^\top\tilde X^\top\tilde X\, v = \frac{1}{N}\,(\tilde X v)^\top(\tilde X v) = \frac{1}{N}\left\lVert \tilde X v \right\rVert_2^2 \;\ge\; 0
```

> Fórmula **[F13](documents/formulas.md#f13-hessiana-semidefinida-positiva)**: Hessiana semidefinida positiva.

Isto quer dizer que J é convexa: em nenhuma direção a superfície se curva para baixo. Vale para quaisquer dados.

A curvatura só pode ser zero numa direção se uma das colunas de X̃ se puder escrever à custa das outras. Por exemplo, se o AP fosse sempre 1013, a sua coluna seria 1013 vezes a coluna de 1s. Nesse caso, b e $w_{AP}$ podiam compensar-se um ao outro sem alterar J, e haveria infinitos mínimos. No CCPP isso não acontece: as 5 colunas são independentes e todos os valores próprios de H são positivos (o menor é 0,1021 nos dados padronizados e 2,35 × 10⁻⁵ nos brutos). Logo:

```math
\mathrm{rank}(\tilde X) = 5 \;\Longrightarrow\; v^\top H v > 0 \ \ \forall\, v \ne 0 \;\Longrightarrow\; H \text{ definida positiva} \;\Longrightarrow\; J \text{ estritamente convexa} \;\Longrightarrow\; \theta^* \text{ único}
```

> Fórmula **[F14](documents/formulas.md#f14-convexidade-estrita-e-unicidade-do-mínimo)**: Convexidade estrita e unicidade do mínimo.

Nos dados brutos, o menor valor próprio está muito perto de zero. O AP varia pouco em relação ao seu valor médio, por isso a sua coluna é quase um múltiplo da coluna de 1s. A taça fica quase plana nessa direção e parece mais uma ravina comprida do que uma taça redonda. É esta a origem do mau condicionamento estudado na secção seguinte.

**O que isto significa para o gradiente descendente.** Uma função convexa fica sempre acima dos seus planos tangentes:

```math
J(\theta) \ge J(\theta_0) + \nabla J(\theta_0)^\top (\theta - \theta_0) \quad \text{para quaisquer } \theta, \theta_0.
```

> Fórmula **[F15](documents/formulas.md#f15-desigualdade-de-convexidade)**: Desigualdade de convexidade.

Num ponto onde o gradiente é zero, o plano tangente é horizontal, e J não pode descer abaixo dele em parte nenhuma. Daqui saem três consequências práticas:

1. **Não há mínimos falsos.** Qualquer ponto onde o gradiente se anula é o mínimo global, por isso o algoritmo não fica preso a meio do caminho.
2. **A inicialização não muda o destino.** Como o mínimo é único, todas as inicializações levam ao mesmo θ\*, se o algoritmo convergir. Só muda o número de iterações.
3. **Parar quando o gradiente é pequeno faz sentido, mas com cuidado.** O gradiente só é zero em θ\*, por isso o critério $\lVert\nabla J(\theta)\rVert < \varepsilon$ é razoável. Mas numa zona quase plana o gradiente é pequeno mesmo longe do fundo. A distância ao mínimo fica limitada por $`\lVert\theta - \theta^*\rVert \le \lVert\nabla J(\theta)\rVert / \lambda_{\min}`$: cerca de 9,8·ε nos dados padronizados, mas cerca de 4,3 × 10⁴·ε nos brutos.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 3.1; Aggarwal [[1]](#referências), secções 3.3.7 (matrizes simétricas), 4.3 (convexidade) e 4.7 (regressão linear).

## Solução de referência θ\*

A solução de referência θ\* é o mínimo exato de J no treino. Serve para medir até onde chegam o GD, o SGD e o mini-batch, através da distância ‖θ − θ\*‖. Calculámo-la por decomposição QR, sem formar nem inverter X̃ᵀX̃, e confirmámo-la pela pseudoinversa. As contas numéricas desta secção estão em [`documents/calculos.md`](documents/calculos.md#1-solução-de-referência).

**Equações normais.** No mínimo, o gradiente anula-se. Multiplicando por $N > 0$ e distribuindo:

```math
\nabla J(\theta^*) = \frac{1}{N}\tilde X^\top\left(\tilde X\theta^* - y\right) = 0 \;\Longrightarrow\; \tilde X^\top\tilde X\theta^* - \tilde X^\top y = 0 \;\Longrightarrow\; \boxed{\tilde X^\top\tilde X\,\theta^* = \tilde X^\top y}
```

> Fórmula **[F16](documents/formulas.md#f16-equações-normais)**: Equações normais.

São 5 equações lineares em 5 incógnitas. Geometricamente, $`\tilde X^\top r^* = 0`$: no ótimo, o vetor dos resíduos é perpendicular a todas as colunas de $\tilde X$.

**Porquê QR e não a inversa.** O número de condição κ mede quanto uma matriz amplifica os erros de arredondamento: com cerca de 16 algarismos significativos em vírgula flutuante, κ ≈ 10ᵏ pode custar até k algarismos. Formar X̃ᵀX̃ eleva o condicionamento ao quadrado, κ(X̃ᵀX̃) = κ(X̃)². Nos dados brutos, κ(X̃ᵀX̃) ≈ 4,4 × 10¹⁰, o que pode custar 10 algarismos; a QR trabalha com κ(X̃) ≈ 2,1 × 10⁵, que custa no máximo 5.

### Resolução por QR

Com X̃ = QR, em que Q (6698 × 5) tem colunas ortonormais, QᵀQ = I, e R (5 × 5) é triangular superior com diagonal sem zeros, as equações normais simplificam-se:

```math
(QR)^\top(QR)\,\theta^* = (QR)^\top y \;\Longrightarrow\; R^\top \underbrace{Q^\top Q}_{=\,I} R\,\theta^* = R^\top Q^\top y \;\Longrightarrow\; R^\top\left(R\theta^* - Q^\top y\right) = 0 \;\Longrightarrow\; \boxed{R\,\theta^* = Q^\top y}
```

> Fórmula **[F17](documents/formulas.md#f17-resolução-por-decomposição-qr)**: Resolução por decomposição QR.

Como Rᵀ é invertível, Rᵀv = 0 implica v = 0, e fica só o sistema triangular Rθ\* = Qᵀy. Resolve-se por substituição regressiva, da última equação para a primeira, sem calcular nenhuma inversa:

```math
\theta_k = \frac{\left(Q^\top y\right)_k - \sum_{l > k} R_{kl}\,\theta_l}{R_{kk}}, \qquad k = 5, 4, \dots, 1
```

> Fórmula **[F18](documents/formulas.md#f18-substituição-regressiva)**: Substituição regressiva.

No código, `np.linalg.qr` calcula Q e R, e `np.linalg.solve(R, Qt_y)` resolve o sistema triangular.

### Verificação da decomposição QR

Antes de usar Q e R, confirmámos que o produto Q·R reconstrói a matriz X̃ do treino padronizado (6698 × 5). A comparação exata (`np.array_equal`) falha, como é normal em vírgula flutuante, e a comparação com tolerância (`np.allclose`) passa. A maior diferença entre Q·R e X̃ é 5,7 × 10⁻¹⁴, para entradas que estão em geral entre −4 e 4: a reconstrução é exata até ao arredondamento da máquina. O valor desta diferença pode mudar de máquina para máquina.

### Lado direito do sistema

O vetor Qᵀy tem 5 valores, um por coluna de Q, e cada um é a projeção de y nessa coluna:

Qᵀy = (−37 189,35; −1328,96; −180,11; 58,93; −145,14).

Estes valores ainda não são os parâmetros do modelo. É a matriz R que liga as colunas de Q às colunas de X̃, e os parâmetros saem da resolução de Rθ = Qᵀy. O primeiro valor já mostra qual vai ser o termo independente. A primeira coluna de Q é a coluna de 1s normalizada, por isso esse valor é √N vezes a média da PE, com o sinal trocado pela convenção do NumPy. Como as colunas padronizadas são perpendiculares à coluna de 1s, a primeira equação do sistema só envolve b, e b\* sai igual à média da PE no treino ([conta](documents/calculos.md#11-matriz-r-e-lado-direito)).

### Cálculo e verificação de θ\*

Como R é triangular superior, `np.linalg.solve` resolve Rθ = Qᵀy por substituição. Pela ordem b, AT, V, AP e RH:

| | b | w_AT | w_V | w_AP | w_RH |
| --- | ---: | ---: | ---: | ---: | ---: |
| θ\* (dados padronizados) | 454,408 | −14,8587 | −2,9385 | 0,2864 | −2,3104 |
| θ\* (dados brutos) | 469,1679 | −1,9910 | −0,2303 | 0,0479 | −0,1592 |

Para confirmar, calculámos θ\* de novo com `np.linalg.lstsq`, que resolve os mínimos quadrados por outro método, a decomposição em valores singulares (a via da pseudoinversa). Os dois vetores coincidem (`np.allclose` devolve `True`), e X̃ tem característica 5: as cinco colunas são linearmente independentes, a condição de unicidade da [Fundamentação teórica](#fundamentação-teórica).

As duas linhas da tabela descrevem o mesmo modelo. Os pesos brutos são os padronizados a dividir pelo desvio-padrão de cada variável, por exemplo −14,8587/7,4629 = −1,991 MW por °C, e as previsões são iguais ([conta](documents/calculos.md#14-pesos-em-unidades-originais)). Como teste final, a previsão da primeira linha do treino, feita à mão com θ\*, é 469,01 MW, para uma PE real de 463,99 MW ([conta](documents/calculos.md#13-previsão-da-primeira-linha-do-treino)).

### Verificação do QR e de θ\*

Além da reconstrução Q·R = X̃, confirmámos as outras duas propriedades da decomposição, QᵀQ = I e R triangular superior: os três testes com `np.allclose` devolvem `True`. Depois verificámos que θ\* é mesmo o mínimo. Com os resíduos r = X̃θ\* − y, o gradiente ∇J(θ\*) = (1/N)·X̃ᵀr tem as cinco componentes abaixo de 10⁻¹² em valor absoluto (a maior é 4,1 × 10⁻¹³), o que é zero à precisão da máquina. Nos dados brutos, o erro máximo da reconstrução é 1,6 × 10⁻¹¹ e o gradiente fica abaixo de 10⁻⁹ (5,0 × 10⁻¹⁰): os erros são maiores, por causa da escala do AP, mas continuam desprezáveis.

Um gradiente nulo garante um ponto estacionário. Que esse ponto é o único mínimo global mostra-se com a expansão exata de J em torno de θ\*, que usa $`\tilde X^\top r^* = 0`$:

```math
J(\theta^* + d) = \frac{1}{2N}\left\lVert r^* + \tilde X d \right\rVert^2 = \underbrace{\frac{1}{2N}\lVert r^*\rVert^2}_{J(\theta^*)} + \underbrace{d^\top\left(\tfrac{1}{N}\tilde X^\top r^*\right)}_{=\,0} + \frac{1}{2N}\lVert\tilde X d\rVert^2 \;\Longrightarrow\; \boxed{J(\theta^* + d) = J(\theta^*) + \tfrac{1}{2}\, d^\top H\, d}
```

> Fórmula **[F19](documents/formulas.md#f19-expansão-de-j-em-torno-de-θ)**: Expansão de J em torno de θ*.

Como todos os valores próprios de H são positivos (o menor é 0,1021), $d^\top H d > 0$ para qualquer $d \ne 0$: qualquer afastamento de θ\* aumenta J. A igualdade é exata, e não uma aproximação, porque J é quadrática. Substituindo X̃ᵀy = X̃ᵀX̃θ\* no gradiente, obtém-se ainda uma forma que vai ser usada na implementação:

```math
\boxed{\nabla J(\theta) = H\,(\theta - \theta^*)}
```

> Fórmula **[F20](documents/formulas.md#f20-gradiente-em-função-de-θ--θ)**: Gradiente em função de θ − θ*.

### Fórmulas da Hessiana e do condicionamento

Os valores próprios λ de H resolvem Hv = λv e são as curvaturas de J nas direções principais, os vetores próprios v. Deles saem três números: o número de condição κ, o maior passo que o GD aceita e a forma das curvas de nível.

```math
\kappa = \frac{\lambda_{\max}}{\lambda_{\min}}, \qquad 0 < \eta < \frac{2}{\lambda_{\max}}, \qquad \frac{\text{eixo maior}}{\text{eixo menor}} = \sqrt{\kappa}
```

> Fórmula **[F21](documents/formulas.md#f21-número-de-condição-e-limite-da-taxa-de-aprendizagem)**: Número de condição e limite da taxa de aprendizagem.

O limite de η vem do caso a uma dimensão. Em $J(\theta) = \frac{\lambda}{2}\theta^2$, um passo de GD dá $`\theta_{\text{novo}} = (1 - \eta\lambda)\,\theta`$, que só converge se $\lvert 1 - \eta\lambda\rvert < 1$, ou seja, $0 < \eta < 2/\lambda$. Com várias direções, manda a de maior curvatura. As curvas de nível J = c são elipses com semieixos proporcionais a $1/\sqrt{\lambda}$, daí a razão √κ entre o eixo maior e o menor.

Nos dados padronizados, H é a matriz de correlações das variáveis explicativas no treino, com a linha e a coluna de b à parte ([prova](documents/padronizacao_derivacao.md#8-prova-com-dados-padronizados-a-hessiana-é-a-matriz-de-correlações)):

```math
H_{\text{pad}} \approx \begin{bmatrix} 1 & 0 & 0 & 0 & 0 \\ 0 & 1 & 0{,}8456 & -0{,}5029 & -0{,}5407 \\ 0 & 0{,}8456 & 1 & -0{,}4121 & -0{,}3096 \\ 0 & -0{,}5029 & -0{,}4121 & 1 & 0{,}1020 \\ 0 & -0{,}5407 & -0{,}3096 & 0{,}1020 & 1 \end{bmatrix}
```

> Fórmula **[F22](documents/formulas.md#f22-hessiana-com-dados-padronizados)**: Hessiana com dados padronizados.

A primeira linha e a primeira coluna só têm o 1 da diagonal: a coluna de 1s é perpendicular às variáveis centradas, por isso b não interage com os pesos. O maior valor fora da diagonal, 0,8456, é a correlação entre AT e V no treino.

### Valores próprios da Hessiana e número de condição

| | $\lambda_1$ | $\lambda_2$ | $\lambda_3$ | $\lambda_4$ | $\lambda_5$ |
| --- | --- | --- | --- | --- | --- |
| Padronizado | 0,1021 | 0,5555 | 0,9069 | 1,0000 | 2,4354 |
| Bruto | $2{,}35 \times 10^{-5}$ | 9,07 | 135,4 | 286,7 | $1{,}035 \times 10^{6}$ |

| | Padronizado | Bruto |
| --- | --- | --- |
| $\kappa = \lambda_{\max}/\lambda_{\min}$ | $2{,}4354 / 0{,}1021 = 23{,}84$ | $1{,}0354 \times 10^{6} / 2{,}3466 \times 10^{-5} = 4{,}41 \times 10^{10}$ |
| $\eta_{\max} = 2/\lambda_{\max}$ | $2 / 2{,}4354 = 0{,}821$ | $2 / 1{,}0354 \times 10^{6} = 1{,}93 \times 10^{-6}$ |
| $\sqrt{\kappa}$ (forma das curvas de nível) | $4{,}88$ (taça ligeiramente oval) | $2{,}10 \times 10^{5}$ (ravina) |

Nos dados padronizados, os valores próprios vão de 0,1021 a 2,4354 e κ = 23,84: a taça é ligeiramente oval, com eixos na razão 4,9 : 1, e o GD converge com qualquer η < 0,821. O valor próprio 1 corresponde à direção de b. O menor está na direção em que AT e V variam em sentidos opostos (vetor próprio com −0,77 em AT e +0,57 em V). Como as duas variáveis têm correlação 0,85, mexer numa contra a outra quase não muda as previsões, e J é aí quase plana.

Nos dados brutos, os valores próprios vão de 2,35 × 10⁻⁵ a 1,04 × 10⁶ e κ = 4,41 × 10¹⁰. O maior vem do AP: $H_{44} = \frac{1}{N}\sum_i AP_i^2 \approx 1013^2 \approx 1{,}03 \times 10^{6}$. O menor vem da direção em que b e w_AP se compensam, porque a coluna do AP é quase 1013 vezes a coluna de 1s. O GD só converge com η < 1,93 × 10⁻⁶ e, com esse passo, a direção mais plana encolhe por iteração um fator 1 − 4,5 × 10⁻¹¹: na prática, não se move ([contas](documents/calculos.md#2-hessiana-e-condicionamento)).

### Visualização de J em ℝ³

Como J depende de 5 parâmetros, os gráficos mostram um corte: variam só b e w_AP, e os outros três parâmetros ficam fixos em θ\*.

Sem padronização, a superfície é uma ravina. As curvas de nível são retas quase paralelas: elipses tão alongadas que não fecham dentro da janela. O fundo da ravina segue a direção em que subir b em cerca de 1013 e descer w_AP em 1 deixa as previsões quase iguais, porque o AP varia pouco em torno de 1013 mbar. Com ±300 em b e apenas ±0,3 em w_AP, J chega a 182 401 num canto da janela e fica perto do mínimo no canto oposto ([conta](documents/calculos.md#24-valores-de-j-nas-janelas-dos-gráficos-3d)).

Com padronização, a superfície é uma taça e as curvas de nível são círculos centrados em θ\*. Neste corte, as duas curvaturas valem 1, porque a coluna de 1s e a do AP padronizado são perpendiculares e têm a mesma escala. Com uma janela de ±20 nos dois parâmetros, J só chega a 410. O κ = 23,84 do modelo completo vem de outras direções, sobretudo do par AT e V, que este corte não mostra.

Na taça, o gradiente aponta para θ\*. Na ravina, aponta quase perpendicularmente ao fundo: o método oscila entre as paredes e avança devagar ao longo do vale.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="figures/surfaces/05_superficie_sem_padronizacao.png" alt="Superfície de J sem padronização" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="figures/surfaces/05_curvas_de_nivel_sem_padronizacao.png" alt="Curvas de nível de J sem padronização" width="100%">
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="figures/surfaces/05_superficie_com_padronizacao.png" alt="Superfície de J com padronização" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="figures/surfaces/05_curvas_de_nivel_com_padronizacao.png" alt="Curvas de nível de J com padronização" width="100%">
    </td>
  </tr>
</table>

### Conclusões da solução de referência e do condicionamento

**O custo mínimo.** No treino, J(θ\*) = 10,2788, o que corresponde a um MSE de 20,56 e a um RMSE de 4,53 MW. Nenhum algoritmo pode descer abaixo deste custo no treino, e ‖θ − θ\*‖ mede quanto falta a cada um.

**A leitura dos pesos.** Os pesos padronizados dão a variação da PE por desvio-padrão de cada variável. O AT domina, com −14,86 MW por desvio-padrão (−1,991 MW por °C), contra menos de 3 MW em valor absoluto nas outras três. O termo independente é a média da PE no treino. O peso do RH é negativo apesar da correlação positiva com a PE (0,3898), porque mede o efeito do RH com AT, V e AP fixos.

**O critério de paragem pelo gradiente.** Como ∇J(θ) = H(θ − θ\*), qualquer θ cumpre ‖θ − θ\*‖ ≤ ‖∇J(θ)‖/λmin ≈ 9,8·‖∇J(θ)‖ nos dados padronizados: parar com ‖∇J‖ < ε deixa θ a menos de cerca de 10ε de θ\*. O próprio θ\* tem gradiente da ordem de 10⁻¹³ (10⁻¹⁰ nos dados brutos), por isso tolerâncias abaixo de 10⁻¹² não são atingíveis.

**O número de iterações.** Com η = 1/λmax, o erro na direção mais plana diminui por um fator 1 − 1/κ em cada iteração. Reduzi-lo um milhão de vezes exige cerca de 320 iterações nos dados padronizados e cerca de 6 × 10¹¹ nos brutos ([conta](documents/calculos.md#23-iterações-necessárias)):

```math
k = \frac{\ln\left(10^{-6}\right)}{\ln\left(1 - 1/\kappa\right)}: \qquad k_{\text{pad}} = \frac{-13{,}82}{\ln(1 - 1/23{,}84)} = \frac{-13{,}82}{-0{,}0429} \approx 322, \qquad k_{\text{bruto}} \approx 4{,}41 \times 10^{10} \times 13{,}82 \approx 6 \times 10^{11}
```

> Fórmula **[F23](documents/formulas.md#f23-iterações-necessárias-em-função-de-κ)**: Iterações necessárias em função de κ.

**A configuração das experiências.** As experiências usam os dados padronizados, em que todos os passos da grelha sugerida no enunciado, de 10⁻⁵ a 10⁻¹, ficam abaixo do limite 0,82. Nos dados brutos, esses passos estão todos acima de 1,93 × 10⁻⁶ e o GD diverge. A comparação pedida no enunciado exige aí passos menores, e mesmo com eles não se espera convergência num número razoável de épocas.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 3.2; Aggarwal [[1]](#referências), secções 2.7.2 (decomposição QR), 2.8.1 (pseudoinversa), 2.9 (matrizes mal condicionadas), 3.3.7 (matrizes simétricas) e 4.7 (regressão linear).

## Implementação de GD, SGD e mini-batch

Implementámos os três algoritmos de raiz em NumPy, sem otimizadores prontos. Uma só função, `treinar_mix_gd_c_criterios`, cobre as três variantes, e é o tamanho do lote B que decide qual delas corre. A função aceita os parâmetros pedidos no enunciado (taxa de aprendizagem, número máximo de épocas, inicialização, dimensão do mini-batch, embaralhamento e semente) e ainda critérios de paragem, um conjunto de validação e um decaimento da taxa de aprendizagem.

**Regra de atualização.** As três variantes usam o mesmo passo, $`\theta \leftarrow \theta - \eta\, g`$, e diferem apenas no lote $\mathcal{B}$ de $B$ linhas usado para estimar o gradiente:

```math
g_{\mathcal{B}}(\theta) = \frac{1}{B}\sum_{i \in \mathcal{B}} \tilde x_i\left(\tilde x_i^\top\theta - y_i\right) = \frac{1}{B}\,\tilde X_{\mathcal{B}}^\top\left(\tilde X_{\mathcal{B}}\theta - y_{\mathcal{B}}\right)
```

> Fórmula **[F24](documents/formulas.md#f24-gradiente-de-um-mini-batch)**: Gradiente de um mini-batch.

| Variante | Lote | Atualizações por época |
| --- | --- | --- |
| GD | $B = N$ (todo o treino, $g = \nabla J$ exato) | $1$ |
| Mini-batch | $1 < B < N$ | $\lceil N/B \rceil$ |
| SGD | $B = 1$ | $N$ |

Em cada época, as linhas do treino são baralhadas com a semente indicada e divididas em lotes consecutivos de B linhas; o último lote pode ser mais pequeno. O ponto de partida vem da função `inicializar_theta`: θ₀ = 0, ou valores aleatórios normais de média 0 e desvio-padrão 0,01 ou 100.

**Equação do erro do GD.** Com $`e_k = \theta_k - \theta^*`$ e $\nabla J(\theta_k) = H e_k$ (F20), cada passo de GD dá:

```math
e_{k+1} = \theta_k - \eta\, H e_k - \theta^* = (I - \eta H)\, e_k
```

> Fórmula **[F25](documents/formulas.md#f25-erro-do-gd-a-cada-iteração)**: Erro do GD a cada iteração.

Escrevendo $H = V\Lambda V^\top$ (teorema espectral, $V$ ortogonal) e $c_k = V^\top e_k$, cada componente evolui de forma independente:

```math
\boxed{c_{k+1,\,j} = (1 - \eta\lambda_j)\, c_{k,\,j}} \qquad\Longrightarrow\qquad c_{k,\,j} = (1 - \eta\lambda_j)^k\, c_{0,\,j}
```

> Fórmula **[F26](documents/formulas.md#f26-erro-nas-direções-próprias-da-hessiana)**: Erro nas direções próprias da Hessiana.

O erro diminui em todas as direções se $\lvert 1 - \eta\lambda_j\rvert < 1$ para todo o $j$, ou seja, $0 < \eta\lambda_j < 2$. A condição mais exigente é a do maior valor próprio:

```math
\boxed{0 < \eta < \frac{2}{\lambda_{\max}}}
```

> Fórmula **[F27](documents/formulas.md#f27-condição-de-convergência-do-gd)**: Condição de convergência do GD.

Com $\eta = 1/\lambda_{\max}$, a direção mais lenta encolhe por $1 - \lambda_{\min}/\lambda_{\max} = 1 - 1/\kappa$ em cada passo: é por isso que o número de condição controla a velocidade. Esta recursão explica o primeiro teste abaixo, o limite de η na [Taxa de aprendizagem](#taxa-de-aprendizagem) e o efeito da [Inicialização](#inicialização).

### Cortes de J no ponto de partida θ = 0

Cada gráfico mostra como varia J quando muda um só parâmetro e os outros quatro ficam em 0. Nos dados padronizados, cada corte é uma parábola de curvatura 1, e a inclinação da tangente em 0 é a componente correspondente de `gradiente_J`: −454,41 em b, 16,24 em w_AT, 14,91 em w_V, −8,73 em w_AP e −6,66 em w_RH. O gradiente descendente anda no sentido contrário: sobe b, w_AP e w_RH e desce w_AT e w_V.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="figures/line_charts/06_b.png" alt="b: gradiente = -454.41" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="figures/line_charts/06_w_at.png" alt="w_AT: gradiente = 16.24" width="100%">
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="figures/line_charts/06_w_v.png" alt="w_V: gradiente = 14.91" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="figures/line_charts/06_w_ap.png" alt="w_AP: gradiente = -8.73" width="100%">
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center" valign="top">
      <img src="figures/line_charts/06_w_rh.png" alt="w_RH: gradiente = -6.66" width="50%">
    </td>
  </tr>
</table>

A componente de b é cerca de 28 vezes a maior das outras, e o corte de b é mais de 700 vezes mais profundo (cerca de −103 000, contra no máximo −132). O primeiro passo altera, por isso, sobretudo o termo independente.

O mínimo do corte de b, 454,41, coincide com o b de θ\*, porque a coluna de 1s é perpendicular às colunas padronizadas. Nos pesos isso não acontece: os mínimos dos cortes são −16,24, −14,91, 8,73 e 6,66, e em θ\* os mesmos pesos valem −14,86, −2,94, 0,29 e −2,31; no RH até o sinal muda. Cada corte equivale a uma regressão com uma só variável, e a diferença vem das correlações entre as variáveis, sobretudo entre AT e V. Por isso, ajustar cada parâmetro uma vez a partir de θ = 0 não chega a θ\*: o gradiente descendente atualiza os cinco em conjunto e repete o passo até convergir ([contas](documents/calculos.md#31-cortes-de-j-em-θ--0)).

### Primeiro teste do gradiente descendente (lote completo)

Com θ₀ = 0, η = 0,5 e 200 épocas nos dados padronizados, o GD chega a ‖θ − θ\*‖ = 2,9 × 10⁻⁴. J desce de 103 389,71 para 10,278832, a cerca de 4 × 10⁻⁹ do mínimo calculado na [Solução de referência θ\*](#solução-de-referência-θ). As diferenças que restam estão na quarta casa decimal de w_AT, w_V e w_RH.

A recursão do erro explica estes números. Em cada época, a componente do erro em cada direção própria é multiplicada por 1 − ηλ. Na direção de b, com λ = 1, o fator é 0,5, e o erro inicial de 454 fica abaixo de 10⁻⁹ ao fim de cerca de 40 épocas. Na direção de λmax = 2,4354, o fator é −0,22: essa componente troca de sinal em cada época, mas encolhe, porque η = 0,5 está abaixo do limite 0,82. A direção mais lenta é a de λmin = 0,1021, ligada sobretudo ao par AT e V, com fator 0,949. Ao fim de 200 épocas resta cerca de 3 × 10⁻⁵ do erro inicial nessa direção, e é daí que vêm as diferenças na quarta casa decimal.

Aplicada ao erro inicial, a recursão prevê ‖θ₂₀₀ − θ\*‖ = 2,8698 × 10⁻⁴, igual ao valor medido em dez algarismos significativos ([contas](documents/calculos.md#32-primeiro-teste-do-gd)). A implementação faz, portanto, exatamente o passo de GD da teoria.

### Teste da função de treino com mini-batches

Este teste valida a implementação. A comparação entre algoritmos, com η ajustado a cada B e cinco sementes, é feita na [Comparação experimental](#comparação-experimental). Com θ₀ = 0, η = 0,01, 20 épocas e a semente 0, a mesma função correu com três valores de B:

| Variante | B | Atualizações | J final | ‖θ − θ\*‖ |
| --- | ---: | ---: | ---: | ---: |
| GD | 6698 | 20 | 69 134,60 | 371,88 |
| Mini-batch | 32 | 4200 | 10,2845 | 0,137 |
| SGD | 1 | 133 960 | 11,0970 | 1,167 |

O GD fica longe de θ\*. Quase todo o erro inicial está no termo independente, e cada passo reduz essa parte em 1 %: 20 passos deixam ainda 454,4 × 0,99²⁰ ≈ 372. O mini-batch chega a J = 10,2845, a 0,006 do mínimo de 10,2788.

O SGD faz 32 vezes mais atualizações do que o mini-batch e termina mais longe. Ao fim da primeira época já estava a 0,82 de θ\*, mas nas 19 seguintes a distância andou entre 0,26 e 1,28, sem tendência para descer ([contas](documents/calculos.md#33-teste-com-mini-batches)). Com η fixo, o gradiente de cada linha isolada empurra θ em direções diferentes, e o método oscila à volta do mínimo. O SGD foi também o mais lento, cerca de 20 vezes o tempo do mini-batch, porque o ciclo em Python corre uma vez por linha.

### Critérios de paragem e métricas

A função termina o treino no fim da época em que se cumpre o primeiro de três critérios:

```math
\left\lvert J(\theta_k) - J(\theta_{k-1}) \right\rvert < \varepsilon_J, \qquad \left\lVert \nabla J(\theta_k) \right\rVert_2 < \varepsilon_g, \qquad k = k_{\max}
```

> Fórmula **[F28](documents/formulas.md#f28-critérios-de-paragem)**: Critérios de paragem.

Nas experiências, ε_J = 10⁻⁶ e ε_g = 10⁻³. O gradiente do segundo critério é calculado sempre com o treino completo, porque o gradiente de um lote pequeno tem ruído e não se anula em θ\*. Cada critério pode ser desligado passando `None`, e a função devolve o motivo da paragem.

Os critérios foram testados com o mesmo treino repetido três vezes: GD (B = 6698), θ₀ = 0, η = 0,5 e um máximo de 1000 épocas.

| Critério ligado | Motivo da paragem | Épocas | ‖θ − θ\*‖ |
| --- | --- | ---: | ---: |
| só a variação de J (ε_J = 10⁻⁶) | variação de J | 127 | 0,0132 |
| só a norma do gradiente (ε_g = 10⁻³) | norma do gradiente | 133 | 0,00962 |
| nenhum | máximo de épocas | 1000 | menos de 10⁻⁶ |

Os dois critérios estão ligados. Num passo de GD, J(θₖ) − J(θₖ₊₁) ≈ η‖∇J(θₖ)‖², pelo que exigir ΔJ < 10⁻⁶ com η = 0,5 equivale a exigir ‖∇J‖ ≲ 1,4 × 10⁻³, um pouco menos do que o critério do gradiente pede. Só este último dá uma garantia direta sobre a distância ao mínimo:

```math
\lVert\nabla J(\theta)\rVert^2 = \lVert H d\rVert^2 = d^\top H^2 d = d^\top V\Lambda^2 V^\top d = \sum_k \lambda_k^2\, c_k^2 \;\ge\; \lambda_{\min}^2\,\lVert d\rVert^2 \qquad\Longrightarrow\qquad \boxed{\lVert\theta - \theta^*\rVert \le \frac{\lVert\nabla J(\theta)\rVert}{\lambda_{\min}}}
```

> Fórmula **[F29](documents/formulas.md#f29-distância-a-θ-a-partir-da-norma-do-gradiente)**: Distância a θ* a partir da norma do gradiente.

Com ε_g = 10⁻³, a distância fica abaixo de 10⁻³/0,1021 ≈ 0,0098. A distância medida, 0,00962, ficou quase sobre o limite, porque o erro que resta está quase todo na direção de λmin.

O critério de J tem um risco: com passos pequenos, J varia pouco de uma época para a outra, mesmo longe do mínimo. Com η = 10⁻⁴ e ε_J = 10⁻⁶, o treino pararia com ‖∇J‖ ≈ 0,1, a até cerca de 1 de θ\* ([contas](documents/calculos.md#34-critérios-de-paragem)). Por isso usamos os dois critérios em conjunto. Escolhemos ε_g = 10⁻³ porque garante uma distância a θ\* da ordem do centésimo, e ε_J = 10⁻⁶ porque, num custo perto de 10, é uma variação de cerca de uma parte em dez milhões.

### Registos e decaimento da taxa de aprendizagem

No fim de cada época, a função regista J no treino, o tempo gasto nas atualizações e, se receber o conjunto de validação, J nesse conjunto. O cronómetro conta só as atualizações de θ: o cálculo de J fica de fora, para não penalizar as variantes que fazem mais épocas. A pedido, a função regista também J de 100 em 100 atualizações (de 1 em 1 no GD), para os gráficos de J por atualização.

A taxa de aprendizagem pode decair ao longo das épocas, em que k é o número da época e γ é o parâmetro `decaimento`:

```math
\eta_k = \frac{\eta_0}{1 + \gamma k}
```

> Fórmula **[F30](documents/formulas.md#f30-decaimento-da-taxa-de-aprendizagem)**: Decaimento da taxa de aprendizagem.

Com γ = 0, o valor por omissão, o passo é constante. Os registos não mexem em θ e, com γ = 0, as contas são as mesmas, por isso estes acrescentos não alteram o algoritmo quando não são usados. Servem as experiências: o tempo permite comparar os algoritmos em função do tempo de execução, o custo de validação permite escolher os hiperparâmetros sem usar o conjunto de teste, e o decaimento serve para reduzir a oscilação do SGD à volta do mínimo.

### Métricas de avaliação

A função `metricas` recebe um vetor θ e um conjunto de dados e devolve as quatro grandezas pedidas no enunciado. Para n observações, com previsões ŷ = X̃θ e ȳ a média de y:

```math
\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}\left(y_i - \hat y_i\right)^2, \qquad \text{RMSE} = \sqrt{\text{MSE}}, \qquad R^2 = 1 - \frac{\sum_i\left(y_i - \hat y_i\right)^2}{\sum_i\left(y_i - \bar y\right)^2}, \qquad \left\lVert\theta - \theta^*\right\rVert_2
```

> Fórmula **[F31](documents/formulas.md#f31-métricas-mse-rmse-e-r²)**: Métricas MSE, RMSE e R².

A função está separada da função de treino para poder ser aplicada a qualquer conjunto: ao treino e à validação durante a escolha dos hiperparâmetros, e ao teste só na avaliação final. Aplicada ao próprio θ\*:

| Conjunto | MSE | RMSE (MW) | R² |
| --- | ---: | ---: | ---: |
| Treino | 20,558 | 4,534 | 0,9298 |
| Validação | 22,456 | 4,739 | 0,9222 |

O MSE de treino é o dobro de J(θ\*) = 10,279, porque J tem o fator ½. Na validação, que não entrou no cálculo de θ\*, o RMSE sobe 0,2 MW e o R² desce 0,008. Com 5 parâmetros e 6698 observações de treino, uma diferença desta ordem não indica sobreajustamento. O RMSE de validação, 4,74 MW, é cerca de 1 % da PE média no treino, 454 MW. Os valores de treino são o menor MSE e o maior R² que um modelo linear com estas quatro variáveis consegue nesse conjunto, e servem de referência para o GD, o SGD e o mini-batch.

### Síntese da implementação

Os três algoritmos estão numa só função, `treinar_mix_gd_c_criterios`: B = 1 dá o SGD, B = N_treino = 6698 dá o GD e os valores intermédios dão o mini-batch. No teste final, com θ₀ = 0 e os dois critérios de paragem ligados:

| Configuração | B | η | Motivo da paragem | Épocas | ‖θ − θ\*‖ | RMSE validação (MW) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| GD | 6698 | 0,5 | variação de J | 127 | 0,013 | 4,739 |
| Mini-batch | 32 | 0,05 | máximo de épocas | 200 | 0,196 | 4,746 |
| SGD | 1 | 0,005 | máximo de épocas | 30 | 0,529 | 4,770 |
| SGD com decaimento γ = 0,2 | 1 | 0,005 | máximo de épocas | 30 | 0,131 | 4,740 |

O GD parou pela variação de J e ficou com o RMSE de validação de θ\*. No mini-batch e no SGD com η constante, o ruído dos lotes pequenos mantém θ a oscilar à volta do mínimo, e nem a variação de J nem a norma do gradiente descem até às tolerâncias. O decaimento ηₖ = 0,005/(1 + 0,2k) deixou o SGD quatro vezes mais perto de θ\*.

Nos dados brutos, com η = 0,01, o GD diverge: J é multiplicado por cerca de 1,07 × 10⁸ em cada época, o valor de (1 − ηλmax)² calculado a partir do maior valor próprio da Hessiana ([conta](documents/calculos.md#35-divergência-nos-dados-brutos)). A função de treino, a função `metricas` e θ\* ficam prontas para as experiências.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secções 4 e 4.1; Aggarwal [[1]](#referências), secções 4.2.1.2 (convergência do gradiente descendente), 4.5.2 e 4.7.2 (gradiente descendente estocástico).

## Taxa de aprendizagem

Para cada variante, comparámos pelo menos 5 valores de η, em várias ordens de grandeza, com dados padronizados e brutos, para identificar uma taxa demasiado pequena, uma adequada e uma que provoque oscilações ou divergência. Os resultados são relacionados com os valores próprios da Hessiana e com o condicionamento de X̃ᵀX̃.

**Fundamentação.** Esta secção testa a recursão do erro deduzida na [Implementação de GD, SGD e mini-batch](#implementação-de-gd-sgd-e-mini-batch), $`c_{k+1,\,j} = (1 - \eta\lambda_j)\,c_{k,\,j}`$. Cada regime corresponde a um valor do fator $1 - \eta\lambda$ nos dados padronizados ($\lambda_{\min} = 0{,}1021$, $\lambda_{\max} = 2{,}4354$, $2/\lambda_{\max} = 0{,}821$):

| $\eta$ | $1 - \eta\lambda_{\min}$ | $1 - \eta\lambda_{\max}$ | Regime |
| --- | --- | --- | --- |
| $0{,}001$ | $0{,}9999$ | $0{,}9976$ | demasiado pequeno: o erro encolhe menos de 0,1 % por passo |
| $0{,}5$ | $0{,}9489$ | $-0{,}2177$ | adequado: $\lvert 1 - \eta\lambda\rvert < 1$ em todas as direções |
| $0{,}8$ | $0{,}9183$ | $-0{,}9483$ | ainda converge, a oscilar de sinal na direção de $\lambda_{\max}$ |
| $1{,}0$ | $0{,}8979$ | $-1{,}4354$ | diverge: $\lvert 1 - \eta\lambda_{\max}\rvert > 1$ e essa componente cresce |

As grelhas foram escolhidas para atravessar o limite teórico: η ∈ {0,001; 0,01; 0,1; 0,5; 0,8; 1,0} no GD, {0,001; 0,01; 0,05; 0,1; 0,2} no mini-batch (B = 32) e {0,0001; 0,001; 0,005; 0,01; 0,05} no SGD, com 300, 60 e 30 épocas. O mini-batch e o SGD correm cada η com as 5 sementes; o GD corre uma vez, porque não depende da semente. As tolerâncias de paragem ficam desligadas, para se ver a trajetória completa. Nos dados brutos, o limite é η < 1,93 × 10⁻⁶, e a grelha é {10⁻⁸; 10⁻⁷; 5 × 10⁻⁷; 10⁻⁶; 2 × 10⁻⁶} nas três variantes, com o último valor de propósito acima do limite.

**Conclusões da taxa de aprendizagem.**

| Variante | Demasiado pequena | Adequada | Oscila ou diverge |
| --- | --- | --- | --- |
| GD | 0,001: RMSE de validação de 336,8 MW ao fim de 300 épocas | 0,5: atinge θ\* | 1,0: diverge, J chega a 10⁹⁶ |
| Mini-batch (B = 32) | 0,001: a 2,83 de θ\* ao fim de 60 épocas | 0,01: RMSE de validação de 4,7404 MW | 0,2: o desvio do RMSE entre sementes sobe para 0,037 |
| SGD (B = 1) | 0,0001: a 1,32 de θ\* ao fim de 30 épocas | 0,001: RMSE de validação de 4,7431 MW | 0,05: o desvio do RMSE entre sementes sobe para 0,112 |
| Dados brutos (as três) | todas as que convergem: o melhor RMSE de validação é 6,30 MW | nenhuma | 2 × 10⁻⁶: as três divergem |

A taxa adequada para o GD é 0,5. O GD segue o limite teórico η < 2/λmax ≈ 0,821: com η = 0,8 converge e atinge θ\* (‖θ − θ\*‖ ≈ 10⁻⁶), e com η = 1,0 diverge. Neste último caso, a componente do erro na direção de λmax é multiplicada por −1,435 em cada época e J por 2,06, o que em 300 épocas leva J de 10⁵ a 10⁹⁶, como a conta prevê ([conta](documents/calculos.md#42-crescimento-de-j-quando-o-gd-diverge)). O η = 0,8 não é mais rápido do que 0,5: o fator mais lento é 0,949 com η = 0,5 e 0,948 com η = 0,8, porque o ganho na direção de λmin se perde na de λmax. Com 0,5, a velocidade é a mesma e a margem até ao limite é maior. As taxas pequenas convergem devagar: com η = 0,001, o erro no termo independente só diminui 26 % em 300 épocas, e o RMSE de validação fica em 337 MW; com η = 0,1, já chega a 4,74 MW.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="figures/line_charts/07_taxa_aprendizagem_padronizado_gd.png" alt="GD: taxa de aprendizagem, dados padronizados" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="figures/line_charts/07_taxa_aprendizagem_padronizado_mini_batch.png" alt="Mini-batch: taxa de aprendizagem, dados padronizados" width="100%">
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center" valign="top">
      <img src="figures/line_charts/07_taxa_aprendizagem_padronizado_sgd.png" alt="SGD: taxa de aprendizagem, dados padronizados" width="50%">
    </td>
  </tr>
</table>

O mini-batch (B = 32) e o SGD (B = 1) precisam de taxas menores, porque o gradiente de poucos exemplos tem ruído. Com 5 sementes, o melhor mini-batch tem η = 0,01 (RMSE de validação de 4,7404 MW; ‖θ − θ\*‖ = 0,065 ± 0,025) e o melhor SGD tem η = 0,001 (4,7431 MW; ‖θ − θ\*‖ = 0,17 ± 0,07). Na grelha testada, as taxas maiores não divergem, mas aumentam a variação entre sementes: no SGD, o desvio do RMSE de validação passa de 0,0064 com η = 0,001 para 0,1121 com η = 0,05.

Sem padronização, λmax ≈ 1,0 × 10⁶ obriga a η < 1,9 × 10⁻⁶, e a taxa η = 0,5, que converge nos dados padronizados, diverge. Na grelha de 10⁻⁸ a 2 × 10⁻⁶, as três variantes divergem com η = 2 × 10⁻⁶, acima do limite, e, abaixo dele, nenhuma chega perto da solução. O melhor RMSE de validação é 15,0 MW no GD (η = 10⁻⁶), 6,62 MW no mini-batch (η = 10⁻⁶) e 6,30 MW no SGD (η = 5 × 10⁻⁷), contra 4,74 MW com padronização. Todas ficam a cerca de 469 de θ\*, quase o valor do termo independente b\* = 469,17: com κ ≈ 4,4 × 10¹⁰, a taxa tem de ser tão pequena que b quase não sai de 0. J ainda desce, porque o AP, que vale cerca de 1013 em todas as linhas, passa a fazer o papel do termo independente ([conta](documents/calculos.md#43-dados-brutos)).

<table>
  <tr>
    <td align="center">
      <img src="figures/line_charts/08_padronizado_vs_bruto.png" alt="Padronização vs dados brutos (GD, θ0 = 0)" width="100%">
    </td>
  </tr>
</table>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="figures/line_charts/09_taxa_aprendizagem_bruto_gd.png" alt="GD: taxa de aprendizagem, dados brutos" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="figures/line_charts/09_taxa_aprendizagem_bruto_mini_batch.png" alt="Mini-batch: taxa de aprendizagem, dados brutos" width="100%">
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center" valign="top">
      <img src="figures/line_charts/09_taxa_aprendizagem_bruto_sgd.png" alt="SGD: taxa de aprendizagem, dados brutos" width="50%">
    </td>
  </tr>
</table>

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secções 5.3 e 6.1; Aggarwal [[1]](#referências), secções 4.2.1.2, 4.2.1.3 (divergência) e 4.5.5.

## Dimensão do mini-batch

Testámos B ∈ {1, 8, 32, 128, N_treino}, em que B = 1 é o SGD e B = N_treino é o GD. Para cada B, registámos as épocas, o número de atualizações, o tempo, o J final, o erro de validação e a variabilidade entre sementes. Todos usam a mesma taxa η = 0,01 e 100 épocas, com θ₀ = 0 e 5 sementes, para isolar o efeito do lote.

**Fundamentação.** O gradiente de um lote é a média dos gradientes individuais, $\nabla J_i(\theta) = \tilde x_i\left(\tilde x_i^\top\theta - y_i\right)$, e o seu valor esperado é o gradiente completo:

```math
g_{\mathcal{B}}(\theta) = \frac{1}{B}\sum_{i \in \mathcal{B}} \nabla J_i(\theta), \qquad \mathbb{E}\left[g_{\mathcal{B}}(\theta)\right] = \nabla J(\theta)
```

> Fórmula **[F32](documents/formulas.md#f32-gradiente-do-mini-batch-não-enviesado)**: Gradiente do mini-batch não enviesado.

É um estimador sem enviesamento, e a sua variância diminui à medida que B aumenta, aproximadamente na proporção 1/B quando B é muito menor do que N. Com E épocas, o número total de atualizações é:

```math
U = E \cdot \left\lceil \frac{N_{\text{treino}}}{B} \right\rceil
```

> Fórmula **[F33](documents/formulas.md#f33-número-de-atualizações)**: Número de atualizações.

No GD, o lote é sempre o treino inteiro, por isso o embaralhamento não muda a soma e o resultado é igual em todas as sementes.

**Conclusões da dimensão do mini-batch.**

| B | Épocas | Atualizações | Tempo médio (s) | J final (média) | RMSE validação (MW, média ± desvio) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 (SGD) | 100 | 669 800 | 2,11 | 10,4276 | 4,7677 ± 0,0205 |
| 8 | 100 | 83 800 | 0,28 | 10,2968 | 4,7458 ± 0,0041 |
| 32 | 100 | 21 000 | 0,073 | 10,2817 | 4,7395 ± 0,0010 |
| 128 | 100 | 5300 | 0,025 | 10,2791 | 4,7385 ± 0,0005 |
| 6698 (GD) | 100 | 100 | 0,009 | 13 850,68 | 166,3403 ± 0 |

Os tempos são os de uma execução e mudam ligeiramente de execução para execução.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="figures/line_charts/10_dimensao_mini_batch_por_epoca.png" alt="Dimensão do mini-batch: J por época" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="figures/line_charts/10_dimensao_mini_batch_por_atualizacao.png" alt="Dimensão do mini-batch: J por atualização" width="100%">
    </td>
  </tr>
</table>

Por época, os lotes pequenos descem muito mais depressa: ao fim de 100 épocas, o SGD tem um RMSE de validação de 4,77 MW, e o GD, com só 100 passos, fica em 166 MW. Esta vantagem vem só de os lotes pequenos fazerem mais atualizações em cada época. Por atualização, as cinco curvas sobrepõem-se: com η = 0,01, cada passo reduz J quase o mesmo, seja qual for B.

Por tempo, a ordem muda. Uma atualização custa quase o mesmo com B = 1, 8 ou 32 (entre 3 e 3,5 µs), porque o tempo vai sobretudo para o ciclo em Python; a do GD custa cerca de 30 vezes mais, para 6698 vezes mais linhas ([contas](documents/calculos.md#5-dimensão-do-mini-batch)). Assim, o SGD demorou 2,1 s nas 100 épocas, e o mini-batch com B = 128 apenas 0,025 s, com um J final mais baixo.

Lotes maiores reduzem o ruído: o desvio-padrão do RMSE de validação entre as 5 sementes desce de 0,021 com B = 1 para 0,0005 com B = 128, e o GD é determinista. Com B = 32 e B = 128, o treino termina as 100 épocas com um J mais baixo do que o do SGD, em menos tempo e com menos variação entre sementes.

### Curiosidade: o tamanho do lote quando há vários mínimos

Como vimos acima, o gradiente de um lote é, em média, igual ao gradiente completo, mas cada lote tem um erro aleatório, que diminui à medida que B aumenta e desaparece no GD, que usa o treino inteiro. No nosso problema, J é estritamente convexa e tem um único mínimo, θ\*: o tamanho do lote muda a velocidade e a oscilação do treino, mas todos os lotes se aproximam do mesmo ponto.

Em problemas não convexos, como o treino de redes neuronais, a função de custo pode ter vários vales, cada um com o seu mínimo. Aí, o ruído dos lotes pequenos ganha outro papel: empurra θ numa direção diferente a cada passo e pode tirá-lo de um vale pouco profundo, para continuar a descer noutro. Com lotes grandes, o gradiente é quase exato e o método comporta-se como o GD: desce até ao fundo do vale onde começou e fica lá, mesmo que haja mínimos mais baixos noutros vales.

A figura ilustra esta ideia com dados simulados: não é um resultado deste trabalho, nem foi gerada pelo script.

<table>
  <tr>
    <td align="center">
      <img src="figures/scatter_plots/10_dimensao_mini_batch_multiplos_minimos.png" alt="Dimensão do mini-batch: MSE final por tamanho do lote, com vários mínimos (dados simulados)" width="100%">
    </td>
  </tr>
</table>

**Como ler a figura.**

- **Paisagem de perda.** O quadro no canto superior esquerdo mostra uma função de custo com uma só variável e vários vales, com as cores do gráfico principal: o ponto verde está no mínimo global, o mais baixo de todos, e os outros estão em mínimos locais, mais altos.
- **Pontos.** Cada ponto é uma execução simulada do treino, com 14 execuções por tamanho de lote. A altura é o MSE final, e a cor indica o mínimo onde a execução parou.
- **Linhas horizontais.** Marcam o MSE de cada mínimo: 10 no global (a tracejado) e 11,5, 14,5, 16 e 18,5 nos quatro mínimos locais (a pontilhado).
- **Zonas e rótulos em baixo.** Indicam até que tamanho de lote cada mínimo ainda é alcançado: o global só com B < 150 (a zona verde), o 2.º mínimo com B < 672, o 3.º com B < 1224 e o 4.º com B < 2000. O 5.º, o mais alto, aparece em todos os tamanhos.
- **Curva cinzenta.** É o MSE médio esperado para cada tamanho de lote. Sobe de cerca de 12, com os lotes mais pequenos, para cerca de 18, com B = 2000: quanto menor o ruído, mais execuções ficam no primeiro vale que encontram.
- **Eixo horizontal.** Está em escala n log n: os valores marcados (16, 373, 672, …, 2000) ficam igualmente espaçados em n log n, e não em n. Em relação a uma escala linear, a zona dos lotes pequenos fica mais apertada.

**No nosso problema.** J tem um só vale, por isso não há mínimos locais onde ficar preso. Na tabela acima, os lotes de 1 a 128 terminam todos com J entre 10,28 e 10,43, junto de J(θ\*) = 10,2788; as diferenças vêm sobretudo da oscilação à volta do mesmo mínimo, que é maior com lotes pequenos. O J de 13 850,68 do GD também não é outro mínimo: com η = 0,01, o GD fez só 100 atualizações em 100 épocas e ainda não tinha chegado ao fundo. Aqui, o ruído dos lotes pequenos é só um custo, que se vê na variação entre sementes: o desvio-padrão do RMSE de validação é de 0,021 MW com B = 1 e de 0,0005 MW com B = 128.

Em redes neuronais, o mesmo ruído pode ser uma vantagem. Keskar et al. [[3]](#referências) observaram que o treino com lotes grandes tende a parar em mínimos estreitos, que dão piores resultados em dados novos, e que o ruído dos lotes pequenos ajuda a sair desses vales e a chegar a mínimos mais largos. A figura mostra a ideia de forma simplificada: nesse estudo, os dois tipos de lote chegavam a resultados parecidos no treino, e a diferença aparecia nos dados de teste.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 6.2; Aggarwal [[1]](#referências), secção 4.5.2; Keskar et al. [[3]](#referências).

## Inicialização

Comparámos três pontos de partida: θ₀ = 0, um ponto aleatório de pequena amplitude e um ponto aleatório de grande amplitude. São os mesmos em todas as variantes, e os resultados são discutidos à luz da convexidade de J.

**Fundamentação.** As três inicializações são geradas com a semente 0 e usadas tal e qual no GD, no mini-batch e no SGD:

```math
\theta_0 = 0, \qquad \theta_0 \sim \mathcal{N}\left(0;\ 0{,}01^2\, I\right), \qquad \theta_0 \sim \mathcal{N}\left(0;\ 100^2\, I\right)
```

> Fórmula **[F34](documents/formulas.md#f34-inicializações-de-θ₀)**: Inicializações de θ₀.

Pela expansão exata da [Solução de referência θ\*](#solução-de-referência-θ), J tem um só mínimo global, porque H é definida positiva. No GD, cada componente do erro evolui como $`c_{k,\,j} = (1 - \eta\lambda_j)^k\, c_{0,\,j}`$ e tende para 0 qualquer que seja $c_0$: o ponto de partida só muda a constante inicial. O número de iterações necessário para levar o erro abaixo de uma tolerância ε na direção mais lenta cresce apenas com o logaritmo do erro inicial nessa direção:

```math
k \approx \frac{\ln\left(\varepsilon / \lvert c_{0,\min}\rvert\right)}{\ln\left\lvert 1 - \eta\lambda_{\min}\right\rvert}
```

> Fórmula **[F35](documents/formulas.md#f35-iterações-em-função-da-inicialização)**: Iterações em função da inicialização.

Por isso, uma inicialização mais afastada pede mais épocas, mas chega ao mesmo θ\*.

**Conclusões da inicialização.**

| Variante | η | Inicialização | J inicial | Épocas | ‖θ − θ\*‖ final |
| --- | ---: | --- | ---: | ---: | ---: |
| GD | 0,5 | zeros | 103 389,71 | 127 | 0,0132 |
| GD | 0,5 | pequena | 103 389,24 | 127 | 0,0132 |
| GD | 0,5 | grande | 102 088,07 | 157 | 0,0129 |
| Mini-batch (B = 32) | 0,01 | as três | — | 60 | 0,0647 ± 0,0248 |
| SGD (B = 1) | 0,005 | as três | — | 40 | 0,4080 ± 0,0777 |

O GD para pela variação de J; o mini-batch e o SGD param ao fim do máximo de épocas, e os valores são a média ± desvio das 5 sementes.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="figures/line_charts/11_inicializacao_gd.png" alt="GD: inicializações diferentes, mesmo mínimo" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="figures/line_charts/11_inicializacao_mini_batch.png" alt="Mini-batch: inicializações diferentes, mesmo mínimo" width="100%">
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center" valign="top">
      <img src="figures/line_charts/11_inicializacao_sgd.png" alt="SGD: inicializações diferentes, mesmo mínimo" width="50%">
    </td>
  </tr>
</table>

As três inicializações convergem para o mesmo mínimo, como a convexidade estrita prevê. No GD, todas chegam a J = 10,28. A inicialização grande parte de um J ligeiramente mais baixo, porque o seu termo independente aleatório (12,57) fica um pouco mais perto de b\* = 454,41, mas precisa de mais 30 épocas (157 contra 127). A F35 prevê exatamente esta diferença. Na direção mais lenta, o erro inicial é 48,5 com a inicialização grande e 10,3 com zeros, e cada época multiplica esse erro por 0,949. São precisas, portanto, ln(48,5/10,3)/(−ln 0,949) ≈ 30 épocas a mais ([conta](documents/calculos.md#6-inicialização)).

No mini-batch e no SGD, ao fim de 60 e 40 épocas o ponto de partida já não se nota: para cada semente, as três inicializações terminam praticamente no mesmo θ (no SGD, exatamente no mesmo; no mini-batch, com diferenças de no máximo 1,2 × 10⁻⁴ em cada componente). O que faz variar o resultado é a ordem dos exemplos, e não o ponto de partida.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 6.3; Aggarwal [[1]](#referências), secções 4.3 e 4.4.4 (inicialização).

## Decaimento da taxa de aprendizagem

Comparámos, no SGD, η constante com o decaimento ηₖ = η₀/(1 + γk), com η₀ = 0,01, γ = 0,1 e γ = 0,5, 40 épocas e 5 sementes. O SGD é a variante em que o η constante deixa o patamar de ruído mais alto, por isso é onde o decaimento mais importa.

**Fundamentação.** No mínimo, o gradiente completo é nulo, mas os gradientes individuais não:

```math
\nabla J(\theta^*) = \frac{1}{N}\sum_{i=1}^{N}\nabla J_i(\theta^*) = 0, \qquad \nabla J_i(\theta^*) = \tilde x_i\, r_i^* \ne 0
```

> Fórmula **[F36](documents/formulas.md#f36-gradientes-individuais-no-mínimo)**: Gradientes individuais no mínimo.

Os resíduos $`r_i^*`$ só se cancelam na média. Mesmo em θ\*, o SGD dá um passo $`-\eta\,\nabla J_i(\theta^*) \ne 0`$ e afasta-se, ficando a oscilar numa região de raio proporcional a η. O decaimento reduz esse raio ao longo do treino:

```math
\eta_k = \frac{\eta_0}{1 + \gamma k}, \qquad \eta_0 = 0{,}01, \qquad \gamma \in \lbrace 0;\ 0{,}1;\ 0{,}5 \rbrace
```

> Fórmula **[F37](documents/formulas.md#f37-decaimento-usado-nas-experiências)**: Decaimento usado nas experiências.

Nas primeiras épocas, ηₖ ≈ η₀, pelo que a rapidez inicial não muda; mais tarde, o passo encolhe e a oscilação diminui. Como $\sum_k \eta_k = \infty$ (série harmónica), o passo acumulado continua a permitir chegar ao mínimo.

**Conclusões do decaimento.**

| γ | η na última época | J final (média ± desvio) | RMSE validação (MW) | ‖θ − θ\*‖ |
| --- | ---: | ---: | ---: | ---: |
| 0 (η constante) | 0,01 | 10,5587 ± 0,1938 | 4,7983 | 0,618 |
| 0,1 | 0,0020 | 10,3131 ± 0,0162 | 4,7444 | 0,248 |
| 0,5 | 0,00049 | 10,2839 ± 0,0027 | 4,7386 | 0,085 |

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="figures/line_charts/12_decaimento_vista_completa.png" alt="Decaimento da taxa (SGD, 5 sementes): vista completa" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="figures/line_charts/12_decaimento_zoom_no_patamar.png" alt="Decaimento da taxa (SGD, 5 sementes): zoom no patamar" width="100%">
    </td>
  </tr>
</table>

- **Rapidez inicial.** É igual nos três casos, porque o η₀ é o mesmo e o decaimento só começa a reduzir o passo na segunda época.
- **Oscilações.** Com η constante, o SGD fica num patamar ruidoso acima do mínimo, a 0,62 de θ\*. Com γ = 0,1, a distância desce para 0,25 e, com γ = 0,5, para 0,085, e J aproxima-se de J(θ\*) ≈ 10,28.
- **Estabilidade.** O desvio de J entre as 5 sementes desce de 0,19 para 0,016 e 0,003: com passos menores no fim do treino, a ordem dos exemplos pesa menos.
- **Validação.** O RMSE de validação melhora de 4,80 MW para 4,74 MW com γ = 0,5, o valor de θ\*.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 6.4; Aggarwal [[1]](#referências), secção 4.4.2.

## Comparação experimental

Com uma configuração razoável para cada variante, escolhida na validação, comparámos a evolução de J por época, por atualização e por tempo, e as métricas em treino, validação e teste. Cada configuração correu com as 5 sementes, e reportamos a média, o desvio-padrão, o melhor e o pior valor. O conjunto de teste só é usado aqui e nos [Resultados obrigatórios](#resultados-obrigatórios).

**Configurações comparadas.**

| Variante | $B$ | $\eta$ | Decaimento $\gamma$ | Máximo de épocas |
| --- | --- | --- | --- | --- |
| GD | $N_{\text{treino}} = 6698$ | $0{,}5$ | — | 500 |
| Mini-batch | $32$ | $0{,}01$ | — | 150 |
| SGD | $1$ | $0{,}01$ | $0{,}5$ | 60 |

O GD usa η = 0,5, que converge abaixo do limite 0,82 na [Taxa de aprendizagem](#taxa-de-aprendizagem). O mini-batch usa η = 0,01, o menor RMSE de validação dessa secção (4,7404 MW, contra 4,7494 MW com η = 0,05). O SGD usa η = 0,01 com decaimento γ = 0,5, a melhor versão do [Decaimento da taxa de aprendizagem](#decaimento-da-taxa-de-aprendizagem) (4,7386 MW, contra 4,7444 MW com γ = 0,1). Com decaimento, este η ultrapassa o melhor η constante do SGD, 0,001 (4,7431 MW). O mini-batch fica sem decaimento, porque o decaimento só foi testado no SGD e não há resultados que o justifiquem no mini-batch.

**As três escalas.** A mesma curva de J pode ser lida em função de três unidades:

```math
\text{épocas } E, \qquad \text{atualizações } U = E\left\lceil N/B \right\rceil, \qquad \text{tempo } t \approx U \cdot c(B)
```

> Fórmula **[F38](documents/formulas.md#f38-unidades-de-comparação-épocas-atualizações-e-tempo)**: Unidades de comparação: épocas, atualizações e tempo.

Na última, c(B) é o custo de uma atualização. Uma época de SGD faz N atualizações e uma de GD faz uma só, por isso a ordem das variantes muda consoante a unidade. Para as 5 sementes $s = 1, \dots, 5$ apresentam-se a média $\bar m = \frac{1}{5}\sum_s m_s$, o desvio-padrão $\sqrt{\frac{1}{5}\sum_s (m_s - \bar m)^2}$, o melhor $\min_s m_s$ e o pior $\max_s m_s$ de cada métrica $m$.

**Conclusões da comparação experimental.**

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="figures/line_charts/13_comparacao_por_epoca.png" alt="GD vs mini-batch vs SGD: J por época" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="figures/line_charts/13_comparacao_por_atualizacao.png" alt="GD vs mini-batch vs SGD: J por atualização" width="100%">
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center" valign="top">
      <img src="figures/line_charts/13_comparacao_por_tempo.png" alt="GD vs mini-batch vs SGD: J por tempo" width="50%">
    </td>
  </tr>
</table>

A leitura da convergência muda com a escala do eixo:

- **Por época**, o mini-batch e o SGD descem mais depressa, porque fazem 210 e 6698 atualizações em cada época; o GD precisa de 127 épocas.
- **Por atualização**, o GD é o mais eficiente: com o gradiente exato aceita η = 0,5 e converge em 127 atualizações, enquanto o mini-batch e o SGD, com η = 0,01, fazem 31 500 e 401 880. Na descida, as curvas do mini-batch e do SGD coincidem, como na [Dimensão do mini-batch](#dimensão-do-mini-batch), porque usam o mesmo η = 0,01 (o decaimento do SGD só reduz o passo a partir da segunda época).
- **Por tempo**, o GD volta a ganhar: 0,012 s, contra 0,11 s do mini-batch e 1,3 s do SGD. Faz muito menos atualizações, e cada uma, vetorizada, custa só cerca de 28 vezes uma do SGD ([contas](documents/calculos.md#8-comparação-experimental)).

| Algoritmo | Conjunto | MSE | RMSE (MW) | R² | ‖θ − θ\*‖ |
| --- | --- | ---: | ---: | ---: | ---: |
| GD | treino | 20,5577 | 4,5341 | 0,9298 | 0,0132 |
| GD | validação | 22,4548 | 4,7386 | 0,9222 | 0,0132 |
| GD | teste | 20,0981 | 4,4831 | 0,9298 | 0,0132 |
| Mini-batch | treino | 20,5719 | 4,5356 | 0,9297 | 0,0878 |
| Mini-batch | validação | 22,4619 | 4,7394 | 0,9221 | 0,0878 |
| Mini-batch | teste | 20,1122 | 4,4847 | 0,9298 | 0,0878 |
| SGD | treino | 20,5642 | 4,5348 | 0,9298 | 0,0562 |
| SGD | validação | 22,4691 | 4,7402 | 0,9221 | 0,0562 |
| SGD | teste | 20,0953 | 4,4828 | 0,9298 | 0,0562 |

Médias das 5 sementes. Variabilidade do RMSE de teste entre as sementes:

| Algoritmo | Média (MW) | Desvio-padrão | Melhor | Pior |
| --- | ---: | ---: | ---: | ---: |
| GD | 4,4831 | 0,0000 | 4,4831 | 4,4831 |
| Mini-batch | 4,4847 | 0,0021 | 4,4822 | 4,4886 |
| SGD | 4,4828 | 0,0007 | 4,4820 | 4,4837 |

Os três algoritmos chegam praticamente à mesma solução: RMSE de teste de 4,48 MW e R² de 0,93, os valores de θ\*. As distâncias médias a θ\* são 0,013 no GD, 0,056 no SGD e 0,088 no mini-batch. O GD é determinista; o SGD e o mini-batch variam pouco entre sementes, com desvio de no máximo 0,0021 MW no RMSE de teste. Nos três, o RMSE de validação (4,74 MW) é o mais alto dos três conjuntos e o de teste (4,48 MW) o mais baixo, a mesma ordem que se observa com θ\*: são diferenças entre os conjuntos de dados, e não do treino.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 7.

## Resultados obrigatórios

O enunciado pede nove resultados. A tabela indica onde está cada um; os últimos estão nesta secção.

| # | Resultado | Onde está |
| :---: | --- | --- |
| 1 | Evolução de J por época, por atualização e por tempo | [Comparação experimental](#comparação-experimental) |
| 2 | Comparação das taxas de aprendizagem | [Taxa de aprendizagem](#taxa-de-aprendizagem) |
| 3 | Comparação das dimensões de mini-batch | [Dimensão do mini-batch](#dimensão-do-mini-batch) |
| 4 | Dados padronizados e não padronizados | [Taxa de aprendizagem](#taxa-de-aprendizagem) e tabela-resumo, abaixo |
| 5 | Erros de treino e validação | [Métricas de avaliação](#métricas-de-avaliação) e [Comparação experimental](#comparação-experimental) |
| 6 | Variabilidade entre sementes | gráfico de violinos, abaixo, e [Comparação experimental](#comparação-experimental) |
| 7 | Valores observados vs previstos no teste | abaixo |
| 8 | Análise dos resíduos no teste | abaixo |
| 9 | Tabela-resumo das configurações e resultados finais | abaixo |

**Fundamentação.** No conjunto de teste, com $n = 1435$ observações, os resíduos e o seu resumo são:

```math
e_i = \hat y_i - y_i, \qquad \bar e = \frac{1}{n}\sum_{i=1}^{n} e_i, \qquad s_e = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(e_i - \bar e\right)^2}
```

> Fórmula **[F39](documents/formulas.md#f39-estatísticas-dos-resíduos)**: Estatísticas dos resíduos.

O resíduo tem o mesmo sinal que na [Fundamentação teórica](#fundamentação-teórica): é positivo quando o modelo prevê acima do real. Um modelo bem ajustado tem $\bar e \approx 0$, resíduos sem padrão em relação a $\hat y$ e pontos $(y_i, \hat y_i)$ próximos da reta $\hat y = y$. Quando $\bar e \approx 0$, $s_e$ coincide praticamente com o RMSE de teste.

**Conclusões dos resultados finais.**

**Variabilidade entre sementes.**

<table>
  <tr>
    <td align="center">
      <img src="figures/boxplots/14_variabilidade_rmse_sementes.png" alt="Variabilidade do RMSE de validação entre 5 sementes" width="70%">
    </td>
  </tr>
</table>

Cada algoritmo tem 5 valores de RMSE de validação, um por semente. O GD aparece como um traço, porque é determinista: 4,7386 MW nas 5 sementes, praticamente o valor de θ\* (4,7388 MW, a linha a tracejado). O mini-batch é o mais disperso, de 4,7343 a 4,7427 MW, e o SGD vai de 4,7375 a 4,7432 MW. Algumas sementes ficam abaixo de θ\*, porque θ\* minimiza o erro no treino e não na validação. As diferenças entre sementes são inferiores a 0,01 MW, muito abaixo do erro do próprio modelo.

**Observado vs previsto no teste.**

<table>
  <tr>
    <td align="center">
      <img src="figures/scatter_plots/15_observado_vs_previsto_teste.png" alt="Observado vs previsto (teste)" width="70%">
    </td>
  </tr>
</table>

O modelo final é o GD, que converge para θ\*. No teste, tem RMSE de 4,48 MW e R² de 0,93. Os pontos (y, ŷ) ficam junto da reta ŷ = y em toda a gama da PE. A correlação entre observado e previsto é 0,964, e o seu quadrado coincide com o R².

**Resíduos no teste.**

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="figures/scatter_plots/16_residuos_vs_previsao.png" alt="Resíduo vs previsão (teste)" width="100%">
    </td>
    <td width="50%" valign="top">
      <img src="figures/boxplots/16_boxplot_residuos_teste.png" alt="Resíduos no teste (ŷ − y)" width="100%">
    </td>
  </tr>
</table>

Os resíduos ŷ − y têm média de 0,006 MW e desvio-padrão de 4,48 MW, o mesmo valor do RMSE de teste, como deve acontecer quando a média é quase nula. A distribuição é quase simétrica (assimetria −0,06 e mediana 0,25 MW), e 96 % dos resíduos ficam a menos de dois desvios-padrão da média, perto dos 95 % de uma distribuição normal. Os extremos vão de −16,8 a 23,3 MW.

No gráfico do resíduo contra a previsão há uma ligeira curvatura: o resíduo médio é −2,2 MW nas previsões abaixo de 435 MW, cerca de +1 MW entre 435 e 465 MW e −1,6 MW acima de 475 MW ([tabela](documents/calculos.md#9-resíduos-no-teste)). O modelo subestima a PE nos extremos e sobrestima-a no meio. A relação entre as variáveis e a PE não é exatamente linear, e este é um limite do modelo linear com estas quatro variáveis.

**Tabela-resumo das configurações e resultados finais.**

| Configuração | η | B | Épocas | Atualizações | Tempo (s) | RMSE treino | RMSE validação | RMSE teste | R² teste | ‖θ − θ\*‖ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Referência θ\* (QR) | — | — | — | — | — | 4,5341 | 4,7388 | 4,4832 | 0,9298 | 0 |
| GD | 0,5 | 6698 | 127 | 127 | 0,012 | 4,5341 | 4,7386 | 4,4831 | 0,9298 | 0,0132 |
| Mini-batch | 0,01 | 32 | 150 | 31 500 | 0,11 | 4,5356 | 4,7394 | 4,4847 | 0,9298 | 0,0878 |
| SGD, γ = 0,5 | 0,01 | 1 | 60 | 401 880 | 1,3 | 4,5348 | 4,7402 | 4,4828 | 0,9298 | 0,0562 |
| GD, dados brutos | 10⁻⁶ | 6698 | 300 | 300 | 0,029 | 15,1239 | 14,9972 | 14,8491 | 0,2303 | 469,17 |

Os RMSE estão em MW e os tempos são os de uma execução, que variam ligeiramente de execução para execução. O GD, o mini-batch e o SGD mostram a média das 5 sementes; a referência e o GD com dados brutos correm uma vez. Nos dados padronizados, os três algoritmos ficam a menos de 0,1 de θ\* e têm os mesmos erros que a referência nos três conjuntos. Nos dados brutos, o GD com a maior taxa estável fica muito aquém: RMSE de teste de 14,85 MW e R² de 0,23, a 469 de θ\*.

Fontes: [enunciado](documents/enunciado_trabalho_computacional.pdf), secção 8.

## Integração e validação

O script [`projeto_gd_ccpp.py`](projeto_gd_ccpp.py) corre do início ao fim sem alterações manuais e sem erros, a partir de qualquer pasta, como descrito em [Como Executar o Projeto](#como-executar-o-projeto). Mostra as tabelas na consola e guarda as 43 figuras em `figures/`, organizadas por tipo de gráfico. A ilustração da [curiosidade sobre o mini-batch](#curiosidade-o-tamanho-do-lote-quando-há-vários-mínimos), com dados simulados, é a única figura da pasta que o script não gera. Uma execução completa demorou cerca de 90 s, com Python 3.9.6, NumPy 2.0.2, pandas 2.3.3 e matplotlib 3.9.4. O tempo foi medido sem janelas, com `MPLBACKEND=Agg python projeto_gd_ccpp.py`: com o modo interativo do matplotlib, cada figura abre numa janela e o script só avança quando essa janela é fechada.

**Reprodutibilidade.**

- A divisão em treino, validação e teste usa a semente 42 (`np.random.default_rng(42)`).
- As experiências aleatórias usam as sementes 0, 1, 2, 3 e 4 (`SEMENTES`), que fixam a ordem dos exemplos em cada época. Os pontos de partida aleatórios são gerados com a semente 0.
- As métricas, os valores de J e os θ finais repetem-se entre execuções. Só mudam os tempos e, de máquina para máquina, os erros de arredondamento, muito abaixo das casas decimais apresentadas.

## Conclusão

O problema tem uma solução única. A Hessiana (1/N)X̃ᵀX̃ tem todos os valores próprios positivos, o menor igual a 0,1021, por isso J é estritamente convexa e θ\* é o único mínimo. Obtida por QR, sem inverter X̃ᵀX̃, a referência tem RMSE de 4,53 MW no treino e de 4,74 MW na validação. As três inicializações levaram o GD ao mesmo ponto, a 0,013 de θ\*; a mais afastada precisou de mais 30 épocas, como a recursão do erro prevê.

A padronização decide se o problema se resolve por gradiente. Com ela, κ = 23,84 e o GD converge para qualquer η abaixo de 0,82. Sem ela, κ ≈ 4,4 × 10¹⁰ e o limite desce para 1,9 × 10⁻⁶. Nos dados brutos, nenhuma das três variantes chegou perto de θ\*: o melhor RMSE de validação foi 6,30 MW, no SGD, contra 4,74 MW com padronização.

A taxa de aprendizagem tem de baixar quando o lote diminui. No GD, a taxa adequada foi 0,5, e o limite teórico confirmou-se: 0,8 converge e 1,0 diverge. No mini-batch e no SGD, os melhores RMSE de validação deram-se com 0,01 e 0,001. Com η constante, o SGD fica a oscilar à volta do mínimo; o decaimento γ = 0,5 reduziu a distância a θ\* de 0,62 para 0,085 e o desvio de J entre sementes de 0,19 para 0,003.

A comparação entre algoritmos depende da escala do eixo. Por época, os lotes pequenos ganham: ao fim de 100 épocas com η = 0,01, o SGD tem RMSE de validação de 4,77 MW e o GD ainda está em 166 MW. Por atualização, com o mesmo η, as curvas coincidem, e a vantagem por época vem só do número de atualizações. Por tempo, ganha o GD: fez 127 atualizações vetorizadas, contra 401 880 do SGD, que demorou cerca de 100 vezes mais. Lotes maiores dão resultados mais estáveis: o desvio do RMSE de validação entre sementes desce de 0,021 com B = 1 para 0,0005 com B = 128.

Com as configurações escolhidas na validação, os três algoritmos generalizam da mesma forma. O RMSE de teste fica em 4,48 MW e o R² em 0,93 nos três, iguais aos da referência, e os erros de treino (4,53 MW) e de validação (4,74 MW) estão próximos do de teste, sem sinais de sobreajustamento num modelo de 5 parâmetros. Os resíduos no teste têm média quase nula, mas mostram uma ligeira curvatura em relação à previsão: a relação não é exatamente linear, um limite do modelo com estas quatro variáveis.

Neste problema, com 6698 exemplos e 5 parâmetros, o GD com dados padronizados é a melhor escolha: é determinista, o mais rápido e o que fica mais perto de θ\*. A vantagem do SGD e do mini-batch, mais progresso por época, só compensaria com conjuntos de dados muito maiores, em que uma passagem completa pelos dados é cara.

## Plano de Trabalho

O trabalho foi dividido em três partes: dados, teoria e implementação (Artur), experiências (Luan) e integração e conclusões (Artur e Luan).

| Aluno | Responsabilidade |
| :---: | --- |
| Artur | [Preparação e validação do dataset](#preparação-e-validação-do-dataset), [Análise das estatísticas descritivas](#análise-das-estatísticas-descritivas), [Correlações](#correlações) e [Divisão do dataset](#divisão-do-dataset) |
| Artur | [Padronização e matriz X̃](#padronização-e-matriz-x̃) |
| Artur | [Fundamentação teórica](#fundamentação-teórica) e [Solução de referência θ\*](#solução-de-referência-θ) |
| Artur | [Implementação de GD, SGD e mini-batch](#implementação-de-gd-sgd-e-mini-batch) e [Critérios de paragem e métricas](#critérios-de-paragem-e-métricas) |
| Luan | [Taxa de aprendizagem](#taxa-de-aprendizagem), [Dimensão do mini-batch](#dimensão-do-mini-batch) e [Inicialização](#inicialização) |
| Luan | [Decaimento da taxa de aprendizagem](#decaimento-da-taxa-de-aprendizagem) e [Comparação experimental](#comparação-experimental) |
| Luan | [Resultados obrigatórios](#resultados-obrigatórios) |
| Artur e Luan | [Integração e validação](#integração-e-validação) e [Conclusão](#conclusão) |
| Artur e Luan | Desenvolvimento dos slides |

## Referências

1. **Aggarwal, C. C.** (2020). *Linear Algebra and Optimization for Machine Learning*. Springer. Livro de referência da unidade curricular, usado sobretudo nos capítulos de álgebra linear, valores próprios e otimização.
2. **Bishop, C. M.** (2006). *Pattern Recognition and Machine Learning*. Springer. Capítulo 3, sobre modelos de regressão linear.
3. **Keskar, N. S., Mudigere, D., Nocedal, J., Smelyanskiy, M. e Tang, P. T. P.** (2017). On large-batch training for deep learning: generalization gap and sharp minima. *International Conference on Learning Representations (ICLR)*. Disponível em <https://arxiv.org/abs/1609.04836>.
4. [Silva, L.](https://www.isel.pt/docentes/luis-manuel-ferreira-da-silva) (2026). *Métodos Matemáticos em Inteligência Artificial*: slides das aulas. ISEL, Departamento de Matemática.
5. [Silva, L.](https://www.isel.pt/docentes/luis-manuel-ferreira-da-silva) (2026). *Fichas de exercícios de Métodos Matemáticos em Inteligência Artificial*. ISEL, Departamento de Matemática.
6. **Tüfekci, P. e Kaya, H.** (2014). *Combined Cycle Power Plant* [conjunto de dados]. UCI Machine Learning Repository. Disponível em <https://doi.org/10.24432/C5002N>.
7. **Tüfekci, P.** (2014). Prediction of full load electrical power output of a base load operated combined cycle power plant using machine learning methods. *International Journal of Electrical Power & Energy Systems*, 60, 126-140.
