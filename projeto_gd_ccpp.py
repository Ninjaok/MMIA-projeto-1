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
pode ser executada à parte, como num notebook. As células de texto
("# %% [markdown]") contêm as anotações e conclusões do trabalho.
"""



# %% [markdown]
# # Gradiente Descendente: teoria, implementação e análise experimental
# **Métodos Matemáticos em Inteligência Artificial** · Grupo: Artur · Luan
#
# | Parte | Quem | Secções |
# |---|---|---|
# | A | Artur | A1–A8 |
# | B | Luan | B1–B6 |
# | C | Artur e Luan | C1–C2 |
#
# A lista de tarefas com as referências de estudo está em `docs/tarefas.md`.


# %% [markdown]
# ---
# # PARTE A — [ARTUR]


# %% [markdown]
# ## [ARTUR] A1. Carregar os dados
#
# **Tarefa:** carregar o dataset CCPP e confirmar N = 9568 e que não há valores em falta. *(Enunciado §2)*


# %%
import os

# Pasta onde está este ficheiro: os dados são lidos de data/ relativo a ela,
# por isso o script corre a partir de qualquer pasta, sem Google Colab.
PASTA_DO_PROJETO = os.path.dirname(os.path.abspath(__file__))
CAMINHO_DOS_DADOS = os.path.join(PASTA_DO_PROJETO, "data", "Folds5x2_pp.csv")

print("Pasta do projeto:", PASTA_DO_PROJETO)
print("Ficheiro de dados:", CAMINHO_DOS_DADOS)


# %%
import time
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


os.getcwd()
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


# %% [markdown]
# **A1. Carregamento e validação dos dados**
#
# Os dados foram lidos do ficheiro Folds5x2_pp.xlsx, na primeira folha. As cinco folhas do ficheiro têm as mesmas observações por ordens diferentes, segundo o README do dataset, por isso basta uma. A tabela tem 9568 linhas e 5 colunas (AT, V, AP, RH e PE), como indica o enunciado, e nenhuma coluna tem valores em falta.
#
# Há 41 linhas duplicadas, o que corresponde a 0,43 % das observações. Cada uma é cópia exata de outra nas cinco colunas, e não existem linhas com AT, V, AP e RH iguais e PE diferente. Mantivemos as duplicadas porque o enunciado fixa N = 9568 e porque removê-las altera as médias e os desvios-padrão em menos de 0,03.


# %% [markdown]
# ## [ARTUR] A2. Análise exploratória
#
# **Tarefa:** estatísticas descritivas, distribuições das 5 variáveis, matriz de correlações; identificar as diferenças de escala e discutir as consequências para a otimização. *(§5.1)*


# %%
explotatoria = df.describe().T
explotatoria["amplitude"]= explotatoria["max"] - explotatoria["min"]

explotatoria = explotatoria.round(4)

print(explotatoria)


# %% [markdown]
# **Conclusões das estatísticas descritivas**
#
# As quatro variáveis explicativas têm escalas muito diferentes. A média do AP (1013,2591 mbar) é 51,56 vezes maior do que a do AT (19,6512 °C).
#
# O AP varia pouco em relação à sua média: o desvio-padrão é 5,9388 e a razão desvio/média é 0,0059, contra valores entre 0,1992 e 0,3792 nas outras explicativas. Sem padronização, a coluna do AP fica quase proporcional à coluna de 1s que vamos juntar aos dados para o termo independente b (matriz X̃, construída na A4). Isso torna difícil separar o efeito de b do efeito do peso do AP.
#
# Estas diferenças de escala dificultam o gradiente descendente, porque um tamanho de passo adequado para um peso pode ser demasiado grande para outro (livro, secção 4.5.5). Por isso, os dados vão ser padronizados na A4.
#
# O RH atinge 100,16 %, e 55 observações estão acima de 100 %. Uma humidade relativa acima de 100 % não é fisicamente esperada. O mais provável é ser ruído do sensor, mas o dataset não documenta a causa.


# %%
unidades = {"AT": "°C", "V": "cm Hg", "AP": "mbar", "RH": "%", "PE": "MW"}

for i in df.columns:
    plt.hist(df[i], bins=30)
    plt.title(f"Distribuição de {i}")
    plt.xlabel(f"{i} ({unidades[i]})")
    plt.ylabel("Número de observações")
    plt.show()


# %% [markdown]
# **Conclusões dos histogramas**
#
# O AT e a PE têm dois picos. No AT, o pico maior está perto de 25 °C e o menor perto de 14 °C. Na PE, o pico maior está perto de 440 MW e o segundo perto de 465 MW. A média e a mediana calculadas no `describe()` não mostram esta forma.
#
# Os picos principais do AT e da PE ficam em lados opostos da escala: a temperatura concentra-se nos valores altos e a energia nos valores baixos. Isto é coerente com a correlação negativa entre as duas variáveis (−0,9481).
#
# O V tem um pico estreito perto de 41 cm Hg e uma zona larga entre 60 e 72 cm Hg. Há 13 observações entre 25,36 e 27,2 cm Hg, separadas das restantes, que começam acima de 32,8 cm Hg.
#
# O AP tem um único pico, perto de 1013 mbar, e é a variável com a forma mais simétrica.
#
# O RH concentra-se entre 60 % e 90 %, com uma cauda à esquerda que desce até 25,56 %. À direita, os valores terminam perto de 100 %, o limite físico da humidade relativa.
#
# A regressão linear não exige que as variáveis tenham distribuição normal, por isso estas formas não impedem o ajuste do modelo.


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

plt.imshow(matriz_corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Correlação")

plt.xticks(range(len(nomes)), nomes)
plt.yticks(range(len(nomes)), nomes)

for linha in range(len(nomes)):
    for coluna in range(len(nomes)):
        valor = matriz_corr.iloc[linha, coluna]
        plt.text(coluna, linha, f"{valor:.2f}", ha="center", va="center")

plt.title("Matriz de correlações")
plt.show()


# %% [markdown]
#
# **Correlação com a PE**
#
# | Variável | Correlação com PE | Classificação |
# |---|---|---|
# | AT | −0,9481 | forte negativa |
# | V | −0,8698 | forte negativa |
# | AP | 0,5184 | moderada positiva |
# | RH | 0,3898 | moderada positiva |
#
# O AT é a variável com a relação linear mais forte com a energia produzida: quando a temperatura sobe, a PE tende a descer. O V tem uma relação do mesmo sentido, um pouco mais fraca. O AP e o RH têm relações positivas e moderadas. A classificação usa os limites |r| ≥ 0,7 (forte) e 0,3 ≤ |r| < 0,7 (moderada), escolhidos por nós como convenção.
#
# **Correlação entre as variáveis explicativas**
#
# O par AT e V tem uma correlação de 0,8441: as duas variáveis tendem a subir e a descer juntas. Os pares AT e RH (−0,5425), AT e AP (−0,5075), V e AP (−0,4135) e V e RH (−0,3122) têm correlações moderadas. O AP e o RH praticamente não têm relação linear (0,0996).
#
# Como o AT e o V transportam informação parecida, o algoritmo tem mais dificuldade em decidir que parte do efeito pertence a cada peso. As quatro variáveis mantêm-se no modelo, porque o enunciado define o modelo com AT, V, AP e RH.
#
# A correlação mede apenas relações lineares. Um valor perto de zero, como o do AP com o RH, indica ausência de relação linear e não ausência de qualquer relação.


# %% [markdown]
# ## [ARTUR] A3. Divisão treino / validação / teste
#
# **Tarefa:** dividir aleatoriamente em 70 / 15 / 15 %, de forma reprodutível. *(§5.2)*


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


# %% [markdown]
# **Conclusões da divisão dos dados**
#
# As 9568 observações foram divididas aleatoriamente em treino (6698, 70 %), validação (1435, 15 %) e teste (1435, 15 %), com a semente 42 em `np.random.default_rng`, o que torna a divisão reprodutível. O tamanho do teste foi calculado por subtração, para que os três conjuntos somem sempre o total.
#
# Os conjuntos não partilham linhas e, em cada um, X e y correspondem às mesmas observações. O treino é usado para ajustar os pesos, a validação para escolher os hiperparâmetros e o teste só na avaliação final.


# %% [markdown]
# ## [ARTUR] A4. Padronização e matriz X̃
#
# **Tarefa:** padronizar as 4 variáveis explicativas com μ e σ do treino (sem padronizar o termo independente) e construir X̃ nas versões bruta e padronizada. *(§2, §5.3)*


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


# %% [markdown]
# ### Conclusões da padronização e da matriz X̃
#
# Padronizámos as variáveis explicativas por causa das diferenças de escala encontradas na A2. A média do AP é 51,56 vezes maior do que a do AT. O desvio-padrão do AP é pequeno em relação à sua média, por isso a coluna do AP fica quase proporcional à coluna de 1s de X̃. Com variáveis em escalas tão diferentes, um tamanho de passo adequado para um peso pode ser demasiado grande para outro, e o gradiente descendente pode oscilar e convergir devagar. O efeito no condicionamento de X̃ᵀX̃ será quantificado na A6.
#
# Cada valor foi transformado com a fórmula (x − μ) / σ, que subtrai a média da variável e divide pelo seu desvio-padrão. Um valor padronizado indica a quantos desvios-padrão a observação está da média: um valor positivo fica acima da média e um negativo fica abaixo. Por exemplo, a primeira observação do treino tem AT = 13,70 °C, que passa a −0,7966 depois da padronização.
#
# A média e o desvio-padrão de AT, V, AP e RH foram calculados só no treino, com o desvio-padrão a dividir por n (`ddof=0`). Depois de padronizado, o treino tem média 0 e desvio-padrão 1 em todas as variáveis. A validação e o teste foram padronizados com os mesmos valores do treino, e as suas médias ficaram entre −0,0412 e 0,0536.
#
# A coluna de 1s do termo independente foi acrescentada depois da padronização, por isso não foi padronizada, como exige o enunciado (secção 5.3). Obtivemos seis matrizes X̃ de 5 colunas (1, AT, V, AP, RH): treino, validação e teste, cada uma na versão bruta e na padronizada. A resposta PE não foi padronizada e mantém-se em MW.


# %% [markdown]
# ## [ARTUR] A5. Fundamentação teórica
#
# **Tarefa:** *(§3.1)*
# 1. ∇_w J(w,b) e ∂J/∂b
# 2. ∇J(θ) na forma matricial
# 3. Hessiana ∇²J(θ)
# 4. Convexidade; condições para convexidade estrita e unicidade do minimizador
# 5. Consequências da convexidade (mínimos locais vs globais)


# %% [markdown]
# **3.1.5 Consequências da convexidade**
#
# Uma função convexa e diferenciável nunca fica abaixo dos seus hiperplanos tangentes:
#
# $$J(\theta) \ge J(\theta_0) + \nabla J(\theta_0)^\top (\theta - \theta_0) \quad \text{para quaisquer } \theta, \theta_0.$$
#
# Se num ponto $\theta_0$ o gradiente é nulo, $\nabla J(\theta_0) = 0$, o segundo termo desaparece e fica $J(\theta) \ge J(\theta_0)$ para todo o $\theta$. Ou seja, $\theta_0$ é um mínimo global. Como J é convexa (alínea 4), qualquer ponto onde o gradiente se anula, e portanto qualquer mínimo local, é também um mínimo global.
#
# Quando $\tilde X$ tem as 5 colunas linearmente independentes, J é estritamente convexa e o minimizador é único (alínea 4). Esse minimizador é a solução de referência $\theta^*$ calculada na secção 3.2.
#
# Para o gradiente descendente, isto tem três consequências:
#
# 1. O algoritmo não pode ficar preso num mínimo local que não seja o global, porque esses mínimos não existem.
# 2. Como o minimizador é único, todas as inicializações levam ao mesmo $\theta^*$, se o algoritmo convergir. A inicialização só altera o número de iterações necessárias.
# 3. O gradiente só se anula em $\theta^*$, o que justifica usar $\|\nabla J(\theta)\|_2 < \varepsilon$ como critério de paragem. Um gradiente pequeno não garante, porém, que $\theta$ esteja perto de $\theta^*$. Como $\nabla J(\theta) = \nabla^2 J \, (\theta - \theta^*)$, temos $\|\theta - \theta^*\|_2 \le \|\nabla J(\theta)\|_2 / \lambda_{\min}$, onde $\lambda_{\min}$ é o menor valor próprio da Hessiana. Quando $\lambda_{\min}$ é muito pequeno, $\theta$ pode estar longe de $\theta^*$ mesmo com um gradiente pequeno.


# %% [markdown]
# ## [ARTUR] A6. Solução de referência θ*
#
# **Tarefa:** calcular θ* por QR ou pseudoinversa, sem inverter X̃ᵀX̃. *(§3.2)*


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


# %% [markdown]
# **Verificação da decomposição QR.** Para confirmar que a decomposição está correta, multiplicámos as duas matrizes obtidas e comparámos o produto Q·R com a matriz X̃ de treino padronizada (6698 × 5). O teste de igualdade exata (`np.array_equal`) falha, porque o computador arredonda os números nas últimas casas decimais. O teste com tolerância (`np.allclose`) passa. A maior diferença entre Q·R e X̃ é 9,28 × 10⁻¹⁴, muito abaixo da escala dos dados padronizados, que andam em geral entre −4 e 4. A decomposição reconstrói X̃ e pode ser usada para calcular θ* sem inverter X̃ᵀX̃.


# %%
#R_theta = Q^t*y

Qt_y = Q.T @ y_train_np
print(Qt_y.shape)
print(Qt_y.round(4))


# %% [markdown]
# **Lado direito do sistema.** Com X̃ = QR, o problema de mínimos quadrados passa a ser Rθ = Qᵀy, porque as colunas de Q são ortonormais (QᵀQ = I). O vetor `Qt_y` tem 5 valores, um por coluna de Q, e cada um mede quanto de y está na direção dessa coluna. Estes valores ainda não são os parâmetros do modelo (b e os pesos de AT, V, AP e RH). Para os obter, resolve-se Rθ = Qᵀy na célula seguinte, e é o R que liga as colunas de Q às colunas originais de X̃.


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


# %% [markdown]
# **Cálculo e verificação de θ\*.** Como R é triangular superior, o sistema Rθ = Qᵀy resolve-se de baixo para cima com `np.linalg.solve`, sem inverter X̃ᵀX̃. Obtivemos θ\* = (454,408; −14,8587; −2,9385; 0,2864; −2,3104), pela ordem b, AT, V, AP e RH. Para confirmar o resultado, calculámos θ\* de novo com `np.linalg.lstsq`, que resolve os mínimos quadrados por outro método (SVD). Os dois vetores coincidem (`np.allclose` devolve `True`) e X̃ tem rank 5, ou seja, as cinco colunas são independentes e o mínimo é único. Este θ\* é a referência usada para medir até onde chegam o GD, o SGD e o mini-batch.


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


# %% [markdown]
# **Verificação do QR e de θ\*.** As três propriedades da decomposição confirmam-se: QᵀQ = I, R é triangular superior e Q·R reconstrói X̃ (os três testes com `np.allclose` devolvem `True`). Com os resíduos r = X̃θ\* − y, o gradiente ∇J(θ\*) = (1/N)·X̃ᵀr tem as cinco componentes entre 1,3 × 10⁻¹⁴ e 4,3 × 10⁻¹⁴ em valor absoluto, o que corresponde a zero à precisão do computador. θ\* é, por isso, um ponto crítico de J. Como a Hessiana (1/N)·X̃ᵀX̃ tem todos os valores próprios positivos (o menor é 0,1021) e X̃ tem rank 5, J é estritamente convexa e este ponto crítico é o seu único mínimo global.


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


# %% [markdown]
# **Valores próprios da Hessiana e número de condição.** A Hessiana de J é H = (1/N)·X̃ᵀX̃ e não depende de θ. Os seus valores próprios são as curvaturas de J nas cinco direções principais. Nos dados padronizados vão de 0,1021 a 2,4354, e o valor 1,0 corresponde à direção do intercepto, porque a centragem deixa as outras colunas perpendiculares à coluna de 1s. Nos dados brutos vão de 2,35 × 10⁻⁵ a 1,04 × 10⁶: a curvatura máxima vem sobretudo de AP, com valores perto de 1013 hPa, e a mínima da direção em que AP e a coluna de 1s quase se anulam. Em ambos os casos todos os valores próprios são positivos, por isso J tem um único mínimo. O número de condição κ = λmax/λmin é 23,84 com padronização e 4,41 × 10¹⁰ sem ela. Para o gradiente descendente convergir, o passo tem de cumprir η < 2/λmax, ou seja, η < 0,82 nos dados padronizados e η < 1,9 × 10⁻⁶ nos brutos. Com um passo tão pequeno, a direção de curvatura 2,35 × 10⁻⁵ quase não avança, o que antecipa a lentidão do método sem padronização.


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
    ("Sem padronização", Xtil_train_bruto, theta_ref_bruto, 300, 0.3),
    ("Com padronização", Xtil_train_padro, theta_ref_padro, 20, 20),
]

fig = plt.figure(figsize=(14, 11))

for linha, (titulo, Xtil, theta_ref, largura_b, largura_ap) in enumerate(versoes):
    B, AP, Z = corte_J(Xtil, y_train_np, theta_ref, largura_b, largura_ap)

    # Superfície em ℝ³
    ax3d = fig.add_subplot(2, 2, 2 * linha + 1, projection="3d")
    ax3d.plot_surface(B, AP, Z, cmap="viridis")
    ax3d.set_title(f"{titulo}: superfície de J")
    ax3d.set_xlabel("b")
    ax3d.set_ylabel("w_AP")
    ax3d.set_zlabel("J")

    # Curvas de nível (a mesma superfície vista de cima)
    ax2d = fig.add_subplot(2, 2, 2 * linha + 2)
    curvas = ax2d.contour(B, AP, Z, levels=20, cmap="viridis")
    ax2d.plot(theta_ref[0], theta_ref[3], "r*", markersize=12, label="θ*")
    ax2d.set_title(f"{titulo}: curvas de nível de J")
    ax2d.set_xlabel("b")
    ax2d.set_ylabel("w_AP")
    ax2d.legend()
    fig.colorbar(curvas, ax=ax2d, label="J")

plt.tight_layout()
plt.show()


# %% [markdown]
# **Visualização de J em ℝ³.** Os gráficos mostram um corte de J em que variam apenas b e w_AP; os outros três parâmetros ficam fixos no valor de θ\*. Sem padronização, a superfície é uma ravina e as curvas de nível são retas quase paralelas, com elipses tão alongadas que não chegam a fechar dentro da janela. O fundo da ravina segue a direção em que subir b em cerca de 1013 e descer w_AP em 1 deixa as previsões quase iguais, porque AP varia pouco em torno de 1013 hPa e a sua coluna é quase paralela à coluna de 1s. É a direção do valor próprio mínimo, 2,35 × 10⁻⁵. Na mesma janela, J chega a cerca de 180 000 com variações de ±0,3 em w_AP e de ±300 em b. Com padronização, a superfície é uma taça e as curvas de nível são círculos centrados em θ\*: neste corte as duas curvaturas valem 1, porque a coluna de 1s e a coluna de AP padronizada são perpendiculares e têm a mesma escala. O κ = 23,84 do modelo completo vem de outras direções, sobretudo do par AT e V (correlação 0,84), que este corte não mostra. Para o gradiente descendente, a diferença é direta: na taça o gradiente aponta para θ\*, na ravina aponta quase perpendicularmente ao fundo, e o método oscila entre as paredes e avança devagar ao longo do vale.


# %% [markdown]
# **Conclusões da solução de referência e do condicionamento**
#
# As verificações anteriores fixam θ\* = (454,408; −14,8587; −2,9385; 0,2864; −2,3104), pela ordem b, AT, V, AP e RH, como o único mínimo de J nos dados padronizados. No treino, J(θ\*) ≈ 10,28, o que corresponde a um MSE de 20,56 e a um RMSE de cerca de 4,53 MW. Nenhum algoritmo pode descer abaixo deste custo no treino, e a distância ‖θ − θ\*‖ passa a medir quanto falta a cada método da Parte B.
#
# Os pesos padronizados dão a variação da PE por desvio-padrão de cada variável. O AT domina: cerca de −15 MW por desvio-padrão, contra menos de 3 MW em valor absoluto para as outras três. Em unidades originais, o mesmo efeito é −1,991 MW por °C. O termo independente é a média da PE no treino. O peso do RH é negativo apesar da correlação positiva com a PE (0,3898), porque mede o efeito do RH com AT, V e AP fixos.
#
# Os valores próprios têm três consequências para a implementação. Primeiro, como ∇J(θ) = H(θ − θ\*), qualquer θ cumpre ‖θ − θ\*‖ ≤ ‖∇J(θ)‖/λmin ≈ 9,8·‖∇J(θ)‖ nos dados padronizados; parar quando a norma do gradiente for inferior a ε garante que θ está a menos de cerca de 10ε de θ\*. Segundo, o próprio θ\* tem gradiente da ordem de 10⁻¹⁴ (10⁻¹¹ nos dados brutos), pelo que tolerâncias abaixo desse nível não são atingíveis. Terceiro, com η = 1/λmax, o erro na direção mais plana diminui por um fator 1 − 1/κ em cada iteração: reduzi-lo um milhão de vezes exige cerca de 330 iterações nos dados padronizados (κ = 23,84) e cerca de 6 × 10¹¹ nos brutos (κ = 4,41 × 10¹⁰).
#
# Daqui resulta a configuração da Parte B. As experiências com GD, SGD e mini-batch usam os dados padronizados, onde todos os passos da grelha do enunciado, de 10⁻⁵ a 10⁻¹, ficam abaixo do limite 2/λmax ≈ 0,82. Nos dados brutos, esses mesmos passos estão todos acima de 1,9 × 10⁻⁶ e o método diverge; a comparação pedida no enunciado exige passos abaixo desse valor, e mesmo assim não se espera convergência num número de épocas razoável. O κ que resta nos dados padronizados vem sobretudo do par AT e V (correlação 0,84).


# %% [markdown]
# ## [ARTUR] A7. Implementação de GD, SGD e mini-batch
#
# **Tarefa:** implementar de raiz (NumPy, sem otimizadores prontos), com os parâmetros: taxa de aprendizagem, máximo de épocas, inicialização, dimensão do mini-batch, embaralhamento e semente. *(§4)*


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

fig, eixos = plt.subplots(1, 5, figsize=(20, 4))

for k in range(5):
    t_min = -grad0[k] / H_diag[k]                # mínimo deste corte
    largura = max(abs(t_min) * 1.3, 30)
    valores_t = np.linspace(-largura * 0.15, largura, 200) if t_min > 0 else np.linspace(-largura, largura * 0.15, 200)

    delta_J = []
    for t in valores_t:
        theta = theta0.copy()
        theta[k] = t                             # só o parâmetro k muda
        delta_J.append(custo_J(theta, Xtil_train_padro, y_train_np) - J0)

    eixos[k].plot(valores_t, delta_J, label="ΔJ")
    eixos[k].plot(valores_t, grad0[k] * valores_t, "--", label="tangente em 0")
    eixos[k].scatter([t_min], [-(grad0[k] ** 2) / (2 * H_diag[k])], color="green", zorder=3, label="mínimo do corte")
    eixos[k].scatter([0], [0], color="orange", zorder=3)
    eixos[k].set_title(f"{nomes[k]}: gradiente = {grad0[k]:.2f}")
    eixos[k].set_xlabel(nomes[k])
    eixos[k].set_ylim(-(grad0[k] ** 2) / (2 * H_diag[k]) * 1.15, max(delta_J))

eixos[0].set_ylabel("ΔJ = J(θ) − J(0)")
eixos[0].legend()
plt.tight_layout()
plt.show()


# %% [markdown]
# **Cortes de J no ponto de partida θ = 0.** Cada gráfico mostra a variação de J quando se mexe num só parâmetro, com os outros quatro fixos em 0. Nos dados padronizados, cada corte é uma parábola de curvatura 1, e a inclinação da tangente em 0 é a componente correspondente de `gradiente_J`: −454,41 em b, 16,24 em w_AT, 14,91 em w_V, −8,73 em w_AP e −6,66 em w_RH. O gradiente descendente anda no sentido contrário à inclinação, por isso sobe b, w_AP e w_RH e desce w_AT e w_V. A componente de b é cerca de 28 vezes maior do que a maior das outras, e o corte de b é mais de 700 vezes mais profundo (cerca de −103 000 contra no máximo −132), pelo que o primeiro passo altera sobretudo o termo independente. O mínimo do corte de b, 454,41, coincide com o b de θ\*, porque a coluna de 1s é perpendicular às colunas padronizadas. Nos pesos isso não acontece: os mínimos dos cortes são −16,24, −14,91, 8,73 e 6,66, enquanto θ\* tem −14,86, −2,94, 0,29 e −2,31, e no RH até o sinal muda. A diferença vem das correlações entre variáveis, sobretudo AT e V (0,85). Por isso, acertar cada parâmetro uma única vez a partir de θ = 0 não chega a θ\*: o gradiente descendente atualiza os cinco em conjunto e repete o passo até convergir.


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
print("Inicializar c/ grande:", inicializar_theta("grande", 5, 0))


# %%
def treinar_gd(Xtil, y, eta, max_epocas, theta_inicial):
    theta = theta_inicial.copy()
    historico_J = [custo_J(theta, Xtil, y)] #lista de valores mse

    for epoca in range(max_epocas):
        grad = gradiente_J(theta, Xtil, y)
        theta = theta - eta * grad
        historico_J.append(custo_J(theta, Xtil, y)) #valor mse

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


# %% [markdown]
# **Primeiro teste do gradiente descendente (lote completo).** Com θ₀ = 0, η = 0,5 e 200 épocas nos dados padronizados, o GD chega a ‖θ − θ\*‖ = 2,9 × 10⁻⁴, e J desce de 103 389,71 para 10,278832, a cerca de 4 × 10⁻⁹ do valor mínimo calculado no A6. As diferenças que restam aparecem na quarta casa decimal de w_AT, w_V e w_RH. Em cada época, a componente do erro em cada direção própria é multiplicada por 1 − ηλ. Na direção de b, com λ = 1, o fator é 0,5, e o erro inicial de 454 fica abaixo de 10⁻⁹ ao fim de cerca de 40 épocas. Na direção de λmax = 2,4354, o fator é −0,22: essa componente troca de sinal em cada época, mas encolhe, porque η = 0,5 está abaixo do limite 2/λmax ≈ 0,82. Como todos os fatores têm valor absoluto menor que 1, J desce em todas as épocas. A direção mais lenta é a de λmin = 0,1021, ligada sobretudo ao par AT e V, com fator 0,949; ao fim de 200 épocas ainda resta cerca de 3 × 10⁻⁵ do erro inicial nessa direção, e é daí que vêm as diferenças na quarta casa decimal.


# %%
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


# %% [markdown]
# **Teste da função de treino com mini-batches.** Com θ₀ = 0, η = 0,01, 20 épocas e a semente 0, a mesma função foi corrida com B = 6698 (GD), B = 32 (mini-batch) e B = 1 (SGD), o que dá 20, 4200 e 133 960 atualizações. O GD fica a ‖θ − θ\*‖ = 371,9 e J = 69 135: cada passo reduz o erro em 1 %, e 454,7 × 0,99²⁰ ≈ 371,9, pelo que 20 passos deste tamanho estão longe de chegar a θ\*. O mini-batch chega a ‖θ − θ\*‖ = 0,137 e J = 10,2845, a 0,006 do mínimo de 10,2788. O SGD faz 32 vezes mais atualizações do que o mini-batch e termina mais longe, a 1,167 de θ\* e com J = 11,0970. Ao fim de uma só época já estava a 1,15, e as 19 épocas seguintes não o aproximaram: com η fixo, o gradiente de cada linha isolada desvia θ em direções diferentes e o método oscila à volta do mínimo. O SGD também demorou 1,00 s, contra 0,09 s do mini-batch, porque o ciclo em Python corre uma vez por linha. Estes valores servem para validar a implementação; a comparação entre algoritmos, com η ajustado a cada B e cinco sementes, fica para a Parte B.


# %% [markdown]
# ## [ARTUR] A8. Critérios de paragem e métricas
#
# **Tarefa:** pelo menos 2 critérios de paragem, mais o máximo de épocas *(§4.1)*; função para MSE, RMSE, R² e ‖θ − θ*‖ *(§7)*.


# %%
def treinar_mix_gd_c_criterios(Xtil, y, eta, max_epocas, 
theta_inicial, B, embaralhar=True, semente=0, tolerancia_J=None, 
tolerancia_gradiente=None, Xtil_validacao=None, y_validacao=None, decaimento=0.0):

    rng = np.random.default_rng(semente)
    N = len(y)
    theta = theta_inicial.copy()
    historico_J = [custo_J(theta, Xtil, y)]
    n_atualizacoes = 0
    motivo_paragem = "máximo de épocas"

    tempo_inicio = time.time()
    historico_tempo = [0.0]
    historico_J_validacao = []
    if Xtil_validacao is not None:
        historico_J_validacao.append(custo_J(theta, Xtil_validacao, y_validacao))

    for epoca in range(max_epocas):
        eta_epoca = eta / (1 + decaimento * epoca)

        if embaralhar:
            ordem = rng.permutation(N)
        else:
            ordem = np.arange(N)

        for inicio in range(0, N, B):
            idx = ordem[inicio:inicio + B]
            grad = gradiente_J(theta, Xtil[idx], y[idx])
            theta = theta - eta_epoca * grad
            n_atualizacoes += 1

        J_anterior = historico_J[-1]
        J_atual = custo_J(theta, Xtil, y)
        historico_J.append(J_atual)

        historico_tempo.append(time.time() - tempo_inicio)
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


# %% [markdown]
# **Critérios de paragem.** A função `treinar_mix_gd_c_criterios` termina o treino por uma de três razões, avaliadas no fim de cada época: atingir o número máximo de épocas; a variação do custo ficar abaixo de uma tolerância, |J(θₖ) − J(θₖ₋₁)| < ε_J; ou a norma do gradiente ficar abaixo de outra, ‖∇J(θₖ)‖ < ε_g. O gradiente do segundo critério é calculado sempre com o conjunto de treino completo, porque o gradiente de um lote pequeno tem ruído e não se anula em θ\*. Cada critério pode ser desligado passando `None`, e a função devolve o motivo da paragem.
#
# Os critérios foram testados repetindo o mesmo treino três vezes, com GD (B = 6698), θ₀ = 0, η = 0,5 e um máximo de 1000 épocas. Com ε_J = 10⁻⁶, o treino parou na época 127, a ‖θ − θ\*‖ = 0,0132. Com ε_g = 10⁻³, parou na época 133, a ‖θ − θ\*‖ = 0,00962. Sem critérios, fez as 1000 épocas e terminou a menos de 10⁻⁶ de θ\*. Os dois critérios estão ligados: num passo de GD, J(θₖ) − J(θₖ₊₁) ≈ η‖∇J(θₖ)‖², pelo que exigir ΔJ < 10⁻⁶ com η = 0,5 equivale a exigir ‖∇J‖ ≲ 1,4 × 10⁻³, um pouco menos exigente do que o critério do gradiente com 10⁻³. Só o critério do gradiente dá uma garantia direta sobre a distância ao mínimo, porque ‖θ − θ\*‖ ≤ ‖∇J(θ)‖/λmin, com λmin = 0,1021. Com ε_g = 10⁻³, essa distância fica abaixo de cerca de 0,0098; a distância medida, 0,00962, ficou praticamente sobre o limite, porque o erro que resta está quase todo na direção de λmin.
#
# A mesma relação mostra o risco do critério de J. Como ΔJ ≈ η‖∇J‖², com um passo pequeno o custo varia pouco de uma época para a outra mesmo longe do mínimo. Com η = 10⁻⁴ e ε_J = 10⁻⁶, é de esperar que o treino pare quando ‖∇J‖ ≈ 0,1, a uma distância de θ\* que pode chegar a cerca de 1. Nas experiências com taxas pequenas convém, por isso, usar os dois critérios em conjunto e confiar sobretudo no do gradiente. Escolheu-se ε_g = 10⁻³ por garantir uma distância a θ\* da ordem de um centésimo, e ε_J = 10⁻⁶ por corresponder, num custo próximo de 10, a uma variação de cerca de uma parte em dez milhões.
#
# **Registos e decaimento da taxa de aprendizagem.** A função regista também, no fim de cada época, o tempo decorrido desde o início do treino e, quando recebe o conjunto de validação, o custo J nesse conjunto. Aceita ainda um decaimento da taxa de aprendizagem, ηₖ = η₀/(1 + γk), em que k é o número da época e γ é o parâmetro `decaimento`; com γ = 0, o valor por omissão, o passo é constante. Repetidos os três testes com estes acrescentos e os valores por omissão, os resultados foram os mesmos (127, 133 e 1000 épocas), pelo que o registo e o decaimento não alteram o algoritmo quando não são usados. Estes elementos servem a Parte B: o tempo permite comparar os algoritmos em função do tempo de execução, o custo de validação permite escolher os hiperparâmetros sem usar o conjunto de teste, e o decaimento destina-se a reduzir a oscilação do SGD à volta do mínimo, que com η constante ficou a cerca de 1,17 de θ\* no teste da A7.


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


# %% [markdown]
# **Métricas de avaliação.** A função `metricas` recebe um vetor θ e um conjunto de dados e devolve quatro valores: o erro quadrático médio, MSE = (1/N)Σ(ŷᵢ − yᵢ)²; a sua raiz, RMSE, na mesma unidade da PE (MW); o coeficiente de determinação, R² = 1 − Σ(ŷᵢ − yᵢ)²/Σ(yᵢ − ȳ)², que indica a fração da variação da PE explicada pelo modelo; e a distância ‖θ − θ\*‖ à solução de referência. Está separada da função de treino para poder ser aplicada a qualquer conjunto: ao treino e à validação durante a escolha dos hiperparâmetros, e ao teste só na avaliação final. Aplicada ao próprio θ\*, dá MSE = 20,558, RMSE = 4,534 MW e R² = 0,9298 no treino, e MSE = 22,456, RMSE = 4,739 MW e R² = 0,9222 na validação. O MSE de treino é o dobro de J(θ\*) = 10,279, porque J tem o fator ½. Na validação, que não foi usada para estimar θ\*, o RMSE sobe 0,2 MW e o R² desce 0,008; com cinco parâmetros para 6698 observações de treino, uma diferença desta ordem não sugere sobreajustamento. Um RMSE de 4,7 MW corresponde a cerca de 1 % da PE média no treino, 454 MW. Os valores de treino são o menor MSE e o maior R² que um modelo linear com estas quatro variáveis pode ter nesse conjunto, e servem de referência para avaliar os resultados do GD, do SGD e do mini-batch.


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


# %% [markdown]
# **Conclusão da implementação (A7).** Os três algoritmos estão numa só função, `treinar_mix_gd_c_criterios`, em que o tamanho do lote B define a variante: B = 1 corresponde ao SGD, B = N_treino = 6698 ao GD e valores intermédios ao mini-batch. Em cada época, as linhas de treino são baralhadas (se `embaralhar=True`, com a semente indicada), divididas em lotes de B linhas, e θ é atualizado uma vez por lote com θ ← θ − η∇J, em que o gradiente é calculado só com as linhas do lote. A função aceita os parâmetros pedidos no enunciado (taxa de aprendizagem, número máximo de épocas, inicialização, dimensão do mini-batch, embaralhamento e semente). O ponto de partida é gerado por `inicializar_theta`: θ₀ = 0, ou valores aleatórios normais de média 0 e desvio-padrão 0,01 ou 100.
#
# No teste final, com θ₀ = 0 e os dois critérios de paragem ligados, o GD (η = 0,5) parou pelo critério da variação de J na época 127, a 0,013 de θ\*. O mini-batch com B = 32 (η = 0,05) e o SGD (η = 0,005) chegaram ao máximo de épocas (200 e 30), a 0,196 e 0,529 de θ\*: com η constante, o ruído dos lotes pequenos mantém θ a oscilar à volta do mínimo, e nem a variação de J nem a norma do gradiente descem até às tolerâncias. O RMSE de validação dos três ficou entre 4,739 MW, igual ao de θ\*, e 4,770 MW. Com decaimento ηₖ = 0,005/(1 + 0,2k), o mesmo SGD terminou a 0,131 de θ\*, quatro vezes mais perto do que com η constante. Nos dados brutos, com η = 0,01, o GD divergiu: J foi multiplicado por cerca de 1,07 × 10⁸ em cada época, o que coincide com (1 − ηλmax)² = 10 353² ≈ 1,07 × 10⁸, calculado a partir do maior valor próprio da Hessiana. A função de treino, a função `metricas` e a solução de referência θ\* ficam prontas para as experiências da Parte B.


# %% [markdown]
# ---
# ### Passagem Artur → Luan
# O Luan usa daqui para a frente: os conjuntos de dados (brutos e padronizados), θ*, a função de treino e a função de métricas.


# %% [markdown]
# ---
# # PARTE B — [LUAN]


# %% [markdown]
# ## [LUAN] B1. Taxa de aprendizagem (com e sem padronização)
#
# **Tarefa:** para cada variante, comparar ≥ 5 valores de η em várias ordens de grandeza, com dados padronizados e não padronizados; identificar η pequeno / adequado / divergente; relacionar com os valores próprios da Hessiana e com o condicionamento de X̃ᵀX̃. *(§5.3, §6.1)*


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
):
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
    }


# %%
# B1 · taxa de aprendizagem por variante (dados padronizados). As grelhas atravessam de
# propósito o limite η < 2/λmax ≈ 0,821; as tolerâncias ficam desligadas para ver a
# trajetória completa num número fixo de épocas.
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
    for taxa in taxas:
        with np.errstate(all="ignore"):
            resumo = treinar_e_resumir(
                Xtil_treino=Xtil_train_padro,
                Xtil_validacao=Xtil_valid_padro,
                theta_referencia=theta_ref_padro,
                eta=taxa,
                B=tamanho_lote,
                max_epocas=epocas_maximas,
                theta_inicial=theta0_B1,
                semente=0,
                tolerancia_J=None,
                tolerancia_gradiente=None,
            )
        historicos_B1[nome][taxa] = resumo["historico_J"]

        J_inicial = resumo["historico_J"][0]
        J_final = resumo["J_final"]
        divergiu = (not np.isfinite(J_final)) or (J_final > J_inicial)
        linhas_B1.append({
            "Variante": nome,
            "η": taxa,
            "Épocas": resumo["epocas"],
            "J final": J_final,
            "RMSE validação": resumo["RMSE_validacao"],
            "‖θ − θ*‖": resumo["distancia_theta_ref"],
            "Estado": "diverge" if divergiu else "converge",
        })

tabela_B1 = pd.DataFrame(linhas_B1)
print("Varrimento da taxa de aprendizagem (dados padronizados, θ0 = 0)")
print(tabela_B1.round(4))


# %%
# Trajetórias de J por época, uma subfigura por variante, com escala
# logarítmica no eixo de J. As taxas que divergem aparecem a tracejado.
figura_B1, eixos_B1 = plt.subplots(1, 3, figsize=(16, 4.6))

for eixo, (nome, tamanho_lote, epocas_maximas, taxas) in zip(eixos_B1, variantes_B1):
    for taxa in taxas:
        historico = np.array(historicos_B1[nome][taxa], dtype=float)
        finito = np.isfinite(historico)
        divergiu = (not np.isfinite(historico[-1])) or (historico[-1] > historico[0])
        eixo.plot(
            np.arange(len(historico))[finito],
            historico[finito],
            linestyle="--" if divergiu else "-",
            label=f"η = {taxa:g}",
        )
    eixo.set_yscale("log")
    eixo.set_ylim(5, 2e5)          # as taxas que divergem saem pelo topo
    eixo.set_title(f"{nome} (B = {tamanho_lote})")
    eixo.set_xlabel("época")
    eixo.set_ylabel("J (treino)")
    eixo.legend(fontsize=8)
    eixo.grid(True, which="both", alpha=0.3)

figura_B1.suptitle("B1 · Efeito da taxa de aprendizagem em cada variante (dados padronizados)")
figura_B1.tight_layout()
plt.show()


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
for rotulo in historicos_padro_bruto:
    historico = np.array(historicos_padro_bruto[rotulo], dtype=float)
    finito = np.isfinite(historico)
    eixo_B1pb.plot(
        np.arange(len(historico))[finito],
        historico[finito],
        marker="o" if finito.sum() <= 3 else None,
        label=rotulo,
    )
eixo_B1pb.set_yscale("log")
eixo_B1pb.set_ylim(5, 1e6)
eixo_B1pb.set_title("B1 · Padronização vs dados brutos (GD, θ0 = 0)")
eixo_B1pb.set_xlabel("época")
eixo_B1pb.set_ylabel("J (treino)")
eixo_B1pb.legend()
eixo_B1pb.grid(True, which="both", alpha=0.3)
figura_B1pb.tight_layout()
plt.show()


# %% [markdown]
# **Conclusões da taxa de aprendizagem.**
#
# Nos dados padronizados, o GD segue o limite teórico η < 2/λmax ≈ 0,821: com η = 0,8 converge e atinge θ* (‖θ − θ*‖ = 0); com η = 1,0 diverge (J passa de 10⁵ para 10⁹⁶). Taxas pequenas convergem devagar — η = 0,001 fica em RMSE de validação 337 ao fim de 300 épocas; η = 0,1 já chega a 4,74 MW. A taxa adequada para o GD é 0,5.
#
# O mini-batch (B = 32) e o SGD (B = 1) usam taxas menores: o melhor mini-batch é η = 0,01 (‖θ − θ*‖ = 0,07) e o melhor SGD é η = 0,001 (‖θ − θ*‖ = 0,17). Taxas maiores aumentam o ruído da trajetória sem chegarem a divergir.
#
# Sem padronização, a Hessiana tem λmax ≈ 1,0×10⁶, logo η < 1,9×10⁻⁶. A taxa η = 0,5 que converge nos dados padronizados explode nos brutos; a maior taxa estável (η = 1×10⁻⁶) quase não progride (RMSE de validação 15,0 contra 4,74), porque κ ≈ 4,4×10¹⁰. A padronização é indispensável para o gradiente descendente.


# %% [markdown]
# ## [LUAN] B2. Dimensão do mini-batch
#
# **Tarefa:** B ∈ {1, 8, 32, 128, N_treino}; registar épocas, nº de atualizações, tempo, J final, erro de validação e variabilidade da trajetória. *(§6.2)*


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
# pequenos descem mais depressa (mais atualizações por época); por atualização,
# o GD é o mais eficiente (cada passo usa o gradiente exato). É a troca que a
# Parte V vai aprofundar.
figura_B2, (eixo_epoca_B2, eixo_atualizacao_B2) = plt.subplots(1, 2, figsize=(14, 5))

for rotulo, tamanho_lote in tamanhos_lote_B2:
    resumos = historicos_B2[rotulo]
    historico_medio = np.array([resumo["historico_J"] for resumo in resumos]).mean(axis=0)
    eixo_tempo = np.arange(len(historico_medio))
    atualizacoes_por_epoca = resumos[0]["n_atualizacoes"] / resumos[0]["epocas"]

    eixo_epoca_B2.plot(eixo_tempo, historico_medio, label=rotulo)
    eixo_atualizacao_B2.plot(eixo_tempo * atualizacoes_por_epoca, historico_medio, label=rotulo)

for eixo, titulo, rotulo_x, escala_x in [
    (eixo_epoca_B2, "J por época", "época", "linear"),
    (eixo_atualizacao_B2, "J por atualização", "nº de atualizações", "log"),
]:
    eixo.set_yscale("log")
    eixo.set_xscale(escala_x)
    eixo.set_title(titulo)
    eixo.set_xlabel(rotulo_x)
    eixo.set_ylabel("J (treino)")
    eixo.legend(fontsize=8)
    eixo.grid(True, which="both", alpha=0.3)

figura_B2.suptitle("B2 · Mesma taxa, lotes diferentes: por época vs por atualização")
figura_B2.tight_layout()
plt.show()


# %% [markdown]
# **Conclusões da dimensão do mini-batch.**
#
# Com a mesma taxa η = 0,01 e 100 épocas, o número de atualizações por época é N_treino/B: o SGD faz 669 800 atualizações, o mini-batch B = 32 faz 21 000 e o GD apenas 100. Por época, os lotes pequenos descem muito mais depressa — o SGD chega a RMSE de validação 4,77 e o GD, com só 100 passos, fica em 166. Por atualização, porém, o GD é o mais eficiente, porque cada passo usa o gradiente exato de todo o treino.
#
# Lotes maiores reduzem o ruído: o desvio-padrão do RMSE entre as 5 sementes cai de 0,021 (B = 1) para 0,0005 (B = 128), e o GD (B = N) é determinista (desvio nulo). O mini-batch junta as duas vantagens: progride depressa por época e varia pouco.


# %% [markdown]
# ## [LUAN] B3. Inicialização
#
# **Tarefa:** θ₀ = 0, aleatória pequena e aleatória grande, as mesmas em todas as variantes; discutir à luz da convexidade. *(§6.3)*


# %%
# B3 · inicialização. Três pontos de partida (zeros, N(0;0,01), N(0;100)). Como J é
# convexa (A5), todas convergem para o mesmo θ*; só muda o caminho.
inicializacoes_B3 = ["zeros", "pequena", "grande"]

variantes_B3 = [
    # (nome, B, η, máx. épocas)
    ("GD",  N_treino, 0.5,   300),
    ("SGD", 1,        0.005, 40),
]

historicos_B3 = {}
linhas_B3 = []

for nome, tamanho_lote, taxa, epocas_maximas in variantes_B3:
    for tipo_init in inicializacoes_B3:
        theta_inicial = inicializar_theta(tipo_init, 5, 0)
        resumo = treinar_e_resumir(
            Xtil_treino=Xtil_train_padro,
            Xtil_validacao=Xtil_valid_padro,
            theta_referencia=theta_ref_padro,
            eta=taxa,
            B=tamanho_lote,
            max_epocas=epocas_maximas,
            theta_inicial=theta_inicial,
            semente=0,
        )
        historicos_B3[(nome, tipo_init)] = resumo["historico_J"]
        linhas_B3.append({
            "Variante": nome,
            "Inicialização": tipo_init,
            "J inicial": resumo["historico_J"][0],
            "Épocas": resumo["epocas"],
            "Motivo da paragem": resumo["motivo_paragem"],
            "J final": resumo["J_final"],
            "‖θ − θ*‖": resumo["distancia_theta_ref"],
        })

tabela_B3 = pd.DataFrame(linhas_B3)
print("Efeito da inicialização (dados padronizados)")
print(tabela_B3.round(4))


# %%
# Trajetórias por inicialização. A inicialização "grande" começa com um J
# enorme, mas desce para o mesmo mínimo das outras.
figura_B3, eixos_B3 = plt.subplots(1, 2, figsize=(14, 5))

for eixo, (nome, tamanho_lote, taxa, epocas_maximas) in zip(eixos_B3, variantes_B3):
    for tipo_init in inicializacoes_B3:
        historico = historicos_B3[(nome, tipo_init)]
        eixo.plot(np.arange(len(historico)), historico, label=f"θ0 = {tipo_init}")
    eixo.set_yscale("log")
    eixo.set_title(f"{nome} (η = {taxa:g})")
    eixo.set_xlabel("época")
    eixo.set_ylabel("J (treino)")
    eixo.legend()
    eixo.grid(True, which="both", alpha=0.3)

figura_B3.suptitle("B3 · Convexidade: inicializações diferentes, mesmo mínimo")
figura_B3.tight_layout()
plt.show()


# %% [markdown]
# **Conclusões da inicialização.**
#
# As três inicializações (zeros, N(0; 0,01) e N(0; 100)) convergem para o mesmo mínimo, como se espera de uma função convexa com mínimo único. No GD, todas chegam a J = 10,28; a inicialização "grande" parte de um J ligeiramente mais alto e precisa de mais épocas (157 contra 127), mas acaba no mesmo sítio. No SGD, ao fim de 40 épocas o ponto de partida já não se nota: as três dão exatamente o mesmo θ final (‖θ − θ*‖ = 0,38). A convexidade garante que a inicialização muda o caminho, não o destino.


# %% [markdown]
# ## [LUAN] B4. Decaimento da taxa de aprendizagem
#
# **Tarefa:** η constante vs pelo menos uma estratégia de decaimento. *(§6.4)*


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
figura_B4, (eixo_B4_total, eixo_B4_zoom) = plt.subplots(1, 2, figsize=(14, 5))

for gamma in decaimentos_B4:
    matriz = historicos_B4[gamma]
    historico_medio = matriz.mean(axis=0)
    eixo_tempo = np.arange(matriz.shape[1])
    for eixo in (eixo_B4_total, eixo_B4_zoom):
        linha = eixo.plot(eixo_tempo, historico_medio, label=f"γ = {gamma:g}")[0]
        eixo.fill_between(
            eixo_tempo,
            matriz.min(axis=0),
            matriz.max(axis=0),
            color=linha.get_color(),
            alpha=0.15,
        )

eixo_B4_total.set_yscale("log")
eixo_B4_total.set_title("Vista completa")
eixo_B4_total.set_xlabel("época")
eixo_B4_total.set_ylabel("J (treino)")
eixo_B4_total.legend()
eixo_B4_total.grid(True, which="both", alpha=0.3)

eixo_B4_zoom.set_ylim(10.15, 11.2)      # zoom no patamar de ruído
eixo_B4_zoom.set_xlim(1, EPOCAS_B4)
eixo_B4_zoom.axhline(10.2788, color="gray", linestyle=":", label="J(θ*) ≈ 10,28")
eixo_B4_zoom.set_title("Zoom no patamar")
eixo_B4_zoom.set_xlabel("época")
eixo_B4_zoom.set_ylabel("J (treino)")
eixo_B4_zoom.legend()
eixo_B4_zoom.grid(True, alpha=0.3)

figura_B4.suptitle("B4 · η constante vs decaimento (SGD, 5 sementes)")
figura_B4.tight_layout()
plt.show()


# %% [markdown]
# **Conclusões do decaimento.**
#
# Com η constante, o SGD estabiliza num patamar ruidoso acima do mínimo (‖θ − θ*‖ = 0,62). O decaimento ηk = η0/(1 + γk) encolhe os passos ao longo do treino e aperta esse patamar: γ = 0,1 baixa a distância para 0,25 e γ = 0,5 para 0,085, aproximando J de J(θ*) ≈ 10,28. A rapidez inicial é igual nos três casos (o η0 é o mesmo); o decaimento melhora a fase final, com menos oscilação, menor variabilidade entre sementes e melhor RMSE de validação (4,74 contra 4,80).


# %% [markdown]
# ## [LUAN] B5. Comparação experimental
#
# **Tarefa:** evolução de J por época, por atualização e por tempo; métricas em treino, validação e teste; 5 sementes com média, desvio-padrão, melhor e pior. *(§7)*


# %%
# B5 · comparação experimental. A partir de B1–B4 escolhe-se uma configuração razoável
# por variante; cada uma corre com 5 sementes e avalia-se em treino, validação e teste
# (o teste só é usado aqui).
theta0_B5 = inicializar_theta("zeros", 5, 0)

configuracoes_B5 = [
    # (nome, B, η, máx. épocas, decaimento)
    ("GD",         N_treino, 0.5,  500, 0.0),
    ("Mini-batch", 32,       0.05, 150, 0.0),
    ("SGD",        1,        0.01,  60, 0.1),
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
# leitura muda com a escala: por época o GD precisa de mais; por atualização o
# GD é o mais eficiente; por tempo pesa o custo de cada atualização.
figura_B5, eixos_B5 = plt.subplots(1, 3, figsize=(16, 5))

for nome, tamanho_lote, taxa, epocas_maximas, gamma in configuracoes_B5:
    resumo = resultados_B5[nome][0]           # semente 0
    historico = np.array(resumo["historico_J"])
    epocas_eixo = np.arange(len(historico))
    atualizacoes_por_epoca = resumo["n_atualizacoes"] / resumo["epocas"]
    tempo_eixo = np.array(resumo["historico_tempo"])

    eixos_B5[0].plot(epocas_eixo, historico, label=nome)
    eixos_B5[1].plot(epocas_eixo * atualizacoes_por_epoca, historico, label=nome)
    eixos_B5[2].plot(tempo_eixo, historico, label=nome)

for eixo, titulo, rotulo_x, escala_x in [
    (eixos_B5[0], "J por época", "época", "linear"),
    (eixos_B5[1], "J por atualização", "nº de atualizações", "log"),
    (eixos_B5[2], "J por tempo", "tempo (s)", "linear"),
]:
    eixo.set_yscale("log")
    eixo.set_xscale(escala_x)
    eixo.set_title(titulo)
    eixo.set_xlabel(rotulo_x)
    eixo.set_ylabel("J (treino)")
    eixo.legend()
    eixo.grid(True, which="both", alpha=0.3)

figura_B5.suptitle("B5 · GD vs mini-batch vs SGD (semente 0): a escala muda a leitura")
figura_B5.tight_layout()
plt.show()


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


# %% [markdown]
# **Conclusões da comparação experimental.**
#
# Com as configurações escolhidas, os três algoritmos chegam praticamente à mesma solução: R² ≈ 0,93 e RMSE de teste ≈ 4,48 MW, próximos da referência θ* (4,48 MW). As distâncias a θ* são pequenas (média de 5 sementes): GD 0,013, SGD 0,16 e mini-batch 0,26.
#
# A leitura da convergência muda com a escala. Por época, o SGD e o mini-batch chegam ao mínimo em poucas épocas, enquanto o GD precisa de mais. Por atualização, o GD é o mais eficiente: converge em 127 passos de gradiente exato, contra centenas de milhar do SGD. Por tempo, o GD é o mais rápido (centésimos de segundo); o SGD, com ~400 mil atualizações, é o mais lento (cerca de 1 s). Como J é registado por época, a descida dentro da primeira época do SGD e do mini-batch não aparece no eixo das atualizações. Entre as 5 sementes, o GD é determinista (desvio nulo) e o SGD e o mini-batch variam pouco (desvio ≤ 0,011 MW no RMSE de teste).


# %% [markdown]
# ## [LUAN] B6. Resultados obrigatórios
#
# **Tarefa:** os 9 itens do §8 (boxplots entre sementes, observado vs previsto no teste, resíduos, tabela-resumo, …). *(§8)*


# %%
# B6 · variabilidade entre sementes (boxplot). A linha a tracejado é o RMSE da referência θ*.
rmse_validacao_por_algoritmo = {}
for nome, tamanho_lote, taxa, epocas_maximas, gamma in configuracoes_B5:
    rmse_validacao_por_algoritmo[nome] = [
        metricas(resumo["theta_final"], Xtil_valid_padro, y_valid_np, theta_ref_padro)["RMSE"]
        for resumo in resultados_B5[nome]
    ]

figura_B6a, eixo_B6a = plt.subplots(figsize=(7.5, 5))
eixo_B6a.boxplot(
    rmse_validacao_por_algoritmo.values(),
    tick_labels=list(rmse_validacao_por_algoritmo.keys()),
)
eixo_B6a.axhline(
    rmse_referencia_validacao,
    color="red",
    linestyle="--",
    label=f"θ* ({rmse_referencia_validacao:.4f} MW)",
)
eixo_B6a.set_title("B6 · Variabilidade do RMSE de validação entre 5 sementes")
eixo_B6a.set_ylabel("RMSE validação (MW)")
eixo_B6a.legend()
eixo_B6a.grid(True, alpha=0.3)
figura_B6a.tight_layout()
plt.show()


# %%
# Observado vs previsto no teste, com o modelo final (o GD convergiu para θ*).
theta_modelo_final = resultados_B5["GD"][0]["theta_final"]
previsoes_teste = Xtil_test_padro @ theta_modelo_final

figura_B6b, eixo_B6b = plt.subplots(figsize=(6.5, 6.5))
eixo_B6b.scatter(y_test_np, previsoes_teste, s=8, alpha=0.3)
limites_pe = [y_test_np.min(), y_test_np.max()]
eixo_B6b.plot(limites_pe, limites_pe, "r-", label="previsão perfeita (ŷ = y)")
eixo_B6b.set_title("B6 · Observado vs previsto (teste)")
eixo_B6b.set_xlabel("PE observado (MW)")
eixo_B6b.set_ylabel("PE previsto (MW)")
eixo_B6b.legend()
eixo_B6b.grid(True, alpha=0.3)
figura_B6b.tight_layout()
plt.show()


# %%
# Análise dos resíduos no teste: resíduo vs previsão e distribuição.
residuos_teste = previsoes_teste - y_test_np

figura_B6c, (eixo_disp, eixo_hist) = plt.subplots(1, 2, figsize=(13, 5))
eixo_disp.scatter(previsoes_teste, residuos_teste, s=8, alpha=0.3)
eixo_disp.axhline(0, color="red")
eixo_disp.set_title("Resíduo vs previsão (teste)")
eixo_disp.set_xlabel("PE previsto (MW)")
eixo_disp.set_ylabel("resíduo (MW)")
eixo_disp.grid(True, alpha=0.3)

eixo_hist.hist(residuos_teste, bins=40)
eixo_hist.axvline(0, color="red")
eixo_hist.set_title("Distribuição dos resíduos (teste)")
eixo_hist.set_xlabel("resíduo (MW)")
eixo_hist.set_ylabel("frequência")
eixo_hist.grid(True, alpha=0.3)

figura_B6c.suptitle(
    f"B6 · Resíduos no teste (média = {residuos_teste.mean():.3f} MW, "
    f"desvio-padrão = {residuos_teste.std():.3f} MW)"
)
figura_B6c.tight_layout()
plt.show()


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
    resumo = resultados_B5[nome][0]
    theta_final = resumo["theta_final"]
    linhas_resumo.append({
        "Configuração": nome,
        "η": taxa,
        "B": tamanho_lote,
        "Épocas": resumo["epocas"],
        "Atualizações": resumo["n_atualizacoes"],
        "Tempo (s)": round(resumo["tempo"], 4),
        "RMSE treino": metricas(theta_final, Xtil_train_padro, y_train_np, theta_ref_padro)["RMSE"],
        "RMSE validação": metricas(theta_final, Xtil_valid_padro, y_valid_np, theta_ref_padro)["RMSE"],
        "RMSE teste": metricas(theta_final, Xtil_test_padro, y_test_np, theta_ref_padro)["RMSE"],
        "R² teste": metricas(theta_final, Xtil_test_padro, y_test_np, theta_ref_padro)["R2"],
        "‖θ − θ*‖": resumo["distancia_theta_ref"],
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


# %% [markdown]
# **Conclusões dos resultados finais.**
#
# O modelo final (o GD, que converge para θ*) prevê a potência com RMSE de teste 4,48 MW e R² 0,93. O gráfico de observado vs previsto mostra os pontos alinhados sobre a reta ŷ = y; os resíduos no teste têm média ≈ 0 (0,006 MW) e desvio-padrão 4,48 MW, com distribuição aproximadamente simétrica e sem padrão evidente em relação à previsão.
#
# A tabela-resumo fecha o trabalho: nos dados padronizados, GD, mini-batch e SGD igualam a referência θ*; nos dados brutos, o GD com a maior taxa estável (η = 1×10⁻⁶) fica muito aquém (RMSE de teste 14,85, R² 0,23), o que confirma o peso da padronização e do condicionamento.


# %% [markdown]
# ---
# # PARTE C — [ARTUR + LUAN]


# %% [markdown]
# ## C1. Integração e validação
#
# **Tarefa:** correr o notebook do início ao fim, num kernel limpo, sem alterações manuais. *(§9)*


# %% [markdown]
# ## C2. Conclusões
#
# *(a escrever)*
