# MMIA - Métodos Matemáticos em Inteligência Artificial

<p align="center">
  <img src="documents/logo/ISEL.png" alt="Logótipo do ISEL" width="100%">
</p>

---

**Instituição:** [Instituto Politécnico de Lisboa](https://www.ipl.pt/)  
**Escola:** [ISEL - Instituto Superior de Engenharia de Lisboa](https://www.isel.pt/)  
**Repositório:** [MMIA-projeto-1](https://github.com/Ninjaok/MMIA-projeto-1)  
**Curso:** [Mestrado em Matemática Aplicada para a Indústria](https://www.isel.pt/curso/mestrado/mestrado-em-matematica-aplicada-para-industria)  
**Unidade Curricular:** [MMIA - Métodos Matemáticos em Inteligência Artificial](https://www.isel.pt/mmai/metodos-matematicos-em-inteligencia-artificial)  
**Semestre:** 2026/2027 - 1.º ano, 1.º semestre

## Índice

- [Elementos da Equipa](#elementos-da-equipa)
- [Palavras-Chave](#palavras-chave)
- [Descrição](#descrição)
- [Como Executar o Projeto](#como-executar-o-projeto)
- [Motivação](#motivação)
- [Pesquisa](#pesquisa)
- [Enquadramento das Unidades Curriculares](#enquadramento-das-unidades-curriculares)
- [Solução](#solução)
- [Plano de Trabalho](#plano-de-trabalho)
- [Conclusão](#conclusão)

## Elementos da Equipa

- [Luan Ribeiro](https://github.com/Ninjaok) - 54993
- [Artur Albuquerque](https://github.com/Artur-Albuquerque) - 55793

## Palavras-Chave

## Descrição

## Como Executar o Projeto

O projeto corre localmente, sem Google Colab nem Jupyter. Todo o código, com as anotações e conclusões do trabalho em comentários, está em [`projeto_gd_ccpp.py`](projeto_gd_ccpp.py).

**Requisitos:** Python 3.9 ou superior, com `numpy`, `pandas` e `matplotlib` (ver [`requirements.txt`](requirements.txt)).

```bash
git clone https://github.com/Ninjaok/MMIA-projeto-1.git
cd MMIA-projeto-1

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python projeto_gd_ccpp.py
```

Os gráficos abrem em janelas, um de cada vez: fecha cada janela para o script continuar. No VS Code ou no Spyder, o ficheiro também pode ser executado célula a célula (`# %%`), como um notebook.

| | |
|---|---|
| **Tempo de execução** | cerca de 45 s (sem contar com as janelas dos gráficos) |
| **Divisão treino/validação/teste** | 70 / 15 / 15 %, semente `42` |
| **Sementes das experiências aleatórias** | `[0, 1, 2, 3, 4]` |

### Estrutura do repositório

```
MMIA-projeto-1/
├── projeto_gd_ccpp.py          ← código e anotações do trabalho (GD, SGD e mini-batch)
├── requirements.txt            ← dependências
├── data/
│   ├── Folds5x2_pp.csv         ← dataset CCPP (9568 observações), lido pelo script
│   ├── README-UCI.txt          ← descrição original do dataset (UCI)
│   └── exports/                ← tabelas exportadas da análise exploratória
└── documents/
    ├── enunciado-trabalho-computacional.pdf  ← enunciado do trabalho
    └── logo/ISEL.png
```

**Dados:** P. Tüfekci e H. Kaya, *Combined Cycle Power Plant*, UCI Machine Learning Repository, 2014. DOI: [10.24432/C5002N](https://doi.org/10.24432/C5002N).

## Motivação

## Pesquisa

## Enquadramento das Unidades Curriculares

## Solução

## Plano de Trabalho

## Conclusão
