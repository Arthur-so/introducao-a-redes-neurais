"""Configuração única do projeto: caminhos, dados e hiperparâmetros."""
from pathlib import Path

PASTA_PROJETO = Path(__file__).resolve().parent.parent
PASTA_DADOS = PASTA_PROJETO / "data"
PASTA_FIGURAS = PASTA_PROJETO / "results" / "figures"
PASTA_TABELAS = PASTA_PROJETO / "results" / "tables"
CAMINHO_MODELO = PASTA_PROJETO / "results" / "modelo" / "lstm_escolhida.pt"

URL_DADOS = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv"

SEMENTE = 0

# Com todos os 12 núcleos o treino ficou mais lento (threads disputando); 4 foi o mais rápido.
NUM_THREADS = 4

# Divisão temporal da série (1981 a 1990), sem embaralhar.
ANOS_TREINO = range(1981, 1987)
ANOS_VALIDACAO = range(1987, 1989)
ANOS_TESTE = range(1989, 1991)

DIAS_PREVISTOS = 20
NUM_EPOCAS = 300

# Ponto de partida da busca: a rede do exemplo de aula (2 camadas LSTM de 51 neurônios).
CONFIG_INICIAL = {"taxa": 1e-3, "camadas": 2, "neuronios": 51, "janela": 60}

# Busca em etapas: cada etapa varia um hiperparâmetro e mantém o melhor das etapas anteriores.
ETAPAS_BUSCA = [
    ("taxa", [1e-2, 1e-3, 1e-4]),
    ("camadas", [1, 2]),
    ("neuronios", [25, 51, 100]),
    ("janela", [30, 60, 90]),
]
