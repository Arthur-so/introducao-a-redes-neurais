"""Configuração única do projeto: caminhos, dados, topologias e hiperparâmetros."""
from pathlib import Path

PASTA_PROJETO = Path(__file__).resolve().parent.parent
PASTA_DADOS = PASTA_PROJETO / "data"
PASTA_FIGURAS = PASTA_PROJETO / "results" / "figures"
PASTA_TABELAS = PASTA_PROJETO / "results" / "tables"
PASTA_MODELOS = PASTA_PROJETO / "results" / "modelos"

URL_DADOS = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"

SEMENTE = 0

# Testado com 4, 6, 8 e 12 threads: 4 foi o mais rápido.
NUM_THREADS = 4

# Os 50.000 exemplos de treino do CIFAR-10 são divididos em treino e validação.
TAMANHO_VALIDACAO = 5_000

NOMES_CLASSES = ["Avião", "Automóvel", "Pássaro", "Gato", "Cervo",
                 "Cachorro", "Sapo", "Cavalo", "Navio", "Caminhão"]

NUM_EPOCAS = 30
TAMANHO_LOTE = 128
TAXA_APRENDIZADO = 1e-3

# Da rede mínima à mais complexa: cada topologia acrescenta uma coisa à anterior.
# "convolucoes": filtros de cada bloco conv -> ReLU -> pooling; "densas": camadas ocultas.
TOPOLOGIAS = {
    "T1": {"convolucoes": [16], "densas": []},
    "T2": {"convolucoes": [32], "densas": []},
    "T3": {"convolucoes": [32, 64], "densas": []},
    "T4": {"convolucoes": [32, 64, 128], "densas": []},
    "T5": {"convolucoes": [32, 64, 128], "densas": [128]},
    "T6": {"convolucoes": [32, 64, 128], "densas": [128, 64]},
    "T7": {"convolucoes": [64, 128, 256], "densas": [128, 64]},
}

PARAMETROS_PADRAO = {"kernel": 3, "pooling": "max", "padding": True}

# Aplicadas uma de cada vez à melhor topologia.
VARIACOES = {
    "kernel 5x5": {"kernel": 5},
    "average pooling": {"pooling": "media"},
    "sem padding": {"padding": False},
}

MLP_OCULTAS = [512, 256]
