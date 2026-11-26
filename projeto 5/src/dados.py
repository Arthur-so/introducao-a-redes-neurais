"""Download e leitura do CIFAR-10, com divisão em treino, validação e teste."""
import pickle
import tarfile
import urllib.request

import numpy as np
import torch

from config import PASTA_DADOS, SEMENTE, TAMANHO_VALIDACAO, URL_DADOS

PASTA_LOTES = PASTA_DADOS / "cifar-10-batches-py"


def baixar_e_extrair():
    """Baixa e extrai o CIFAR-10 na pasta de dados, se ainda não estiver lá."""
    if PASTA_LOTES.exists():
        return
    PASTA_DADOS.mkdir(parents=True, exist_ok=True)
    caminho = PASTA_DADOS / "cifar-10-python.tar.gz"
    urllib.request.urlretrieve(URL_DADOS, caminho)
    with tarfile.open(caminho) as arquivo:
        arquivo.extractall(PASTA_DADOS)


def ler_lote(nome_arquivo):
    """Imagens no formato (N, 3, 32, 32) com pixels em [0, 1] e rótulos de 0 a 9."""
    with open(PASTA_LOTES / nome_arquivo, "rb") as arquivo:
        lote = pickle.load(arquivo, encoding="bytes")
    imagens = lote[b"data"].reshape(-1, 3, 32, 32) / 255.0
    return torch.tensor(imagens, dtype=torch.float32), torch.tensor(lote[b"labels"])


def carregar_dados():
    """Dicionário com (imagens, rótulos) de treino, validação e teste."""
    baixar_e_extrair()
    lotes = [ler_lote(f"data_batch_{numero}") for numero in range(1, 6)]
    imagens = torch.cat([imagens for imagens, _ in lotes])
    rotulos = torch.cat([rotulos for _, rotulos in lotes])
    ordem = np.random.default_rng(SEMENTE).permutation(len(imagens))
    validacao, treino = ordem[:TAMANHO_VALIDACAO], ordem[TAMANHO_VALIDACAO:]
    return {
        "treino": (imagens[treino], rotulos[treino]),
        "validacao": (imagens[validacao], rotulos[validacao]),
        "teste": ler_lote("test_batch"),
    }
