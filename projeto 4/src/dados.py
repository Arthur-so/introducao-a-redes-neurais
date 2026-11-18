"""Download da série de temperaturas mínimas diárias de Melbourne, divisão e janelas."""
import urllib.request

import numpy as np
import pandas as pd
import torch

from config import ANOS_TESTE, ANOS_TREINO, ANOS_VALIDACAO, PASTA_DADOS, URL_DADOS


def baixar_csv():
    """Baixa o CSV para a pasta de dados, se ainda não estiver lá."""
    caminho = PASTA_DADOS / "daily-min-temperatures.csv"
    if not caminho.exists():
        PASTA_DADOS.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL_DADOS, caminho)
    return caminho


def carregar_serie():
    """Tabela com as colunas Date (data) e Temp (temperatura mínima em °C)."""
    return pd.read_csv(baixar_csv(), parse_dates=["Date"])


def dividir_por_anos(tabela):
    """Temperaturas de treino, validação e teste, na ordem do tempo."""
    anos = tabela["Date"].dt.year
    return {
        "treino": tabela["Temp"][anos.isin(ANOS_TREINO)].to_numpy(),
        "validacao": tabela["Temp"][anos.isin(ANOS_VALIDACAO)].to_numpy(),
        "teste": tabela["Temp"][anos.isin(ANOS_TESTE)].to_numpy(),
    }


def normalizar(series):
    """Padroniza as três partes com a média e o desvio padrão do treino."""
    media, desvio = series["treino"].mean(), series["treino"].std()
    normalizadas = {nome: (serie - media) / desvio for nome, serie in series.items()}
    return normalizadas, media, desvio


def janelas_deslizantes(serie, tamanho):
    """Todos os trechos consecutivos de `tamanho` dias, um por linha."""
    trechos = [serie[inicio:inicio + tamanho] for inicio in range(len(serie) - tamanho + 1)]
    return torch.tensor(np.array(trechos), dtype=torch.float32)


def dados_para_treino(serie, janela):
    """Entrada x(1..janela) e alvo x(2..janela+1): em cada instante a rede prevê o dia seguinte."""
    trechos = janelas_deslizantes(serie, janela + 1)
    return trechos[:, :-1], trechos[:, 1:]


def dados_para_previsao(serie, janela, dias_previstos):
    """Entrada com `janela` dias e alvo com os `dias_previstos` dias que vêm logo depois."""
    trechos = janelas_deslizantes(serie, janela + dias_previstos)
    return trechos[:, :janela], trechos[:, janela:]
