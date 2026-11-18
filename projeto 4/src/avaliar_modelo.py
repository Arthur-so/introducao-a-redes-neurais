"""Avaliação do modelo escolhido: métricas em treino, validação e teste e figuras das previsões.

Uso:  python avaliar_modelo.py   (depois de executar_experimentos.py, que salva o modelo)
"""
import numpy as np
import pandas as pd
import torch

import graficos
from config import ANOS_TESTE, CAMINHO_MODELO, DIAS_PREVISTOS, PASTA_TABELAS
from dados import carregar_serie, dividir_por_anos, normalizar
from metricas import mae_por_dia, metricas
from modelo import LSTM, prever_em_celsius


def carregar_modelo():
    """Modelo e hiperparâmetros salvos por executar_experimentos.py."""
    salvo = torch.load(CAMINHO_MODELO)
    modelo = LSTM(salvo["config"]["camadas"], salvo["config"]["neuronios"])
    modelo.load_state_dict(salvo["pesos"])
    return modelo, salvo["config"]


def main():
    tabela = carregar_serie()
    series_celsius = dividir_por_anos(tabela)
    series, media, desvio = normalizar(series_celsius)
    modelo, config = carregar_modelo()

    linhas_metricas = []
    for parte in ["treino", "validacao", "teste"]:
        entradas, reais, previstos = prever_em_celsius(modelo, series[parte], config["janela"],
                                                       media, desvio)
        linhas_metricas.append({"conjunto": parte, **metricas(reais, previstos)})
    erro_por_dia = mae_por_dia(reais, previstos)

    PASTA_TABELAS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(linhas_metricas).to_csv(PASTA_TABELAS / "metricas_modelo_escolhido.csv",
                                         index=False)
    pd.DataFrame({"dia": np.arange(1, DIAS_PREVISTOS + 1), "mae_teste": erro_por_dia}).to_csv(
        PASTA_TABELAS / "mae_por_dia_teste.csv", index=False)

    exemplos = np.linspace(0, len(reais) - 1, 4).astype(int)
    graficos.figura_previsoes(entradas, reais, previstos, exemplos, "previsoes_teste.png")
    graficos.figura_mae_por_dia(erro_por_dia, "mae_por_dia.png")
    datas_teste = tabela["Date"][tabela["Date"].dt.year.isin(ANOS_TESTE)].to_numpy()
    graficos.figura_teste_completo(datas_teste, series_celsius["teste"], previstos, config["janela"],
                                   "teste_completo.png")
    print(pd.DataFrame(linhas_metricas))


if __name__ == "__main__":
    main()
