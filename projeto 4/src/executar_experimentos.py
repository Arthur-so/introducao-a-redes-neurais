"""Busca dos hiperparâmetros na validação e avaliação do modelo escolhido no teste.

Uso:  python executar_experimentos.py            (experimento completo)
      python executar_experimentos.py --rapido   (5 épocas, só para testar o código)
"""
import argparse

import numpy as np
import pandas as pd
import torch

import graficos
from config import (CONFIG_INICIAL, DIAS_PREVISTOS, ETAPAS_BUSCA, NUM_EPOCAS, NUM_THREADS,
                    PASTA_TABELAS, SEMENTE)
from dados import (carregar_serie, dados_para_previsao, dados_para_treino, dividir_por_anos,
                   normalizar)
from metricas import mae_por_dia, metricas
from modelo import LSTM, prever, treinar


def treinar_configuracao(config, series, num_epocas):
    """Cria e treina uma LSTM com os hiperparâmetros de `config`."""
    torch.manual_seed(SEMENTE)
    modelo = LSTM(config["camadas"], config["neuronios"])
    historico = treinar(modelo,
                        dados_para_treino(series["treino"], config["janela"]),
                        dados_para_treino(series["validacao"], config["janela"]),
                        config["taxa"], num_epocas)
    return modelo, historico


def prever_em_celsius(modelo, serie, janela, media, desvio):
    """Janelas de entrada, 20 dias reais e 20 dias previstos, de volta para °C."""
    entradas, reais = dados_para_previsao(serie, janela, DIAS_PREVISTOS)
    previstos = prever(modelo, entradas, DIAS_PREVISTOS)
    return [tensor.numpy() * desvio + media for tensor in (entradas, reais, previstos)]


def buscar_hiperparametros(series, media, desvio, num_epocas):
    """Busca em etapas: em cada etapa varia um hiperparâmetro e fica com o valor de menor
    MSE na previsão de 20 dias da validação."""
    config = dict(CONFIG_INICIAL)
    ja_treinados = {}
    linhas, historicos_por_etapa = [], {}
    for hiperparametro, valores in ETAPAS_BUSCA:
        historicos_por_etapa[hiperparametro] = {}
        for valor in valores:
            candidata = {**config, hiperparametro: valor}
            chave = tuple(candidata.values())
            if chave not in ja_treinados:
                print(f"Treinando {candidata}", flush=True)
                modelo, historico = treinar_configuracao(candidata, series, num_epocas)
                _, reais, previstos = prever_em_celsius(modelo, series["validacao"],
                                                        candidata["janela"], media, desvio)
                ja_treinados[chave] = {"modelo": modelo, "historico": historico,
                                       "metricas": metricas(reais, previstos)}
            resultado = ja_treinados[chave]
            historicos_por_etapa[hiperparametro][valor] = resultado["historico"]
            melhor_epoca = min(resultado["historico"], key=lambda linha: linha["custo_validacao"])
            linhas.append({"etapa": hiperparametro, **candidata,
                           "melhor_epoca": melhor_epoca["epoca"],
                           "mae_validacao": resultado["metricas"]["mae"],
                           "mse_validacao": resultado["metricas"]["mse"]})
        config[hiperparametro] = min(
            valores, key=lambda valor: ja_treinados[tuple({**config, hiperparametro: valor}.values())]
            ["metricas"]["mse"])
        print(f"Melhor {hiperparametro}: {config[hiperparametro]}", flush=True)
    escolhido = ja_treinados[tuple(config.values())]
    return config, escolhido["modelo"], escolhido["historico"], linhas, historicos_por_etapa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rapido", action="store_true", help="5 épocas por treino")
    num_epocas = 5 if parser.parse_args().rapido else NUM_EPOCAS
    torch.set_num_threads(NUM_THREADS)

    tabela = carregar_serie()
    series_celsius = dividir_por_anos(tabela)
    series, media, desvio = normalizar(series_celsius)
    graficos.figura_serie(tabela, series_celsius, "serie_temperaturas.png")

    config, modelo, historico, linhas_busca, historicos_por_etapa = buscar_hiperparametros(
        series, media, desvio, num_epocas)

    linhas_metricas = []
    for parte in ["treino", "validacao", "teste"]:
        entradas, reais, previstos = prever_em_celsius(modelo, series[parte], config["janela"],
                                                       media, desvio)
        linhas_metricas.append({"conjunto": parte, **metricas(reais, previstos)})
    erro_por_dia = mae_por_dia(reais, previstos)

    PASTA_TABELAS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(linhas_busca).to_csv(PASTA_TABELAS / "busca_hiperparametros.csv", index=False)
    pd.DataFrame(linhas_metricas).to_csv(PASTA_TABELAS / "metricas_modelo_escolhido.csv",
                                         index=False)
    pd.DataFrame({"dia": np.arange(1, DIAS_PREVISTOS + 1), "mae_teste": erro_por_dia}).to_csv(
        PASTA_TABELAS / "mae_por_dia_teste.csv", index=False)

    graficos.figura_busca(historicos_por_etapa, "busca_hiperparametros.png")
    graficos.figura_treino_validacao(historico, "treino_validacao.png")
    exemplos = np.linspace(0, len(reais) - 1, 4).astype(int)
    graficos.figura_previsoes(entradas, reais, previstos, exemplos, "previsoes_teste.png")
    graficos.figura_mae_por_dia(erro_por_dia, "mae_por_dia.png")
    print("Configuração escolhida:", config)


if __name__ == "__main__":
    main()
