"""Figuras do projeto: série, curvas de aprendizagem e previsões."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import PASTA_FIGURAS

NOMES_HIPERPARAMETROS = {"taxa": "Taxa de aprendizado", "camadas": "Camadas",
                         "neuronios": "Neurônios por camada", "janela": "Janela (dias)"}
NOMES_CONJUNTOS = {"treino": "Treino", "validacao": "Validação", "teste": "Teste"}


def salvar(figura, nome_arquivo):
    PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)
    figura.savefig(PASTA_FIGURAS / nome_arquivo, dpi=150, bbox_inches="tight")
    plt.close(figura)


def figura_serie(tabela, series, nome_arquivo):
    """Série completa, colorida pela parte (treino, validação, teste)."""
    figura, eixo = plt.subplots(figsize=(12, 3.5))
    inicio = 0
    for nome, serie in series.items():
        datas = tabela["Date"][inicio:inicio + len(serie)]
        eixo.plot(datas, serie, linewidth=0.7, label=NOMES_CONJUNTOS[nome])
        inicio += len(serie)
    eixo.set_ylabel("Temperatura mínima (°C)")
    eixo.grid(alpha=0.3)
    eixo.legend(loc="upper right")
    salvar(figura, nome_arquivo)


def figura_busca(historicos_por_etapa, nome_arquivo):
    """Custo na validação por época de cada valor testado, um painel por etapa da busca.
    historicos_por_etapa[hiperparametro][valor] = lista de dicionários por época."""
    figura, eixos = plt.subplots(1, len(historicos_por_etapa), figsize=(16, 3.8))
    for eixo, (hiperparametro, por_valor) in zip(eixos, historicos_por_etapa.items()):
        for valor, historico in por_valor.items():
            epocas = [linha["epoca"] for linha in historico]
            custos = [linha["custo_validacao"] for linha in historico]
            eixo.plot(epocas, custos, linewidth=1.5, label=str(valor))
        eixo.set_title(NOMES_HIPERPARAMETROS[hiperparametro])
        eixo.set_xlabel("Época")
        eixo.set_ylabel("Custo na validação (MSE)")
        eixo.set_ylim(top=1.0)
        eixo.grid(alpha=0.3)
        eixo.legend()
    salvar(figura, nome_arquivo)


def figura_treino_validacao(historico, nome_arquivo):
    """Curva de aprendizagem do modelo escolhido."""
    figura, eixo = plt.subplots(figsize=(7, 4))
    epocas = [linha["epoca"] for linha in historico]
    eixo.plot(epocas, [linha["custo_treino"] for linha in historico], linewidth=2, label="Treino")
    eixo.plot(epocas, [linha["custo_validacao"] for linha in historico], linewidth=2,
              label="Validação")
    eixo.set_xlabel("Época")
    eixo.set_ylabel("Custo (MSE)")
    eixo.set_ylim(top=1.0)
    eixo.grid(alpha=0.3)
    eixo.legend()
    salvar(figura, nome_arquivo)


def figura_previsoes(entradas, reais, previstos, indices, nome_arquivo):
    """Exemplos do teste: janela de entrada, 20 dias reais e 20 dias previstos."""
    figura, eixos = plt.subplots(len(indices), 1, figsize=(10, 2.6 * len(indices)), sharex=True)
    tamanho_janela = entradas.shape[1]
    dias_entrada = np.arange(-tamanho_janela + 1, 1)
    dias_futuros = np.arange(1, reais.shape[1] + 1)
    for eixo, indice in zip(eixos, indices):
        eixo.plot(dias_entrada, entradas[indice], color="gray", linewidth=1.5,
                  label=f"Entrada ({tamanho_janela} dias reais)")
        eixo.plot(dias_futuros, reais[indice], "o-", color="black", markersize=3, linewidth=1.5,
                  label=f"Real ({len(dias_futuros)} dias)")
        eixo.plot(dias_futuros, previstos[indice], "o--", color="red", markersize=3, linewidth=1.5,
                  label=f"Previsto ({len(dias_futuros)} dias)")
        eixo.axvline(0.5, color="gray", linestyle="--", linewidth=0.8)
        eixo.set_ylabel("Temp. (°C)")
        eixo.grid(alpha=0.3)
    eixos[0].legend(loc="upper left", ncol=3)
    eixos[-1].set_xlabel("Dia (0 = último dia da janela de entrada)")
    salvar(figura, nome_arquivo)


def figura_mae_por_dia(mae_por_dia, nome_arquivo):
    """MAE no teste para cada dia do horizonte de previsão."""
    dias = np.arange(1, len(mae_por_dia) + 1)
    figura, eixo = plt.subplots(figsize=(7, 3.8))
    eixo.plot(dias, mae_por_dia, "o-", linewidth=2)
    eixo.set_xlabel("Dia previsto (t + k)")
    eixo.set_ylabel("MAE no teste (°C)")
    eixo.set_xticks(dias)
    eixo.grid(alpha=0.3)
    salvar(figura, nome_arquivo)



def desenhar_real_e_previsto(eixo, datas, serie_real, datas_previstas, previstos, rotulo, cor):
    eixo.plot(datas, serie_real, color="black", linewidth=0.8, label="Real")
    eixo.plot(datas_previstas, previstos, color=cor, linewidth=1.5, label=rotulo)
    eixo.set_ylabel("Temperatura mínima (°C)")
    eixo.grid(alpha=0.3)
    eixo.legend(loc="upper right")


def figura_teste_completo(datas, serie_real, previstos, janela, nome_arquivo):
    """Série real do teste inteiro com as previsões feitas 1 dia antes e 20 dias antes de cada data.
    O exemplo i prevê os dias janela+i, ..., janela+i+19 da série de teste."""
    dias_previstos = previstos.shape[1]
    figura, (eixo_1_dia, eixo_20_dias) = plt.subplots(2, 1, figsize=(12, 6), sharex=True,
                                                      sharey=True)
    desenhar_real_e_previsto(eixo_1_dia, datas, serie_real,
                             datas[janela:janela + len(previstos)], previstos[:, 0],
                             "Previsto 1 dia antes", "tab:blue")
    desenhar_real_e_previsto(eixo_20_dias, datas, serie_real,
                             datas[janela + dias_previstos - 1:], previstos[:, -1],
                             f"Previsto {dias_previstos} dias antes", "tab:red")
    salvar(figura, nome_arquivo)
