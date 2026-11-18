"""Rede LSTM no formato do exemplo de aula: células LSTM percorridas passo a passo."""
import copy

import torch
from torch import nn

from config import DIAS_PREVISTOS, NUM_EPOCAS
from dados import dados_para_previsao


class LSTM(nn.Module):
    def __init__(self, camadas, neuronios):
        super().__init__()
        self.neuronios = neuronios
        tamanhos_entrada = [1] + [neuronios] * (camadas - 1)
        self.celulas = nn.ModuleList([nn.LSTMCell(tamanho, neuronios) for tamanho in tamanhos_entrada])
        self.linear = nn.Linear(neuronios, 1)

    def passo(self, entrada, estados):
        """Avança um instante de tempo em todas as camadas e devolve a previsão do próximo valor."""
        for indice, celula in enumerate(self.celulas):
            a_t, c_t = celula(entrada, estados[indice])
            estados[indice] = (a_t, c_t)
            entrada = a_t
        return self.linear(entrada)

    def forward(self, serie, futuro=0):
        """Uma previsão por instante da série; depois, `futuro` passos realimentando a própria saída."""
        zeros = torch.zeros(serie.size(0), self.neuronios)
        estados = [(zeros, zeros) for _ in self.celulas]
        saidas = []
        for valor in serie.split(1, dim=1):
            saida = self.passo(valor, estados)
            saidas.append(saida)
        for _ in range(futuro):
            saida = self.passo(saida, estados)
            saidas.append(saida)
        return torch.cat(saidas, dim=1)


def prever(modelo, entradas, dias_previstos):
    """Os próximos `dias_previstos` valores depois de cada janela de entrada."""
    modelo.eval()
    with torch.no_grad():
        saidas = modelo(entradas, futuro=dias_previstos - 1)
    return saidas[:, -dias_previstos:]


def prever_em_celsius(modelo, serie, janela, media, desvio):
    """Janelas de entrada, 20 dias reais e 20 dias previstos, de volta para °C."""
    entradas, reais = dados_para_previsao(serie, janela, DIAS_PREVISTOS)
    previstos = prever(modelo, entradas, DIAS_PREVISTOS)
    return [tensor.numpy() * desvio + media for tensor in (entradas, reais, previstos)]


def custo(modelo, entradas, alvos):
    """Erro quadrático médio da previsão do dia seguinte em todos os instantes."""
    modelo.eval()
    with torch.no_grad():
        return nn.functional.mse_loss(modelo(entradas), alvos).item()


def treinar(modelo, dados_treino, dados_validacao, taxa, num_epocas=NUM_EPOCAS):
    """Treina com Adam usando todas as janelas de uma vez (como no exemplo de aula) e devolve
    o histórico de custos; o modelo fica com os pesos da época de menor custo na validação."""
    entradas, alvos = dados_treino
    otimizador = torch.optim.Adam(modelo.parameters(), lr=taxa, amsgrad=True)
    historico = []
    melhor_custo, melhores_pesos = float("inf"), None
    for epoca in range(1, num_epocas + 1):
        modelo.train()
        otimizador.zero_grad()
        perda = nn.functional.mse_loss(modelo(entradas), alvos)
        perda.backward()
        otimizador.step()

        custo_validacao = custo(modelo, *dados_validacao)
        historico.append({"epoca": epoca, "custo_treino": perda.item(),
                          "custo_validacao": custo_validacao})
        if custo_validacao < melhor_custo:
            melhor_custo = custo_validacao
            melhores_pesos = copy.deepcopy(modelo.state_dict())

    modelo.load_state_dict(melhores_pesos)
    return historico
