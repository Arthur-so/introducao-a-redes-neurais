"""Redes CNN e MLP, treinamento e previsão."""
import copy

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import TAMANHO_LOTE, TAXA_APRENDIZADO


def camadas_densas(tamanho_entrada, ocultas):
    """Camadas ocultas com ReLU seguidas da camada de saída com as 10 classes."""
    camadas = []
    for neuronios in ocultas:
        camadas += [nn.Linear(tamanho_entrada, neuronios), nn.ReLU()]
        tamanho_entrada = neuronios
    camadas.append(nn.Linear(tamanho_entrada, 10))
    return nn.Sequential(*camadas)


class CNN(nn.Module):
    def __init__(self, convolucoes, densas, kernel, pooling, padding):
        super().__init__()
        camadas = []
        canais = 3
        for filtros in convolucoes:
            camadas += [nn.Conv2d(canais, filtros, kernel, padding=kernel // 2 if padding else 0),
                        nn.ReLU(),
                        nn.MaxPool2d(2) if pooling == "max" else nn.AvgPool2d(2)]
            canais = filtros
        self.convolucoes = nn.Sequential(*camadas)
        # Tamanho do vetor achatado na saída das convoluções, medido com uma imagem de zeros.
        tamanho_achatado = self.convolucoes(torch.zeros(1, 3, 32, 32)).numel()
        self.densas = camadas_densas(tamanho_achatado, densas)

    def forward(self, imagens):
        return self.densas(self.convolucoes(imagens).flatten(1))


class MLP(nn.Module):
    def __init__(self, ocultas):
        super().__init__()
        self.densas = camadas_densas(3 * 32 * 32, ocultas)

    def forward(self, imagens):
        return self.densas(imagens.flatten(1))


def criar_modelo(config):
    return MLP(**config) if "ocultas" in config else CNN(**config)


def contar_parametros(modelo):
    return sum(parametro.numel() for parametro in modelo.parameters())


def saidas(modelo, imagens):
    """Saídas da rede (antes do softmax), calculadas em partes para economizar memória."""
    modelo.eval()
    with torch.no_grad():
        return torch.cat([modelo(parte) for parte in imagens.split(1000)])


def prever(modelo, imagens):
    """Classe prevista para cada imagem."""
    return saidas(modelo, imagens).argmax(dim=1)


def treinar(modelo, dados_treino, dados_validacao, num_epocas):
    """Treina com Adam e devolve o histórico por época; o modelo fica com os pesos da época
    de maior acurácia na validação."""
    lotes = DataLoader(TensorDataset(*dados_treino), batch_size=TAMANHO_LOTE, shuffle=True)
    imagens_validacao, rotulos_validacao = dados_validacao
    otimizador = torch.optim.Adam(modelo.parameters(), lr=TAXA_APRENDIZADO)
    historico = []
    melhor_acuracia, melhores_pesos = 0.0, None
    for epoca in range(1, num_epocas + 1):
        modelo.train()
        soma_perdas, acertos = 0.0, 0
        for imagens, rotulos in lotes:
            otimizador.zero_grad()
            saida = modelo(imagens)
            perda = nn.functional.cross_entropy(saida, rotulos)
            perda.backward()
            otimizador.step()
            soma_perdas += perda.item() * len(rotulos)
            acertos += (saida.argmax(dim=1) == rotulos).sum().item()

        saida_validacao = saidas(modelo, imagens_validacao)
        acuracia_validacao = (saida_validacao.argmax(dim=1) == rotulos_validacao).float().mean().item()
        historico.append({
            "epoca": epoca,
            "perda_treino": soma_perdas / len(dados_treino[1]),
            "acuracia_treino": acertos / len(dados_treino[1]),
            "perda_validacao": nn.functional.cross_entropy(saida_validacao, rotulos_validacao).item(),
            "acuracia_validacao": acuracia_validacao,
        })
        print(f"  época {epoca}: acurácia na validação {acuracia_validacao:.4f}", flush=True)
        if acuracia_validacao > melhor_acuracia:
            melhor_acuracia = acuracia_validacao
            melhores_pesos = copy.deepcopy(modelo.state_dict())

    modelo.load_state_dict(melhores_pesos)
    return historico
