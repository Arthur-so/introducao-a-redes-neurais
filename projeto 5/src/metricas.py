"""Métricas de classificação sobre os rótulos reais e previstos."""
import numpy as np


def acuracia(reais, previstos):
    return np.mean(reais == previstos)


def matriz_confusao(reais, previstos, num_classes=10):
    """Linha = classe real, coluna = classe prevista, valor = número de imagens."""
    matriz = np.zeros((num_classes, num_classes), dtype=int)
    for real, previsto in zip(reais, previstos):
        matriz[real, previsto] += 1
    return matriz


def acuracia_por_classe(matriz):
    """Fração das imagens de cada classe real que foi classificada corretamente."""
    return np.diag(matriz) / matriz.sum(axis=1)


def divergencias(reais, previstos_a, previstos_b):
    """Quantas imagens os dois modelos acertam, só um acerta ou os dois erram."""
    acerta_a, acerta_b = previstos_a == reais, previstos_b == reais
    return {
        "ambos acertam": int(np.sum(acerta_a & acerta_b)),
        "só o 1º acerta": int(np.sum(acerta_a & ~acerta_b)),
        "só o 2º acerta": int(np.sum(~acerta_a & acerta_b)),
        "ambos erram": int(np.sum(~acerta_a & ~acerta_b)),
    }
