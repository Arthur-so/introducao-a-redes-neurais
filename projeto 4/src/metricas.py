"""Métricas de regressão sobre as previsões, em °C."""
import numpy as np


def metricas(reais, previstos):
    """MAE, MSE, RMSE e R² considerando todos os dias previstos de todas as janelas."""
    erros = previstos - reais
    mse = np.mean(erros ** 2)
    return {
        "mae": np.mean(np.abs(erros)),
        "mse": mse,
        "rmse": np.sqrt(mse),
        "r2": 1 - np.sum(erros ** 2) / np.sum((reais - reais.mean()) ** 2),
    }


def mae_por_dia(reais, previstos):
    """MAE de cada dia do horizonte (1º dia previsto, 2º dia, ...)."""
    return np.mean(np.abs(previstos - reais), axis=0)
