"""Avaliação no teste dos dois melhores modelos e da MLP: acurácia, matrizes de confusão,
acurácia por classe e diferença entre os dois melhores.

Uso:  python avaliar_modelos.py   (depois de executar_experimentos.py, que salva os modelos)
"""
import pandas as pd
import torch

import graficos
from config import NOMES_CLASSES, PASTA_MODELOS, PASTA_TABELAS
from dados import carregar_dados
from metricas import acuracia, acuracia_por_classe, divergencias, matriz_confusao
from modelos import contar_parametros, criar_modelo, prever


def carregar_modelo(nome):
    salvo = torch.load(PASTA_MODELOS / f"{nome.replace(' ', '_')}.pt")
    modelo = criar_modelo(salvo["config"])
    modelo.load_state_dict(salvo["pesos"])
    return modelo


def main():
    validacao = pd.read_csv(PASTA_TABELAS / "resultados_validacao.csv")
    cnns = validacao[validacao["grupo"] != "mlp"].sort_values("acuracia_validacao", ascending=False)
    top2 = list(cnns["modelo"][:2])

    imagens, rotulos = carregar_dados()["teste"]
    rotulos = rotulos.numpy()
    previstos, linhas = {}, []
    for nome in top2 + ["MLP"]:
        modelo = carregar_modelo(nome)
        previstos[nome] = prever(modelo, imagens).numpy()
        linhas.append({"modelo": nome, "parametros": contar_parametros(modelo),
                       "acuracia_validacao": validacao.set_index("modelo").loc[nome, "acuracia_validacao"],
                       "acuracia_teste": acuracia(rotulos, previstos[nome])})

    matrizes = {nome: matriz_confusao(rotulos, previstos[nome]) for nome in top2}
    por_classe = {nome: acuracia_por_classe(matriz) for nome, matriz in matrizes.items()}

    for nome, matriz in matrizes.items():
        pd.DataFrame(matriz, index=NOMES_CLASSES, columns=NOMES_CLASSES).to_csv(
            PASTA_TABELAS / f"matriz_confusao_{nome.replace(' ', '_')}.csv")
    pd.DataFrame(linhas).to_csv(PASTA_TABELAS / "comparacao_teste.csv", index=False)
    pd.DataFrame(por_classe, index=NOMES_CLASSES).to_csv(PASTA_TABELAS / "acuracia_por_classe_top2.csv")
    diferenca = divergencias(rotulos, previstos[top2[0]], previstos[top2[1]])
    pd.DataFrame([diferenca]).to_csv(PASTA_TABELAS / "divergencias_top2.csv", index=False)

    graficos.figura_matrizes_confusao(matrizes, "matrizes_confusao.png")
    graficos.figura_acuracia_por_classe(por_classe, "acuracia_por_classe.png")
    print(pd.DataFrame(linhas).to_string(index=False))
    print(f"Diferença entre {top2[0]} (1º) e {top2[1]} (2º):", diferenca)


if __name__ == "__main__":
    main()
