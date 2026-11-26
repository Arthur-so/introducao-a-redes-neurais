"""Treina as topologias de CNN, as variações de parâmetros da melhor topologia e a MLP;
salva os dois melhores modelos (na validação) e a MLP.

Uso:  python executar_experimentos.py            (experimento completo)
      python executar_experimentos.py --rapido   (2 épocas e 5.000 imagens, só para testar o código)
Depois: python avaliar_modelos.py (teste, matrizes de confusão e comparações)
"""
import argparse
import time

import pandas as pd
import torch

import graficos
from config import (MLP_OCULTAS, NUM_EPOCAS, NUM_THREADS, PARAMETROS_PADRAO, PASTA_MODELOS,
                    PASTA_TABELAS, SEMENTE, TOPOLOGIAS, VARIACOES)
from dados import carregar_dados
from modelos import contar_parametros, criar_modelo, treinar


def treinar_configuracao(nome, grupo, config, dados, num_epocas):
    """Cria e treina uma rede; devolve o modelo, o histórico e a linha da tabela de resultados."""
    print(f"Treinando {nome}: {config}", flush=True)
    torch.manual_seed(SEMENTE)
    modelo = criar_modelo(config)
    inicio = time.perf_counter()
    historico = treinar(modelo, dados["treino"], dados["validacao"], num_epocas)
    melhor = max(historico, key=lambda linha: linha["acuracia_validacao"])
    linha = {"modelo": nome, "grupo": grupo, "parametros": contar_parametros(modelo),
             "melhor_epoca": melhor["epoca"], "acuracia_validacao": melhor["acuracia_validacao"],
             "minutos": (time.perf_counter() - inicio) / 60}
    return {"config": config, "modelo": modelo, "historico": historico, "linha": linha}


def acuracia_validacao(resultado):
    return resultado["linha"]["acuracia_validacao"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rapido", action="store_true", help="2 épocas e 5.000 imagens de treino")
    rapido = parser.parse_args().rapido
    num_epocas = 2 if rapido else NUM_EPOCAS
    torch.set_num_threads(NUM_THREADS)

    dados = carregar_dados()
    if rapido:
        dados["treino"] = tuple(tensor[:5000] for tensor in dados["treino"])
    graficos.figura_exemplos(*dados["treino"], "exemplos_cifar10.png")

    resultados = {}
    for nome, topologia in TOPOLOGIAS.items():
        config = {**topologia, **PARAMETROS_PADRAO}
        resultados[nome] = treinar_configuracao(nome, "topologia", config, dados, num_epocas)

    melhor_topologia = max(TOPOLOGIAS, key=lambda nome: acuracia_validacao(resultados[nome]))
    print(f"Melhor topologia: {melhor_topologia}", flush=True)
    for nome_variacao, mudanca in VARIACOES.items():
        nome = f"{melhor_topologia} {nome_variacao}"
        config = {**resultados[melhor_topologia]["config"], **mudanca}
        resultados[nome] = treinar_configuracao(nome, "variação", config, dados, num_epocas)

    top2 = sorted(resultados, key=lambda nome: acuracia_validacao(resultados[nome]), reverse=True)[:2]
    print(f"Dois melhores modelos: {top2}", flush=True)
    resultados["MLP"] = treinar_configuracao("MLP", "mlp", {"ocultas": MLP_OCULTAS}, dados,
                                             num_epocas)

    PASTA_MODELOS.mkdir(parents=True, exist_ok=True)
    for nome in top2 + ["MLP"]:
        torch.save({"config": resultados[nome]["config"],
                    "pesos": resultados[nome]["modelo"].state_dict()},
                   PASTA_MODELOS / f"{nome.replace(' ', '_')}.pt")

    PASTA_TABELAS.mkdir(parents=True, exist_ok=True)
    linhas = [resultado["linha"] for resultado in resultados.values()]
    pd.DataFrame(linhas).to_csv(PASTA_TABELAS / "resultados_validacao.csv", index=False)
    historicos = [{"modelo": nome, **linha} for nome, resultado in resultados.items()
                  for linha in resultado["historico"]]
    pd.DataFrame(historicos).to_csv(PASTA_TABELAS / "historicos.csv", index=False)

    historico = {nome: resultado["historico"] for nome, resultado in resultados.items()}
    graficos.figura_curvas_validacao({nome: historico[nome] for nome in TOPOLOGIAS},
                                     "validacao_topologias.png")
    variacoes = [melhor_topologia] + [f"{melhor_topologia} {nome}" for nome in VARIACOES]
    graficos.figura_curvas_validacao({nome: historico[nome] for nome in variacoes},
                                     "validacao_variacoes.png")
    graficos.figura_treino_validacao({nome: historico[nome] for nome in top2 + ["MLP"]},
                                     "treino_validacao.png")
    graficos.figura_parametros_acuracia(linhas, "parametros_acuracia.png")
    print(pd.DataFrame(linhas).to_string(index=False))


if __name__ == "__main__":
    main()
