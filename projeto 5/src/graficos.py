"""Figuras do projeto: exemplos do dataset, curvas de aprendizagem e comparações entre modelos."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import NOMES_CLASSES, PASTA_FIGURAS


def salvar(figura, nome_arquivo):
    PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)
    figura.savefig(PASTA_FIGURAS / nome_arquivo, dpi=150, bbox_inches="tight")
    plt.close(figura)


def figura_exemplos(imagens, rotulos, nome_arquivo, por_classe=5):
    """Algumas imagens de treino de cada classe, uma classe por coluna."""
    figura, eixos = plt.subplots(por_classe, 10, figsize=(12, 1.3 * por_classe))
    for classe in range(10):
        indices = np.where(rotulos.numpy() == classe)[0][:por_classe]
        for linha, indice in enumerate(indices):
            eixos[linha, classe].imshow(imagens[indice].permute(1, 2, 0).numpy())
            eixos[linha, classe].axis("off")
        eixos[0, classe].set_title(NOMES_CLASSES[classe], fontsize=9)
    salvar(figura, nome_arquivo)


def figura_curvas_validacao(historicos, nome_arquivo):
    """Acurácia na validação por época de cada modelo."""
    figura, eixo = plt.subplots(figsize=(8, 4.5))
    for nome, historico in historicos.items():
        epocas = [linha["epoca"] for linha in historico]
        eixo.plot(epocas, [linha["acuracia_validacao"] for linha in historico], linewidth=1.5,
                  label=nome)
    eixo.set_xlabel("Época")
    eixo.set_ylabel("Acurácia na validação")
    eixo.grid(alpha=0.3)
    eixo.legend()
    salvar(figura, nome_arquivo)


def figura_treino_validacao(historicos, nome_arquivo):
    """Acurácia no treino e na validação, um painel por modelo; a linha tracejada marca a
    época escolhida (maior acurácia na validação)."""
    figura, eixos = plt.subplots(1, len(historicos), figsize=(5 * len(historicos), 3.8),
                                 sharey=True)
    for eixo, (nome, historico) in zip(eixos, historicos.items()):
        epocas = [linha["epoca"] for linha in historico]
        validacao = [linha["acuracia_validacao"] for linha in historico]
        eixo.plot(epocas, [linha["acuracia_treino"] for linha in historico], linewidth=2,
                  label="Treino")
        eixo.plot(epocas, validacao, linewidth=2, label="Validação")
        eixo.axvline(epocas[int(np.argmax(validacao))], color="gray", linestyle="--", linewidth=1)
        eixo.set_title(nome)
        eixo.set_xlabel("Época")
        eixo.grid(alpha=0.3)
    eixos[0].set_ylabel("Acurácia")
    eixos[0].legend()
    salvar(figura, nome_arquivo)


def figura_parametros_acuracia(linhas, nome_arquivo):
    """Número de parâmetros (escala log) contra a acurácia na validação de cada modelo."""
    cores = {"topologia": "tab:blue", "variação": "tab:green", "mlp": "tab:red"}
    figura, eixo = plt.subplots(figsize=(10, 4.5))
    for grupo, cor in cores.items():
        do_grupo = [linha for linha in linhas if linha["grupo"] == grupo]
        eixo.scatter([linha["parametros"] for linha in do_grupo],
                     [linha["acuracia_validacao"] for linha in do_grupo], color=cor, s=40,
                     label=grupo.capitalize() if grupo != "mlp" else "MLP")
        # Rótulos das variações abaixo do ponto, para não cobrir os pontos vizinhos.
        deslocamento = (5, -11) if grupo == "variação" else (5, 4)
        for linha in do_grupo:
            eixo.annotate(linha["modelo"], (linha["parametros"], linha["acuracia_validacao"]),
                          textcoords="offset points", xytext=deslocamento, fontsize=8)
    eixo.set_xscale("log")
    eixo.margins(x=0.15)
    eixo.set_xlabel("Número de parâmetros (escala log)")
    eixo.set_ylabel("Acurácia na validação")
    eixo.grid(alpha=0.3)
    eixo.legend(loc="lower left")
    salvar(figura, nome_arquivo)


def figura_matrizes_confusao(matrizes, nome_arquivo):
    """Matrizes de confusão no teste lado a lado (linha = classe real, coluna = prevista)."""
    figura, eixos = plt.subplots(1, len(matrizes), figsize=(7.5 * len(matrizes), 6.5))
    for eixo, (nome, matriz) in zip(eixos, matrizes.items()):
        eixo.imshow(matriz, cmap="Blues")
        for real in range(10):
            for previsto in range(10):
                valor = matriz[real, previsto]
                eixo.text(previsto, real, valor, ha="center", va="center", fontsize=8,
                          color="white" if valor > matriz.max() / 2 else "black")
        eixo.set_xticks(range(10), NOMES_CLASSES, rotation=45, ha="right")
        eixo.set_yticks(range(10), NOMES_CLASSES)
        eixo.set_xlabel("Classe prevista")
        eixo.set_ylabel("Classe real")
        eixo.set_title(nome)
    salvar(figura, nome_arquivo)


def figura_acuracia_por_classe(por_classe, nome_arquivo):
    """Acurácia no teste de cada classe, com uma barra por modelo."""
    figura, eixo = plt.subplots(figsize=(10, 4))
    largura = 0.8 / len(por_classe)
    posicoes = np.arange(10)
    for indice, (nome, valores) in enumerate(por_classe.items()):
        eixo.bar(posicoes + indice * largura, valores, largura, label=nome)
    eixo.set_xticks(posicoes + largura * (len(por_classe) - 1) / 2, NOMES_CLASSES)
    eixo.set_ylabel("Acurácia no teste")
    eixo.set_ylim(0, 1)
    eixo.grid(alpha=0.3, axis="y")
    eixo.legend()
    salvar(figura, nome_arquivo)
