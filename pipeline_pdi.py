"""
Trabalho Prático – Processamento Digital de Imagens
ECOI24 – Computação Gráfica e Processamento Digital de Imagens (UNIFEI)

Pipeline de classificação de imagens de folhas (base Flavia):
    base de dados → ruído → filtragem → segmentação → descritores → classificação → gráfico de acurácia
    + classificação de uma imagem nova (seção 4) + análise do impacto do ruído e da filtragem (seção 5)
    + análise complementar de robustez (20 divisões treino/teste; folhas giradas, espelhadas e sem ruído)

BIBLIOTECAS NECESSÁRIAS (testado com Python 3.14; versões exatas em requirements.txt):
    numpy 2.5, opencv-python 5.1, scikit-image 0.26, scikit-learn 1.9, matplotlib 3.11
    (o joblib, usado para salvar o modelo, é instalado junto com o scikit-learn)

INSTALAÇÃO:
    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt

BASE DE DADOS (Flavia):
    Download: https://sourceforge.net/projects/flavia/files/Leaf%20Image%20Dataset/1.0/Leaves.tar.bz2/download
    Página:   http://flavia.sourceforge.net
    Citação:  S. G. Wu, F. S. Bao, E. Y. Xu, Y.-X. Wang, Y.-F. Chang e Q.-L. Xiang, "A Leaf Recognition
              Algorithm for Plant Classification Using Probabilistic Neural Network", IEEE 7th International
              Symposium on Signal Processing and Information Technology (ISSPIT), 2007.
    Extraia as imagens (arquivos 1001.jpg ... 3621.jpg) em dados/flavia/ ou indique outra pasta com --base.

COMO EXECUTAR (a partir da pasta deste arquivo):
    .venv/bin/python pipeline_pdi.py                          # pipeline completa: gera resultados/ e modelo/
    .venv/bin/python pipeline_pdi.py --classificar foto.jpg   # só classifica imagens com o modelo já salvo
    .venv/bin/python pipeline_pdi.py --calibrar               # só gera a tabela de calibração dos filtros

    Fotos colocadas em imagens_novas/ são classificadas automaticamente no fim da pipeline.
"""

import argparse
import copy
import csv
from collections import Counter
from pathlib import Path

import cv2
import joblib
import matplotlib

matplotlib.use("Agg")  # as figuras são salvas direto em arquivo, sem abrir janelas
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from matplotlib.colors import LinearSegmentedColormap
from skimage.feature import hog, local_binary_pattern
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# =============================================================================
# CONFIGURAÇÃO
# =============================================================================

RAIZ = Path(__file__).resolve().parent
PASTA_BASE = RAIZ / "dados" / "flavia"
PASTA_RESULTADOS = RAIZ / "resultados"
PASTA_IMAGENS_NOVAS = RAIZ / "imagens_novas"
CAMINHO_MODELO = RAIZ / "modelo" / "modelo_final.joblib"

SEED = 42  # semente fixa: ruído, divisão treino/teste e validação cruzada ficam reprodutíveis
PROPORCAO_TESTE = 0.30
N_DIVISOES = 20  # divisões treino/teste aleatórias usadas para medir quanto as acurácias variam

# Espécies escolhidas: nome científico → faixa de numeração dos arquivos (tabela do site da Flavia).
CLASSES = {
    "Ginkgo biloba": (2424, 2485),
    "Acer palmatum": (1268, 1323),
    "Nerium oleander": (2547, 2612),
    "Lagerstroemia indica": (2486, 2546),
    "Citrus reticulata": (3566, 3621),
}

# Parâmetros de todas as etapas. O dicionário inteiro é salvo junto com o modelo, para que a
# imagem nova (seção 4) passe pelas mesmas etapas e com os mesmos valores usados no treino.
PARAMETROS = {
    "tamanho": 256,                          # lado (px) da imagem quadrada usada em toda a pipeline
    "ruido": {"media": 0.0, "sigma": 20.0},  # ruído gaussiano, na escala de 0 a 255
    # Valores com maior SSIM médio na calibração (opção --calibrar, função calibrar_filtros).
    # Se mudar o ksize da média, atualize também o nome do filtro aqui e em FUNCOES_FILTRO.
    "filtros": {
        "Média 7×7": {"ksize": 7},
        "Non-Local Means": {"h": 18, "template": 7, "busca": 21},
        "Difusão anisotrópica": {"iteracoes": 15, "kappa": 40.0, "gamma": 0.2},
    },
    "kernel_morfologia": 5,                  # elemento estruturante elíptico (abertura e fechamento)
    "hog": {"tamanho": 128, "orientacoes": 9, "celula": 16, "bloco": 2},
    "lbp": {"P": 8, "R": 1},
}

# Classificadores avaliados. Cada entrada cria um modelo novo, ainda sem treino.
CLASSIFICADORES = {
    "SVM": lambda: SVC(kernel="rbf", C=10, gamma="scale", random_state=SEED),
    "Naive Bayes": lambda: GaussianNB(),
    "k-NN": lambda: KNeighborsClassifier(n_neighbors=5),
}

ROTULO_SEM_FILTRO = "Sem filtro (com ruído)"

# Cores dos gráficos: paleta categórica testada para daltonismo; textos sempre em cinza-escuro.
CORES_SERIES = ["#257de0", "#f47230", "#00b894"]
COR_DESTAQUE = "#f47230"
TINTA, TINTA_SECUNDARIA, COR_GRADE, COR_EIXO = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MAPA_AZUL = LinearSegmentedColormap.from_list("azul", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])

# As figuras saem no tamanho de impressão do relatório IEEE (duas colunas): 3,5 pol. numa coluna e
# 7,16 pol. na largura da página, com texto de 7 a 8 pt. Assim não precisam ser reduzidas no relatório.
LARGURA_COLUNA, LARGURA_PAGINA = 3.5, 7.16
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "figure.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.title_fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})


# =============================================================================
# FUNÇÕES AUXILIARES
# =============================================================================

def titulo_etapa(texto):
    print(f"\n{'=' * 72}\n{texto}\n{'=' * 72}")


def nome_curto(nome_classe):
    """Gênero da espécie, usado nos gráficos: "Ginkgo biloba" → "Ginkgo"."""
    return nome_classe.split()[0]


def ler_imagem(caminho):
    """Lê uma imagem colorida (np.fromfile + imdecode funciona mesmo com acentos no caminho, no Windows)."""
    dados = np.fromfile(str(caminho), dtype=np.uint8)
    imagem = cv2.imdecode(dados, cv2.IMREAD_COLOR) if dados.size else None
    if imagem is None:
        raise ValueError(f"Não foi possível ler a imagem: {caminho}")
    return imagem


def preprocessar_imagem(imagem, tamanho):
    """Converte para tons de cinza e deixa a imagem quadrada, no tamanho fixo da pipeline.

    Antes de redimensionar, a imagem é completada com a cor do fundo (mediana dos pixels da borda),
    para não distorcer a folha quando a foto não é quadrada.
    """
    if imagem.ndim == 3:
        imagem = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    altura, largura = imagem.shape
    borda = np.concatenate([imagem[0, :], imagem[-1, :], imagem[:, 0], imagem[:, -1]])
    fundo = int(np.median(borda))
    lado = max(altura, largura)
    topo, esquerda = (lado - altura) // 2, (lado - largura) // 2
    imagem = cv2.copyMakeBorder(imagem, topo, lado - altura - topo, esquerda, lado - largura - esquerda,
                                cv2.BORDER_CONSTANT, value=fundo)
    return cv2.resize(imagem, (tamanho, tamanho), interpolation=cv2.INTER_AREA)


def escrever_csv(caminho, cabecalho, linhas):
    with open(caminho, "w", newline="", encoding="utf-8-sig") as arquivo:  # utf-8-sig: o Excel lê os acentos
        escritor = csv.writer(arquivo)
        escritor.writerow(cabecalho)
        escritor.writerows(linhas)


def imprimir_tabela(cabecalho, linhas):
    larguras = [max(len(str(valor)) for valor in coluna) for coluna in zip(cabecalho, *linhas)]
    for linha in [cabecalho, ["-" * largura for largura in larguras], *linhas]:
        print("  " + "  ".join(str(valor).ljust(largura) for valor, largura in zip(linha, larguras)))


# =============================================================================
# ETAPA 1 – BASE DE DADOS
# =============================================================================

def carregar_base(pasta=PASTA_BASE, classes=CLASSES, tamanho=PARAMETROS["tamanho"]):
    """Lê as imagens das espécies escolhidas.

    As imagens já convertidas para cinza e redimensionadas são as ORIGINAIS de referência (sem ruído),
    usadas depois no cálculo de MSE, PSNR e SSIM.
    """
    if not pasta.is_dir():
        raise SystemExit(f"Pasta da base não encontrada: {pasta}\n"
                         "Baixe a Flavia (link no topo deste arquivo) e extraia as imagens nela.")
    nomes_classes = list(classes)
    faixas = list(classes.values())
    imagens, rotulos, caminhos = [], [], []
    resolucoes = Counter()
    for caminho in sorted(pasta.rglob("*.jpg")):
        if not caminho.stem.isdigit():
            continue  # ignora arquivos fora da numeração da Flavia
        numero = int(caminho.stem)
        classe = next((i for i, (inicio, fim) in enumerate(faixas) if inicio <= numero <= fim), None)
        if classe is None:
            continue  # espécie que não foi escolhida
        imagem = ler_imagem(caminho)
        resolucoes[f"{imagem.shape[1]}×{imagem.shape[0]}"] += 1
        imagens.append(preprocessar_imagem(imagem, tamanho))
        rotulos.append(classe)
        caminhos.append(caminho)

    rotulos = np.array(rotulos, dtype=int)
    contagem = np.bincount(rotulos, minlength=len(nomes_classes))
    for nome, quantidade in zip(nomes_classes, contagem):
        print(f"  {nome:<22} {quantidade:>3} imagens")
    print(f"  Total: {len(rotulos)} imagens JPEG | resolução original: {dict(resolucoes)}")
    print(f"  Pré-processamento: tons de cinza, {tamanho}×{tamanho} pixels")
    if contagem.min() < 30:
        raise SystemExit("Cada classe precisa de pelo menos 30 imagens: confira a pasta da base.")
    info = {"contagem": dict(zip(nomes_classes, contagem.tolist())), "resolucoes": dict(resolucoes)}
    return np.stack(imagens), rotulos, caminhos, nomes_classes, info


# =============================================================================
# ETAPA 2 – RUÍDO
# =============================================================================

def aplicar_ruido(imagens, media=PARAMETROS["ruido"]["media"], sigma=PARAMETROS["ruido"]["sigma"], seed=SEED):
    """Soma ruído gaussiano N(média, σ²) a todas as imagens, com um único nível de intensidade.

    A soma é feita em float e o resultado é limitado a [0, 255] antes de voltar para uint8:
    converter sem limitar faria os valores "darem a volta" (270 viraria 14, −5 viraria 251).
    """
    gerador = np.random.default_rng(seed)
    ruido = gerador.normal(media, sigma, size=imagens.shape)
    return np.clip(imagens.astype(np.float64) + ruido, 0, 255).round().astype(np.uint8)


# =============================================================================
# ETAPA 3 – FILTRAGEM
# =============================================================================

def filtro_media(imagem, ksize):
    """Média aritmética: cada pixel vira a média dos vizinhos numa janela ksize×ksize."""
    return cv2.blur(imagem, (ksize, ksize))


def filtro_nlm(imagem, h, template, busca):
    """Non-Local Means: cada pixel vira uma média ponderada de pixels cujas vizinhanças (patches
    template×template) se parecem com a dele, procurados numa janela busca×busca. Quanto mais
    parecido o patch, maior o peso; h controla a força do filtro."""
    return cv2.fastNlMeansDenoising(imagem, None, h=h, templateWindowSize=template, searchWindowSize=busca)


def difusao_anisotropica(imagem, iteracoes, kappa, gamma):
    """Difusão anisotrópica de Perona–Malik (implementação própria em NumPy).

    A cada iteração, cada pixel troca intensidade com os 4 vizinhos (norte, sul, leste, oeste).
    O coeficiente de condução g = exp(−(|∇I|/κ)²) vale ≈ 1 onde a diferença é pequena (suaviza o
    ruído) e ≈ 0 onde a diferença é grande (preserva as bordas). gamma ≤ 0,25 mantém o esquema estável.
    """
    u = imagem.astype(np.float64)
    for _ in range(iteracoes):
        p = np.pad(u, 1, mode="edge")  # borda replicada: diferença zero, sem fluxo para fora da imagem
        diferencas = (p[:-2, 1:-1] - u,   # vizinho de cima
                      p[2:, 1:-1] - u,    # vizinho de baixo
                      p[1:-1, 2:] - u,    # vizinho da direita
                      p[1:-1, :-2] - u)   # vizinho da esquerda
        u = u + gamma * sum(np.exp(-(d / kappa) ** 2) * d for d in diferencas)
    return np.clip(u, 0, 255).round().astype(np.uint8)


FUNCOES_FILTRO = {
    "Média 7×7": filtro_media,
    "Non-Local Means": filtro_nlm,
    "Difusão anisotrópica": difusao_anisotropica,
}


def aplicar_filtro(imagem, nome, params=PARAMETROS):
    return FUNCOES_FILTRO[nome](imagem, **params["filtros"][nome])


def descrever_filtro(nome, params=PARAMETROS):
    p = params["filtros"][nome]
    funcao = FUNCOES_FILTRO[nome]
    if funcao is filtro_media:
        return f"janela {p['ksize']}×{p['ksize']}"
    if funcao is filtro_nlm:
        return f"h = {p['h']}, patch {p['template']}×{p['template']}, janela de busca {p['busca']}×{p['busca']}"
    return f"{p['iteracoes']} iterações, κ = {p['kappa']:g}, γ = {p['gamma']:g}, g = exp(−(|∇I|/κ)²)"


def aplicar_filtros(imagens_ruidosas, params=PARAMETROS):
    """Aplica cada filtro a todas as imagens com ruído. Devolve {nome do filtro: imagens filtradas}."""
    filtradas = {}
    for nome in params["filtros"]:
        filtradas[nome] = np.stack([aplicar_filtro(imagem, nome, params) for imagem in imagens_ruidosas])
        print(f"  {nome:<22} {descrever_filtro(nome, params)}")
    return filtradas


def calibrar_filtros(originais, ruidosas, rotulos, n_por_classe=12):
    """Opcional (--calibrar): testa valores de parâmetro de cada filtro num subconjunto (12 imagens por
    classe) e mostra o SSIM e o PSNR médios. Os valores de PARAMETROS["filtros"] saíram desta tabela
    (maior SSIM de cada filtro, o critério principal do enunciado)."""
    grade = [
        ("Média", filtro_media, [{"ksize": k} for k in (3, 5, 7, 9)]),
        ("Non-Local Means", filtro_nlm, [{"h": h, "template": 7, "busca": 21} for h in (10, 12, 15, 18, 20, 25)]),
        ("Difusão anisotrópica", difusao_anisotropica,
         [{"iteracoes": it, "kappa": k, "gamma": 0.2} for it in (10, 15, 20, 30) for k in (20.0, 30.0, 40.0)]),
    ]
    indices = np.concatenate([np.flatnonzero(rotulos == c)[:n_por_classe] for c in np.unique(rotulos)])
    print(f"  Subconjunto de calibração: {len(indices)} imagens ({n_por_classe} por classe)\n")
    cabecalho = ["Filtro", "Parâmetros", "SSIM médio", "PSNR médio (dB)", ""]
    linhas = []
    for familia, funcao, opcoes in grade:
        resultados = []
        for params in opcoes:
            pares = [(originais[i], funcao(ruidosas[i], **params)) for i in indices]
            ssim = np.mean([structural_similarity(o, f, data_range=255) for o, f in pares])
            psnr = np.mean([peak_signal_noise_ratio(o, f, data_range=255) for o, f in pares])
            resultados.append((params, ssim, psnr))
        melhor_ssim = max(r[1] for r in resultados)
        linhas += [[familia, ", ".join(f"{k}={v:g}" for k, v in params.items()), f"{ssim:.4f}", f"{psnr:.2f}",
                    "← maior SSIM" if ssim == melhor_ssim else ""] for params, ssim, psnr in resultados]
    imprimir_tabela(cabecalho, linhas)
    escrever_csv(PASTA_RESULTADOS / "calibracao_filtros.csv", cabecalho, linhas)
    print(f"  Tabela salva: {(PASTA_RESULTADOS / 'calibracao_filtros.csv').relative_to(RAIZ)}")


# =============================================================================
# ETAPA 4 – MÉTRICAS E ESCOLHA DO FILTRO
# =============================================================================

def calcular_metricas(originais, versoes):
    """Compara cada imagem com a ORIGINAL sem ruído: MSE (menor é melhor), PSNR em dB e SSIM (maiores
    são melhores). Devolve {versão: {"MSE": valores por imagem, "PSNR": ..., "SSIM": ...}}."""
    metricas = {}
    for nome, imagens in versoes.items():
        pares = list(zip(originais, imagens))
        metricas[nome] = {
            "MSE": np.array([mean_squared_error(o, f) for o, f in pares]),
            "PSNR": np.array([peak_signal_noise_ratio(o, f, data_range=255) for o, f in pares]),
            "SSIM": np.array([structural_similarity(o, f, data_range=255) for o, f in pares]),
        }
    return metricas


def salvar_tabela_metricas(metricas, caminho):
    """Tabela no formato do enunciado: média ± desvio-padrão de cada métrica (impressa e salva em CSV)."""
    rotulo_ruido = f"Gaussiano (σ = {PARAMETROS['ruido']['sigma']:g})"
    cabecalho = ["Ruído", "Filtro", "MSE", "PSNR (dB)", "SSIM"]
    linhas = [[rotulo_ruido, nome,
               f"{m['MSE'].mean():.2f} ± {m['MSE'].std(ddof=1):.2f}",
               f"{m['PSNR'].mean():.2f} ± {m['PSNR'].std(ddof=1):.2f}",
               f"{m['SSIM'].mean():.4f} ± {m['SSIM'].std(ddof=1):.4f}"]
              for nome, m in metricas.items()]
    escrever_csv(caminho, cabecalho, linhas)
    imprimir_tabela(cabecalho, linhas)
    print(f"  Tabela salva: {caminho.relative_to(RAIZ)}")


def escolher_melhor_filtro(metricas, nomes_filtros):
    """Se um filtro vence nas três métricas, é ele; se elas discordarem, vale o maior SSIM (enunciado)."""
    media = {n: {m: metricas[n][m].mean() for m in ("MSE", "PSNR", "SSIM")} for n in nomes_filtros}
    melhor = {
        "MSE": min(nomes_filtros, key=lambda n: media[n]["MSE"]),
        "PSNR": max(nomes_filtros, key=lambda n: media[n]["PSNR"]),
        "SSIM": max(nomes_filtros, key=lambda n: media[n]["SSIM"]),
    }
    escolhido = melhor["SSIM"]
    if len(set(melhor.values())) == 1:
        justificativa = f"{escolhido} teve o melhor resultado nas três métricas."
    else:
        justificativa = (f"As métricas discordam (menor MSE: {melhor['MSE']}; maior PSNR: {melhor['PSNR']}; "
                         f"maior SSIM: {melhor['SSIM']}). Pelo critério do enunciado vale o SSIM: {escolhido}.")
    print(f"\n  Filtro escolhido: {escolhido}\n  {justificativa}")
    return escolhido, justificativa


# =============================================================================
# ETAPA 5 – SEGMENTAÇÃO
# =============================================================================

def segmentar_imagem(imagem, kernel=PARAMETROS["kernel_morfologia"]):
    """Separa a folha do fundo claro e devolve uma máscara binária (folha = 255).

    1) Otsu escolhe o limiar que melhor separa os dois grupos do histograma (fundo claro × folha
       escura); THRESH_BINARY_INV deixa a folha branca na máscara.
    2) Abertura remove pontos isolados; fechamento fecha pequenas falhas dentro da folha.
    3) Fica só o maior contorno (a folha), desenhado preenchido, o que também tapa buracos internos.
    """
    _, mascara = cv2.threshold(imagem, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    elemento = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, elemento)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, elemento)
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contornos:  # nada segmentado: usa a imagem inteira para não interromper a pipeline
        return np.full_like(imagem, 255)
    final = np.zeros_like(imagem)
    cv2.drawContours(final, [max(contornos, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)
    return final


def segmentar(imagens, params=PARAMETROS):
    """Máscara da folha para cada imagem."""
    return np.stack([segmentar_imagem(imagem, params["kernel_morfologia"]) for imagem in imagens])


# =============================================================================
# ETAPA 6 – DESCRITORES
# =============================================================================

def recortar_objeto(imagem, mascara, tamanho):
    """Recorta a folha pela caixa delimitadora da máscara, zera o fundo e redimensiona para
    tamanho×tamanho (com borda, para manter a proporção). Assim o HOG não depende da posição nem do
    tamanho da folha na foto, e todos os vetores têm o mesmo comprimento."""
    x, y, largura, altura = cv2.boundingRect(mascara)
    objeto = np.where(mascara[y:y + altura, x:x + largura] > 0, imagem[y:y + altura, x:x + largura], 0)
    lado = max(largura, altura)
    topo, esquerda = (lado - altura) // 2, (lado - largura) // 2
    objeto = cv2.copyMakeBorder(objeto.astype(np.uint8), topo, lado - altura - topo,
                                esquerda, lado - largura - esquerda, cv2.BORDER_CONSTANT, value=0)
    return cv2.resize(objeto, (tamanho, tamanho), interpolation=cv2.INTER_AREA)


def descritor_hog(imagem, mascara, params):
    """HOG: histogramas das direções do gradiente em células, normalizados por blocos de células."""
    p = params["hog"]
    recorte = recortar_objeto(imagem, mascara, p["tamanho"])
    return hog(recorte, orientations=p["orientacoes"], pixels_per_cell=(p["celula"], p["celula"]),
               cells_per_block=(p["bloco"], p["bloco"]), block_norm="L2-Hys", feature_vector=True)


def descritor_hu(imagem, mascara, params):
    """Momentos invariantes de Hu da máscara: 7 valores que descrevem a forma e não mudam com
    translação, escala e rotação. O log (−sinal(h)·log10|h|) traz todos para a mesma ordem de grandeza."""
    hu = cv2.HuMoments(cv2.moments(mascara, binaryImage=True)).ravel()
    return -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)


def descritor_lbp(imagem, mascara, params):
    """LBP uniforme: compara cada pixel com P vizinhos num raio R e gera um código de textura;
    o descritor é o histograma normalizado desses códigos, contado só dentro da folha."""
    P, R = params["lbp"]["P"], params["lbp"]["R"]
    lbp = local_binary_pattern(imagem, P, R, method="uniform")  # códigos de 0 a P+1
    histograma, _ = np.histogram(lbp[mascara > 0], bins=np.arange(P + 3), density=True)
    return histograma


FUNCOES_DESCRITOR = {"HOG": descritor_hog, "Hu": descritor_hu, "LBP": descritor_lbp}


def extrair_descritor(imagem, mascara, nome, params=PARAMETROS):
    return FUNCOES_DESCRITOR[nome](imagem, mascara, params)


def extrair_descritores(imagens, mascaras, nomes=tuple(FUNCOES_DESCRITOR), params=PARAMETROS):
    """Devolve {descritor: matriz (nº de imagens × tamanho do vetor)}."""
    return {nome: np.array([extrair_descritor(imagem, mascara, nome, params)
                            for imagem, mascara in zip(imagens, mascaras)])
            for nome in nomes}


# =============================================================================
# ETAPA 7 – CLASSIFICAÇÃO
# =============================================================================

def criar_modelo(nome_classificador):
    """StandardScaler + classificador num Pipeline: no fit, o normalizador é ajustado SÓ com o treino;
    no predict, ele apenas aplica a mesma transformação. Nenhuma informação do teste vaza."""
    return make_pipeline(StandardScaler(), CLASSIFICADORES[nome_classificador]())


def dividir_treino_teste(rotulos, proporcao_teste=PROPORCAO_TESTE, seed=SEED):
    """Divisão estratificada (mesma proporção de cada classe nos dois conjuntos), feita UMA vez sobre
    os índices: todas as combinações e a seção 5 usam exatamente as mesmas imagens de treino e teste."""
    indices = np.arange(len(rotulos))
    return train_test_split(indices, test_size=proporcao_teste, stratify=rotulos, random_state=seed)


def divisoes_repetidas(rotulos, n=N_DIVISOES, proporcao_teste=PROPORCAO_TESTE, seed=SEED):
    """n divisões estratificadas treino/teste diferentes, na mesma proporção da divisão principal.
    Com a mesma semente, a primeira delas é a própria divisão usada no resto da pipeline."""
    divisor = StratifiedShuffleSplit(n_splits=n, test_size=proporcao_teste, random_state=seed)
    return list(divisor.split(np.zeros(len(rotulos)), rotulos))


def acuracias_repetidas(X, rotulos, nome_classificador, divisoes):
    """Acurácia no teste de cada divisão. Normalizador e classificador são ajustados de novo em cada
    uma, só com o treino daquela divisão."""
    return np.array([accuracy_score(rotulos[teste],
                                    criar_modelo(nome_classificador).fit(X[treino], rotulos[treino]).predict(X[teste]))
                     for treino, teste in divisoes])


def formatar_media(acuracias):
    """"média ± desvio-padrão" em porcentagem, com uma casa decimal."""
    return f"{100 * acuracias.mean():.1f} ± {100 * acuracias.std(ddof=1):.1f}"


def treinar_classificadores(descritores, rotulos, idx_treino, idx_teste, nomes_classes):
    """Treina cada classificador com cada descritor e avalia no conjunto de teste."""
    y_treino, y_teste = rotulos[idx_treino], rotulos[idx_teste]
    resultados = {}
    for nome_desc, X in descritores.items():
        for nome_clf in CLASSIFICADORES:
            modelo = criar_modelo(nome_clf).fit(X[idx_treino], y_treino)
            previsto = modelo.predict(X[idx_teste])
            resultados[(nome_desc, nome_clf)] = {
                "modelo": modelo,
                "acuracia": accuracy_score(y_teste, previsto),
                "precisao": precision_score(y_teste, previsto, average="macro", zero_division=0),
                "revocacao": recall_score(y_teste, previsto, average="macro", zero_division=0),
                "f1": f1_score(y_teste, previsto, average="macro", zero_division=0),
                "matriz": confusion_matrix(y_teste, previsto, labels=range(len(nomes_classes))),
                "relatorio": classification_report(y_teste, previsto, labels=range(len(nomes_classes)),
                                                   target_names=nomes_classes, digits=3, zero_division=0),
            }
    return resultados


def salvar_metricas_classificacao(resultados, pasta=PASTA_RESULTADOS):
    """Acurácia, precisão, revocação e F1 (média macro entre as classes) de cada combinação."""
    cabecalho = ["Descritor", "Classificador", "Acurácia (%)", "Precisão (%)", "Revocação (%)", "F1 (%)"]
    linhas = [[d, c] + [f"{100 * r[m]:.1f}" for m in ("acuracia", "precisao", "revocacao", "f1")]
              for (d, c), r in resultados.items()]
    escrever_csv(pasta / "metricas_classificacao.csv", cabecalho, linhas)
    imprimir_tabela(cabecalho, linhas)
    with open(pasta / "relatorios_por_classe.txt", "w", encoding="utf-8") as arquivo:
        for (d, c), r in resultados.items():
            arquivo.write(f"=== {d} + {c} ===\n{r['relatorio']}\n")
    print(f"  Tabelas salvas: {(pasta / 'metricas_classificacao.csv').relative_to(RAIZ)}, "
          f"{(pasta / 'relatorios_por_classe.txt').relative_to(RAIZ)}")


# =============================================================================
# ETAPA 8 – GRÁFICO DE ACURÁCIA (e demais figuras)
# =============================================================================

def salvar_figura(fig, nome):
    caminho = PASTA_RESULTADOS / nome
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=300)  # 300 dpi: resolução recomendada pelo IEEE para imagens
    plt.close(fig)
    print(f"  Figura salva: {caminho.relative_to(RAIZ)}")


def estilizar_eixo(ax, grade="y"):
    """Grade e eixos discretos, para os dados ficarem em primeiro plano."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(COR_EIXO)
    ax.tick_params(colors=TINTA_SECUNDARIA)
    (ax.yaxis if grade == "y" else ax.xaxis).grid(True, color=COR_GRADE, linewidth=0.6)
    ax.set_axisbelow(True)


def mostrar_imagem(ax, imagem, titulo=None):
    ax.imshow(imagem, cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([])
    ax.set_yticks([])
    for borda in ax.spines.values():
        borda.set_visible(False)
    if titulo:
        ax.set_title(titulo, color=TINTA)


def um_exemplo_por_classe(rotulos, n_classes):
    return [int(np.flatnonzero(rotulos == classe)[0]) for classe in range(n_classes)]


def plotar_acuracia(resultados):
    """Barras agrupadas com a acurácia no teste de cada combinação descritor + classificador."""
    descritores = list(dict.fromkeys(d for d, _ in resultados))
    classificadores = list(dict.fromkeys(c for _, c in resultados))
    posicoes = np.arange(len(descritores))
    passo = 0.8 / len(classificadores)
    fig, ax = plt.subplots(figsize=(LARGURA_COLUNA, 2.5), layout="constrained")
    for i, nome_clf in enumerate(classificadores):
        valores = [100 * resultados[(d, nome_clf)]["acuracia"] for d in descritores]
        deslocamento = (i - (len(classificadores) - 1) / 2) * passo
        barras = ax.bar(posicoes + deslocamento, valores, width=passo * 0.88, color=CORES_SERIES[i], label=nome_clf)
        ax.bar_label(barras, fmt="%.1f", padding=1.5, fontsize=6.5, color=TINTA)
    estilizar_eixo(ax)
    ax.set_xticks(posicoes, descritores, color=TINTA)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("Descritor", color=TINTA_SECUNDARIA)
    ax.set_ylabel("Acurácia no teste (%)", color=TINTA_SECUNDARIA)
    fig.suptitle("Acurácia por descritor e classificador", color=TINTA)
    fig.legend(loc="outside lower center", ncols=len(classificadores), frameon=False)
    salvar_figura(fig, "grafico_acuracia.png")


def grafico_pontos(rotulos_linhas, grupos, fixas, repetidas, titulo, nome_arquivo):
    """Uma linha por item: o ponto é a acurácia média em N_DIVISOES divisões treino/teste, com uma
    barra de ± 1 desvio-padrão; o losango vazado é a acurácia na divisão usada no resto da pipeline.
    Itens de grupos diferentes ficam separados por um espaço."""
    medias = np.array([100 * a.mean() for a in repetidas])
    desvios = np.array([100 * a.std(ddof=1) for a in repetidas])
    fixas = 100 * np.asarray(fixas)
    posicoes, y = [], 0.0
    for i, grupo in enumerate(grupos):
        y += 0.6 if i and grupo != grupos[i - 1] else 0
        posicoes.append(-y)
        y += 1
    fig, ax = plt.subplots(figsize=(LARGURA_COLUNA, 0.95 + 0.22 * y), layout="constrained")
    ax.errorbar(medias, posicoes, xerr=desvios, fmt="o", color=CORES_SERIES[0], markersize=4,
                elinewidth=1.2, capsize=2, label=f"Média em {N_DIVISOES} divisões (± dp)")
    ax.scatter(fixas, posicoes, marker="D", s=16, facecolors="none", edgecolors=TINTA, linewidths=0.9,
               zorder=3, label="Divisão da pipeline")
    estilizar_eixo(ax, grade="x")
    ax.set_yticks(posicoes, rotulos_linhas, color=TINTA)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(np.floor(min((medias - desvios).min(), fixas.min()) - 1), 101)
    ax.set_xlabel("Acurácia no teste (%)", color=TINTA_SECUNDARIA)
    fig.suptitle(titulo, color=TINTA)
    fig.legend(loc="outside lower center", ncols=2, frameon=False)
    salvar_figura(fig, nome_arquivo)


def figura_ruido(originais, ruidosas, rotulos, nomes_classes):
    indices = um_exemplo_por_classe(rotulos, len(nomes_classes))
    fig, eixos = plt.subplots(2, len(indices), figsize=(LARGURA_PAGINA, 3.2), layout="constrained")
    for coluna, i in enumerate(indices):
        mostrar_imagem(eixos[0, coluna], originais[i], nome_curto(nomes_classes[rotulos[i]]))
        mostrar_imagem(eixos[1, coluna], ruidosas[i])
    eixos[0, 0].set_ylabel("Original", color=TINTA)
    eixos[1, 0].set_ylabel(f"Ruído gaussiano (σ = {PARAMETROS['ruido']['sigma']:g})", color=TINTA)
    salvar_figura(fig, "exemplos_ruido.png")


def figura_filtros(originais, ruidosas, filtradas, indice):
    """Original, ruidosa e cada filtro para uma imagem, com um detalhe ampliado embaixo."""
    versoes = {"Original": originais, "Com ruído": ruidosas, **filtradas}
    tamanho = originais.shape[1]
    lado = tamanho * 3 // 8
    a = (tamanho - lado) // 2
    fig, eixos = plt.subplots(2, len(versoes), figsize=(LARGURA_PAGINA, 3.4), layout="constrained")
    for coluna, (nome, imagens) in enumerate(versoes.items()):
        imagem = imagens[indice]
        titulo = nome if nome == "Original" else \
            f"{nome}\nSSIM = {structural_similarity(originais[indice], imagem, data_range=255):.3f}"
        mostrar_imagem(eixos[0, coluna], imagem, titulo)
        mostrar_imagem(eixos[1, coluna], imagem[a:a + lado, a:a + lado])
    eixos[0, 0].add_patch(plt.Rectangle((a, a), lado, lado, fill=False, edgecolor=COR_DESTAQUE, linewidth=1.2))
    eixos[1, 0].set_ylabel("Detalhe ampliado", color=TINTA)
    salvar_figura(fig, "comparacao_filtros.png")


def figura_mascaras(imagens, mascaras, rotulos, nomes_classes):
    indices = um_exemplo_por_classe(rotulos, len(nomes_classes))
    fig, eixos = plt.subplots(2, len(indices), figsize=(LARGURA_PAGINA, 3.2), layout="constrained")
    for coluna, i in enumerate(indices):
        mostrar_imagem(eixos[0, coluna], imagens[i], nome_curto(nomes_classes[rotulos[i]]))
        eixos[0, coluna].contour(mascaras[i], levels=[127], colors=COR_DESTAQUE, linewidths=1)
        mostrar_imagem(eixos[1, coluna], mascaras[i])
    eixos[0, 0].set_ylabel("Filtrada + contorno", color=TINTA)
    eixos[1, 0].set_ylabel("Máscara\n(Otsu + morfologia)", color=TINTA)
    salvar_figura(fig, "mascaras.png")


def desenhar_matriz(ax, resultado, nomes_curtos, titulo):
    ConfusionMatrixDisplay(resultado["matriz"], display_labels=nomes_curtos).plot(
        ax=ax, cmap=MAPA_AZUL, colorbar=False, values_format="d")
    # Nomes inclinados terminando embaixo de cada coluna, para nomes longos não se sobreporem.
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    ax.set_title(titulo, color=TINTA)
    ax.set_xlabel("Classe prevista", color=TINTA_SECUNDARIA)
    ax.set_ylabel("Classe real", color=TINTA_SECUNDARIA)


def figura_matrizes_confusao(resultados, nomes_classes):
    """Uma figura com todas as matrizes (linhas = descritores, colunas = classificadores) e um PNG por
    combinação, para escolher o que entra no relatório."""
    nomes_curtos = [nome_curto(n) for n in nomes_classes]
    descritores = list(dict.fromkeys(d for d, _ in resultados))
    classificadores = list(dict.fromkeys(c for _, c in resultados))
    fig, eixos = plt.subplots(len(descritores), len(classificadores), squeeze=False,
                              figsize=(LARGURA_PAGINA, 2.45 * len(descritores)), layout="constrained")
    for i, d in enumerate(descritores):
        for j, c in enumerate(classificadores):
            r = resultados[(d, c)]
            desenhar_matriz(eixos[i, j], r, nomes_curtos, f"{d} + {c} ({100 * r['acuracia']:.1f}%)")
    salvar_figura(fig, "matrizes_confusao.png")
    for (d, c), r in resultados.items():
        fig, ax = plt.subplots(figsize=(LARGURA_COLUNA, 3.1), layout="constrained")
        desenhar_matriz(ax, r, nomes_curtos, f"{d} + {c} (acurácia {100 * r['acuracia']:.1f}%)")
        salvar_figura(fig, f"matrizes_confusao/{d}_{c}.png".replace(" ", "_"))


# =============================================================================
# ETAPA 9 – MODELO SALVO E CLASSIFICAÇÃO DE IMAGEM NOVA (seção 4)
# =============================================================================

def salvar_modelo(resultados, nome_filtro, nomes_classes, caminho=CAMINHO_MODELO):
    """Salva a melhor combinação (maior acurácia; empate decidido pelo F1) com tudo o que foi ajustado
    no treino (normalizador + classificador) e todos os parâmetros das etapas anteriores."""
    melhor = max(resultados, key=lambda k: (resultados[k]["acuracia"], resultados[k]["f1"]))
    nome_desc, nome_clf = melhor
    pacote = {
        "modelo": resultados[melhor]["modelo"],  # Pipeline(StandardScaler ajustado no treino, classificador)
        "descritor": nome_desc,
        "classificador": nome_clf,
        "filtro": nome_filtro,
        "classes": nomes_classes,
        "parametros": copy.deepcopy(PARAMETROS),
        "acuracia_teste": resultados[melhor]["acuracia"],
        "versao_sklearn": sklearn.__version__,
    }
    caminho.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pacote, caminho, compress=3)
    print(f"  Melhor combinação: {nome_desc} + {nome_clf} "
          f"(acurácia {100 * resultados[melhor]['acuracia']:.1f}%)")
    print(f"  Modelo salvo: {caminho.relative_to(RAIZ)}")
    return melhor


def processar_imagem_nova(caminho, pacote):
    """Mesmas etapas e mesmos parâmetros do treino: pré-processamento, filtro escolhido, segmentação e
    descritor (a normalização acontece dentro do Pipeline salvo, no predict)."""
    p = pacote["parametros"]
    imagem = preprocessar_imagem(ler_imagem(caminho), p["tamanho"])
    filtrada = aplicar_filtro(imagem, pacote["filtro"], p)
    mascara = segmentar_imagem(filtrada, p["kernel_morfologia"])
    vetor = extrair_descritor(filtrada, mascara, pacote["descritor"], p)
    return filtrada, mascara, vetor


def classificar_imagem(caminho, caminho_modelo=CAMINHO_MODELO):
    """Devolve a classe prevista para uma imagem que não foi usada no treino.

    O classificador NÃO é treinado de novo: normalizador e modelo são carregados do arquivo .joblib.
    """
    pacote = joblib.load(caminho_modelo)
    _, _, vetor = processar_imagem_nova(caminho, pacote)
    indice = pacote["modelo"].predict(vetor.reshape(1, -1))[0]
    return pacote["classes"][indice]


def demonstrar_classificacao(caminhos_teste, rotulos_teste, nomes_classes):
    """Classifica as fotos de imagens_novas/. Se a pasta estiver vazia, usa uma imagem de teste por
    classe (imagens que nunca foram usadas no treino)."""
    extensoes = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    fotos = sorted(p for p in PASTA_IMAGENS_NOVAS.iterdir() if p.suffix.lower() in extensoes)
    if fotos:
        exemplos = [(foto, None) for foto in fotos]
    else:
        print("  imagens_novas/ está vazia: usando uma imagem do conjunto de teste por classe.")
        exemplos = [(caminhos_teste[int(np.flatnonzero(rotulos_teste == c)[0])], nomes_classes[c])
                    for c in range(len(nomes_classes))]

    pacote = joblib.load(CAMINHO_MODELO)
    paineis = []
    for caminho, real in exemplos:
        previsto = classificar_imagem(caminho)
        filtrada, mascara, _ = processar_imagem_nova(caminho, pacote)
        paineis.append((caminho, filtrada, mascara, previsto, real))
        texto_real = f" | classe real: {real}" if real else ""
        print(f"  classificar_imagem('{caminho.name}') → {previsto}{texto_real}")

    colunas = min(len(paineis), 5)
    linhas = int(np.ceil(len(paineis) / colunas))
    largura = min(LARGURA_PAGINA, 1.8 * colunas)
    fig, eixos = plt.subplots(linhas, colunas, figsize=(largura, linhas * (largura / colunas + 0.5)),
                              squeeze=False, layout="constrained")
    for ax in eixos.ravel():
        ax.set_visible(False)
    for ax, (caminho, filtrada, mascara, previsto, real) in zip(eixos.ravel(), paineis):
        ax.set_visible(True)
        titulo = f"{caminho.name}\nprevisto: {nome_curto(previsto)}"
        if real:
            titulo += f"\nreal: {nome_curto(real)}"
        mostrar_imagem(ax, filtrada, titulo)
        ax.contour(mascara, levels=[127], colors=COR_DESTAQUE, linewidths=1)
    salvar_figura(fig, "classificacao_imagem_nova.png")


# =============================================================================
# ETAPA 10 – IMPACTO DO RUÍDO E DA FILTRAGEM (seção 5)
# =============================================================================

def analisar_impacto_ruido(originais, ruidosas, filtradas, metricas, rotulos, idx_treino, idx_teste,
                           combinacao, nome_filtro):
    """Repete descritor + treino + teste da melhor combinação em (a) originais, (b) imagens com ruído
    sem filtro e (c) imagens com ruído filtradas. (c) é feito com os três filtros, para verificar se o
    filtro de maior SSIM também é o que leva à melhor classificação. A divisão treino/teste é a mesma.

    Com 91 imagens de teste, cada imagem vale 1,1 ponto percentual. Por isso a comparação também é
    repetida em N_DIVISOES divisões treino/teste: a média e a comparação divisão a divisão com a versão
    (b) mostram se uma diferença se mantém ou se foi sorte da divisão."""
    nome_desc, nome_clf = combinacao
    versoes = [("(a) Originais, sem ruído", None, originais, 1.0),
               ("(b) Com ruído, sem filtro", None, ruidosas, metricas[ROTULO_SEM_FILTRO]["SSIM"].mean())]
    for nome, imagens in filtradas.items():
        versoes.append((f"(c) Com ruído + {nome}", nome, imagens, metricas[nome]["SSIM"].mean()))

    validacao = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    divisoes = divisoes_repetidas(rotulos)
    linhas = []
    for rotulo, filtro, imagens, ssim in versoes:
        mascaras = segmentar(imagens)
        X = extrair_descritores(imagens, mascaras, [nome_desc])[nome_desc]
        modelo = criar_modelo(nome_clf).fit(X[idx_treino], rotulos[idx_treino])
        acuracia = accuracy_score(rotulos[idx_teste], modelo.predict(X[idx_teste]))
        # Validação cruzada só DENTRO do treino: dá uma ideia da variação sem tocar nas imagens de teste.
        cv = cross_val_score(criar_modelo(nome_clf), X[idx_treino], rotulos[idx_treino], cv=validacao)
        linhas.append({"versao": rotulo, "filtro": filtro, "ssim": ssim, "acuracia": acuracia, "cv": cv,
                       "repetidas": acuracias_repetidas(X, rotulos, nome_clf, divisoes)})

    sem_filtro = linhas[1]["repetidas"]

    def comparar_com_sem_filtro(repetidas):
        dif = repetidas - sem_filtro
        return (f"{100 * dif.mean():+.1f} pp; melhor em {np.sum(dif > 0)}, empate em {np.sum(dif == 0)}, "
                f"pior em {np.sum(dif < 0)}")

    cabecalho = ["Versão da base", "SSIM médio", "Acurácia no teste (%)", "Validação cruzada no treino (%)",
                 f"Média em {N_DIVISOES} divisões (%)", f"Comparada com (b) nas {N_DIVISOES} divisões"]
    tabela = [[l["versao"] + (" ← escolhido" if l["filtro"] == nome_filtro else ""), f"{l['ssim']:.4f}",
               f"{100 * l['acuracia']:.1f}", formatar_media(l["cv"]), formatar_media(l["repetidas"]),
               "—" if l is linhas[1] else comparar_com_sem_filtro(l["repetidas"])]
              for l in linhas]
    print(f"  Combinação usada: {nome_desc} + {nome_clf}\n")
    imprimir_tabela(cabecalho, tabela)
    escrever_csv(PASTA_RESULTADOS / "analise_ruido.csv", cabecalho, tabela)
    print(f"  Tabela salva: {(PASTA_RESULTADOS / 'analise_ruido.csv').relative_to(RAIZ)}")

    # Respostas diretas às duas perguntas do enunciado (a discussão fica para o relatório).
    escolhida = next(l for l in linhas if l["filtro"] == nome_filtro)
    efeito = "melhorou" if escolhida["acuracia"] > linhas[1]["acuracia"] else \
        ("não mudou" if escolhida["acuracia"] == linhas[1]["acuracia"] else "piorou")
    print(f"\n  A filtragem com {nome_filtro} {efeito} a acurácia na divisão da pipeline: "
          f"{100 * linhas[1]['acuracia']:.1f}% (sem filtro) → {100 * escolhida['acuracia']:.1f}%.")
    print(f"  Nas {N_DIVISOES} divisões: {100 * sem_filtro.mean():.1f}% → {100 * escolhida['repetidas'].mean():.1f}% "
          f"({comparar_com_sem_filtro(escolhida['repetidas'])}).")
    com_filtro = [l for l in linhas if l["filtro"]]
    maior_acc = max(l["acuracia"] for l in com_filtro)
    melhores = [l["filtro"] for l in com_filtro if l["acuracia"] == maior_acc]
    medias = {l["filtro"]: 100 * l["repetidas"].mean() for l in com_filtro}
    print(f"  Maior SSIM: {nome_filtro}. Maior acurácia entre os filtros na divisão da pipeline: "
          f"{', '.join(melhores)} ({100 * maior_acc:.1f}%).")
    print(f"  Nas {N_DIVISOES} divisões, a maior média entre os filtros é de {max(medias, key=medias.get)} "
          f"({max(medias.values()):.1f}%), {max(medias.values()) - min(medias.values()):.1f} pp acima da menor.")

    rotulos_curtos = ["(a) Originais", "(b) Com ruído"] + [f"(c) Ruído +\n{l['filtro']}" for l in com_filtro]
    grafico_pontos(rotulos_curtos, [l["versao"][:3] for l in linhas], [l["acuracia"] for l in linhas],
                   [l["repetidas"] for l in linhas], f"Impacto do ruído e da filtragem ({nome_desc} + {nome_clf})",
                   "analise_ruido.png")


# =============================================================================
# ETAPA 11 – ROBUSTEZ DOS RESULTADOS (análise complementar)
# =============================================================================

def avaliar_robustez(descritores, rotulos, idx_treino, resultados, melhor):
    """Quanto a acurácia de cada combinação depende da divisão treino/teste? Para cada uma: validação
    cruzada de 5 partes dentro do treino e N_DIVISOES divisões aleatórias, com treino, normalização e
    teste refeitos em cada uma."""
    validacao = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    divisoes = divisoes_repetidas(rotulos)
    robustez = {}
    for (nome_desc, nome_clf), r in resultados.items():
        X = descritores[nome_desc]
        robustez[(nome_desc, nome_clf)] = {
            "teste": r["acuracia"],
            "cv": cross_val_score(criar_modelo(nome_clf), X[idx_treino], rotulos[idx_treino], cv=validacao),
            "repetidas": acuracias_repetidas(X, rotulos, nome_clf, divisoes),
        }

    cabecalho = ["Descritor", "Classificador", "Acurácia no teste (%)", "Validação cruzada no treino (%)",
                 f"Média em {N_DIVISOES} divisões (%)", "Mínimo–máximo (%)"]
    linhas = [[d, c, f"{100 * v['teste']:.1f}", formatar_media(v["cv"]), formatar_media(v["repetidas"]),
               f"{100 * v['repetidas'].min():.1f}–{100 * v['repetidas'].max():.1f}"]
              for (d, c), v in robustez.items()]
    imprimir_tabela(cabecalho, linhas)
    escrever_csv(PASTA_RESULTADOS / "robustez_combinacoes.csv", cabecalho, linhas)
    print(f"  Tabela salva: {(PASTA_RESULTADOS / 'robustez_combinacoes.csv').relative_to(RAIZ)}")

    melhor_media = max(robustez, key=lambda k: robustez[k]["repetidas"].mean())
    if melhor_media == melhor:
        print(f"\n  {' + '.join(melhor)} também tem a maior média nas {N_DIVISOES} divisões.")
    else:
        dif = robustez[melhor]["repetidas"] - robustez[melhor_media]["repetidas"]
        print(f"\n  Maior média nas {N_DIVISOES} divisões: {' + '.join(melhor_media)} "
              f"({100 * robustez[melhor_media]['repetidas'].mean():.1f}%). Comparada com ela, divisão a divisão, "
              f"{' + '.join(melhor)} foi melhor em {np.sum(dif > 0)}, empatou em {np.sum(dif == 0)} "
              f"e foi pior em {np.sum(dif < 0)}.")
    grafico_pontos([f"{d} + {c}" for d, c in robustez], [d for d, _ in robustez],
                   [v["teste"] for v in robustez.values()], [v["repetidas"] for v in robustez.values()],
                   f"Acurácia em {N_DIVISOES} divisões treino/teste", "robustez_combinacoes.png")
    return robustez


def testar_condicoes(imagens, originais, rotulos, idx_teste, resultados, nome_filtro, nome_classificador="SVM"):
    """As imagens da Flavia são padronizadas, e uma foto nova pode fugir desse padrão. Os modelos já
    treinados na pipeline (com SVM) classificam as imagens de teste em condições diferentes das do treino:
    - giradas 90° e 180° e espelhadas (na Flavia, as folhas de cada espécie estão quase na mesma posição);
    - sem ruído, passando pelo mesmo caminho de uma imagem nova (filtro escolhido → segmentação → descritor).
    Na coluna "Como no teste" estão as mesmas imagens da classificação, então ela repete aquelas acurácias."""
    teste = imagens[idx_teste]  # imagens de teste com ruído e filtradas, como na classificação
    versoes = {"Como no teste": teste, "Girada 90°": np.rot90(teste, 1, axes=(1, 2)),
               "Girada 180°": np.rot90(teste, 2, axes=(1, 2)), "Espelhada": teste[:, :, ::-1],
               "Sem ruído": np.stack([aplicar_filtro(imagem, nome_filtro) for imagem in originais[idx_teste]])}
    modelos = {d: r["modelo"] for (d, c), r in resultados.items() if c == nome_classificador}
    acuracias = {d: {} for d in modelos}
    for nome_versao, versao in versoes.items():
        versao = np.ascontiguousarray(versao)
        X = extrair_descritores(versao, segmentar(versao), list(modelos))
        for d, modelo in modelos.items():
            acuracias[d][nome_versao] = accuracy_score(rotulos[idx_teste], modelo.predict(X[d]))

    cabecalho = ["Combinação", *[f"{v} (%)" for v in versoes]]
    linhas = [[f"{d} + {nome_classificador}", *[f"{100 * a:.1f}" for a in acc.values()]]
              for d, acc in acuracias.items()]
    imprimir_tabela(cabecalho, linhas)
    escrever_csv(PASTA_RESULTADOS / "teste_condicoes.csv", cabecalho, linhas)
    print(f"  Tabela salva: {(PASTA_RESULTADOS / 'teste_condicoes.csv').relative_to(RAIZ)}")
    figura_condicoes(acuracias, nome_classificador)
    return acuracias


def figura_condicoes(acuracias, nome_classificador):
    """Um painel por descritor, com a acurácia nas imagens de teste em cada condição."""
    versoes = list(next(iter(acuracias.values())))
    y = np.arange(len(versoes))[::-1]
    fig, eixos = plt.subplots(len(acuracias), 1, sharex=True, figsize=(LARGURA_COLUNA, 0.7 + 0.9 * len(acuracias)),
                              layout="constrained")
    for ax, (nome_desc, acc) in zip(np.atleast_1d(eixos), acuracias.items()):
        barras = ax.barh(y, [100 * acc[v] for v in versoes], height=0.7, color=CORES_SERIES[0])
        ax.bar_label(barras, fmt="%.1f", padding=2, fontsize=6.5, color=TINTA)
        estilizar_eixo(ax, grade="x")
        ax.set_yticks(y, versoes, color=TINTA)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{nome_desc} + {nome_classificador}", loc="left", color=TINTA)
    ax.set_xlim(0, 112)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Acurácia nas imagens de teste (%)", color=TINTA_SECUNDARIA)
    fig.suptitle("Teste em condições diferentes das do treino", color=TINTA)
    salvar_figura(fig, "teste_condicoes.png")


# =============================================================================
# RESUMO DOS PARÂMETROS (para a seção de metodologia do relatório)
# =============================================================================

def salvar_parametros(info_base, nome_filtro, justificativa, descritores, idx_treino, idx_teste, melhor):
    p = PARAMETROS
    linhas = [
        "BASE DE DADOS",
        "  Flavia (Wu et al., 2007) – http://flavia.sourceforge.net",
        *[f"  {nome}: {n} imagens (arquivos {CLASSES[nome][0]}–{CLASSES[nome][1]})"
          for nome, n in info_base["contagem"].items()],
        f"  Resolução original: {info_base['resolucoes']} | formato JPEG",
        f"  Pré-processamento: tons de cinza, borda com a cor do fundo até ficar quadrada, {p['tamanho']}×{p['tamanho']} px",
        "",
        "RUÍDO",
        f"  Gaussiano aditivo, média {p['ruido']['media']:g}, σ = {p['ruido']['sigma']:g} (escala 0–255), "
        f"limitado a [0, 255], semente {SEED}",
        "",
        "FILTROS",
        *[f"  {nome}: {descrever_filtro(nome)}" for nome in p["filtros"]],
        "  Parâmetros de cada filtro = maior SSIM médio na calibração (opção --calibrar, 12 imagens por classe,"
        " tabela em resultados/calibracao_filtros.csv)",
        f"  Escolhido: {nome_filtro}. {justificativa}",
        "",
        "SEGMENTAÇÃO",
        f"  Otsu (THRESH_BINARY_INV) + abertura e fechamento com elipse {p['kernel_morfologia']}×{p['kernel_morfologia']}"
        " + maior contorno preenchido",
        "",
        "DESCRITORES (tamanho do vetor)",
        f"  HOG: {descritores['HOG'].shape[1]} valores – folha recortada e redimensionada para "
        f"{p['hog']['tamanho']}×{p['hog']['tamanho']}, {p['hog']['orientacoes']} orientações, células "
        f"{p['hog']['celula']}×{p['hog']['celula']}, blocos {p['hog']['bloco']}×{p['hog']['bloco']}, norma L2-Hys",
        f"  Hu: {descritores['Hu'].shape[1]} valores – momentos da máscara, −sinal(h)·log10|h|",
        f"  LBP: {descritores['LBP'].shape[1]} valores – uniforme, P = {p['lbp']['P']}, R = {p['lbp']['R']}, "
        "histograma normalizado dentro da folha",
        "",
        "CLASSIFICAÇÃO",
        f"  Divisão estratificada {100 * (1 - PROPORCAO_TESTE):.0f}/{100 * PROPORCAO_TESTE:.0f}, random_state = {SEED}: "
        f"{len(idx_treino)} imagens de treino, {len(idx_teste)} de teste",
        "  StandardScaler ajustado só no treino (Pipeline do scikit-learn)",
        "  SVM: kernel RBF, C = 10, gamma = 'scale' | Naive Bayes gaussiano | k-NN: k = 5",
        f"  Melhor combinação (salva em modelo/modelo_final.joblib): {melhor[0]} + {melhor[1]}",
        "",
        "ROBUSTEZ (análise complementar)",
        f"  {N_DIVISOES} divisões estratificadas {100 * (1 - PROPORCAO_TESTE):.0f}/{100 * PROPORCAO_TESTE:.0f} "
        f"(StratifiedShuffleSplit, random_state = {SEED}; a primeira é a divisão acima), "
        "com treino e normalização refeitos em cada uma",
        "  Validação cruzada estratificada de 5 partes dentro do treino",
        "  Condições diferentes das do treino: imagens de teste giradas 90° e 180°, espelhadas e sem ruído "
        "(caminho de uma imagem nova), classificadas pelos modelos com SVM",
    ]
    caminho = PASTA_RESULTADOS / "parametros_usados.txt"
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(f"\n  Resumo dos parâmetros salvo: {caminho.relative_to(RAIZ)}")


# =============================================================================
# MAIN – chama as etapas na ordem da pipeline
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Pipeline de classificação de folhas (base Flavia).")
    parser.add_argument("--base", type=Path, default=PASTA_BASE, help="pasta com as imagens da Flavia")
    parser.add_argument("--classificar", nargs="+", metavar="IMAGEM",
                        help="apenas classifica as imagens indicadas, usando o modelo já salvo")
    parser.add_argument("--calibrar", action="store_true",
                        help="apenas testa valores de parâmetro dos filtros (tabela de calibração)")
    args = parser.parse_args()

    if args.classificar:
        for caminho in args.classificar:
            print(f"{caminho}: {classificar_imagem(caminho)}")
        return

    PASTA_RESULTADOS.mkdir(exist_ok=True)
    PASTA_IMAGENS_NOVAS.mkdir(exist_ok=True)

    if args.calibrar:
        titulo_etapa("CALIBRAÇÃO DOS FILTROS")
        originais, rotulos, _, _, _ = carregar_base(args.base)
        calibrar_filtros(originais, aplicar_ruido(originais), rotulos)
        return

    titulo_etapa("1. BASE DE DADOS")
    originais, rotulos, caminhos, nomes_classes, info_base = carregar_base(args.base)

    titulo_etapa("2. RUÍDO")
    ruidosas = aplicar_ruido(originais)
    print(f"  Ruído gaussiano com média {PARAMETROS['ruido']['media']:g} e σ = {PARAMETROS['ruido']['sigma']:g} "
          f"aplicado às {len(ruidosas)} imagens")
    figura_ruido(originais, ruidosas, rotulos, nomes_classes)

    titulo_etapa("3. FILTRAGEM")
    filtradas = aplicar_filtros(ruidosas)

    titulo_etapa("4. MÉTRICAS (MSE, PSNR, SSIM) E ESCOLHA DO FILTRO")
    metricas = calcular_metricas(originais, {ROTULO_SEM_FILTRO: ruidosas, **filtradas})
    salvar_tabela_metricas(metricas, PASTA_RESULTADOS / "tabela_filtros.csv")
    nome_filtro, justificativa = escolher_melhor_filtro(metricas, list(filtradas))
    figura_filtros(originais, ruidosas, filtradas, indice=um_exemplo_por_classe(rotulos, len(nomes_classes))[1])
    imagens = filtradas[nome_filtro]  # só as imagens com o filtro escolhido seguem adiante

    titulo_etapa("5. SEGMENTAÇÃO")
    mascaras = segmentar(imagens)
    print(f"  Otsu + abertura/fechamento (elipse {PARAMETROS['kernel_morfologia']}×{PARAMETROS['kernel_morfologia']})"
          f" + maior contorno: {len(mascaras)} máscaras")
    figura_mascaras(imagens, mascaras, rotulos, nomes_classes)

    titulo_etapa("6. DESCRITORES")
    descritores = extrair_descritores(imagens, mascaras)
    for nome, X in descritores.items():
        print(f"  {nome:<4} vetor de características com {X.shape[1]} valores")

    titulo_etapa("7. CLASSIFICAÇÃO")
    idx_treino, idx_teste = dividir_treino_teste(rotulos)
    print(f"  Treino: {len(idx_treino)} imagens | teste: {len(idx_teste)} imagens (divisão estratificada)\n")
    resultados = treinar_classificadores(descritores, rotulos, idx_treino, idx_teste, nomes_classes)
    salvar_metricas_classificacao(resultados)
    figura_matrizes_confusao(resultados, nomes_classes)

    titulo_etapa("8. GRÁFICO DE ACURÁCIA")
    plotar_acuracia(resultados)

    titulo_etapa("9. MODELO SALVO E CLASSIFICAÇÃO DE IMAGEM NOVA")
    melhor = salvar_modelo(resultados, nome_filtro, nomes_classes)
    demonstrar_classificacao([caminhos[i] for i in idx_teste], rotulos[idx_teste], nomes_classes)

    titulo_etapa("10. SEÇÃO 5 – IMPACTO DO RUÍDO E DA FILTRAGEM")
    analisar_impacto_ruido(originais, ruidosas, filtradas, metricas, rotulos, idx_treino, idx_teste,
                           melhor, nome_filtro)

    titulo_etapa("11. ROBUSTEZ DOS RESULTADOS (análise complementar)")
    print(f"  (a) As {len(resultados)} combinações em {N_DIVISOES} divisões treino/teste\n")
    avaliar_robustez(descritores, rotulos, idx_treino, resultados, melhor)
    print("\n  (b) Imagens de teste giradas, espelhadas e sem ruído, classificadas pelos modelos com SVM\n")
    testar_condicoes(imagens, originais, rotulos, idx_teste, resultados, nome_filtro)

    salvar_parametros(info_base, nome_filtro, justificativa, descritores, idx_treino, idx_teste, melhor)
    print("\nPronto: figuras e tabelas em resultados/, modelo em modelo/modelo_final.joblib")


if __name__ == "__main__":
    main()
