# Documentação – Pipeline de classificação de folhas

Trabalho Prático de Processamento Digital de Imagens · ECOI24 – Computação Gráfica e Processamento Digital
de Imagens (UNIFEI) · enunciado em [`Trabalho_2.pdf`](../Trabalho_2.pdf)

Esta pasta descreve em detalhes o trabalho implementado em [`pipeline_pdi.py`](../pipeline_pdi.py). Para cada
etapa, explica o que ela faz, como foi implementada, com quais parâmetros, por que as escolhas foram feitas e
quais resultados saíram. Os números vêm dos arquivos de [`resultados/`](../resultados/) gerados na última
execução completa da pipeline, em 04/12/2026.

> É uma documentação técnica de apoio. O relatório no padrão IEEE pedido no enunciado continua a cargo do
> grupo, e os textos, tabelas e figuras daqui podem servir de base para ele.

## A pipeline em uma linha

**Base Flavia** (5 espécies, 301 imagens) → **ruído gaussiano** (σ = 20) → **3 filtros** comparados por MSE,
PSNR e SSIM (vence o Non-Local Means) → **segmentação** por Otsu e morfologia → **3 descritores** (HOG,
momentos de Hu e LBP) → **3 classificadores** (SVM, Naive Bayes e k-NN) → **gráfico de acurácia** →
**modelo salvo** e classificação de imagens novas → **análise do impacto do ruído** (seção 5 do enunciado) →
**robustez** (20 divisões treino/teste e imagens giradas, espelhadas e sem ruído; análise complementar).

## Resultados principais

| Etapa | O que foi feito | Resultado |
|---|---|---|
| Base de dados | Flavia, 5 espécies, de 56 a 66 imagens por classe | 301 imagens JPEG 1600×1200 → tons de cinza 256×256 |
| Ruído | Gaussiano aditivo, média 0, σ = 20, semente 42 | SSIM médio da imagem com ruído: 0,3475 |
| Filtragem | Média 7×7, Non-Local Means e difusão anisotrópica de Perona–Malik (implementação própria) | Non-Local Means vence nas três métricas: MSE 59,39, PSNR 30,44 dB, SSIM 0,9378 |
| Segmentação | Otsu + abertura e fechamento (elipse 5×5) + maior contorno | 301 máscaras; a folha ocupa em média 26,6% da imagem |
| Descritores | HOG, momentos de Hu e LBP | vetores de 1764, 7 e 10 valores |
| Classificação | SVM, Naive Bayes e k-NN; 210 imagens de treino e 91 de teste | melhor combinação: Hu + SVM, 100% de acurácia no teste (96,7% ± 1,9 em média nas 20 divisões) |
| Imagem nova | `classificar_imagem()` com o modelo salvo em `modelo/modelo_final.joblib` | 4 imagens externas (Wikimedia Commons), 4 acertos; nos testes, 10 acertos em 11 imagens externas |
| Seção 5 | Hu + SVM nas imagens originais, com ruído e filtradas | 98,9% (originais), 95,6% (com ruído), 100% (Non-Local Means); em média nas 20 divisões, 96,3%, 95,0% e 96,7% |
| Robustez (complementar) | 9 combinações em 20 divisões treino/teste; imagens de teste giradas, espelhadas e sem ruído | maior média: HOG + SVM (98,8% ± 1,1), que cai para 18,7% com a folha girada 90°; Hu + SVM acerta 100% em todas as condições |

## Índice

1. [Enunciado e como cada exigência foi atendida](01_enunciado_e_atendimento.md)
2. [Ambiente, instalação e execução](02_ambiente_e_execucao.md)
3. [Base de dados (Flavia)](03_base_de_dados.md)
4. [Ruído](04_ruido.md)
5. [Filtragem, métricas e escolha do filtro](05_filtragem_e_metricas.md)
6. [Segmentação](06_segmentacao.md)
7. [Descritores](07_descritores.md)
8. [Classificação e gráfico de acurácia](08_classificacao.md)
9. [Modelo salvo e classificação de imagem nova](09_modelo_e_imagem_nova.md)
10. [Impacto do ruído e da filtragem (seção 5)](10_impacto_do_ruido.md)
11. [Arquivos gerados](11_arquivos_gerados.md)
12. [Decisões, mudanças, limitações e melhorias](12_decisoes_e_limitacoes.md)

Cada arquivo de etapa segue a mesma ordem: **como funciona** (a teoria, para o grupo saber explicar as funções
prontas, como pede a seção 10 do enunciado), **implementação** (funções e parâmetros do código) e
**resultados**.

## Estrutura do projeto

```
trabalho/
├── pipeline_pdi.py            código completo: uma função por etapa + main()
├── Trabalho_2.pdf             enunciado
├── requirements.txt           versões das bibliotecas (pip install -r requirements.txt)
├── dados/flavia/              301 imagens da Flavia usadas no trabalho (não vão no .zip)
├── amostras/                  3 imagens de cada espécie + LEIAME.txt com o link da base
├── imagens_novas/             4 imagens externas para a seção 4 + FONTES.txt (créditos)
├── modelo/modelo_final.joblib modelo treinado (Hu + SVM)
├── resultados/                figuras, tabelas e resumo dos parâmetros gerados pela pipeline
└── documentacao/              esta pasta
```

## Como rodar (resumo)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python pipeline_pdi.py
```

Os detalhes (Windows, versões testadas, opções `--classificar`, `--calibrar` e `--base`) estão em
[02_ambiente_e_execucao.md](02_ambiente_e_execucao.md).
