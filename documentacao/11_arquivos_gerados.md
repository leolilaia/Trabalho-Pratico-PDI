# 11. Arquivos gerados

A execução completa (`.venv/bin/python pipeline_pdi.py`) recria todos os arquivos de `resultados/` (exceto
`calibracao_filtros.csv`, que só é gerado pela opção `--calibrar`) e o modelo em `modelo/`. As tabelas são CSV
em UTF-8 com BOM (`utf-8-sig`), para o Excel abrir os acentos corretamente.

As figuras são PNG a 300 dpi, já no tamanho em que entram no relatório no modelo IEEE de duas colunas:
**3,5 polegadas** de largura (uma coluna) ou **7,16 polegadas** (a largura da página), com textos de 7 a 8 pt.
Assim, elas entram no relatório sem redução, e as letras ficam legíveis. No LaTeX, use
`\includegraphics[width=\columnwidth]{...}` dentro de `figure` para as de uma coluna e
`\includegraphics[width=\textwidth]{...}` dentro de `figure*` para as da largura da página. No Word, basta
inserir a imagem sem redimensionar: o arquivo informa os 300 dpi, e ela já entra com a largura certa.

## 11.1 Figuras (`resultados/`)

| Arquivo | Gerado por | Largura | Conteúdo |
|---|---|---|---|
| [`exemplos_ruido.png`](../resultados/exemplos_ruido.png) | `figura_ruido()` | página | uma imagem por espécie: original (em cima) e com ruído σ = 20 (embaixo) |
| [`comparacao_filtros.png`](../resultados/comparacao_filtros.png) | `figura_filtros()` | página | *Acer palmatum* 1268: original, com ruído e os 3 filtros, com SSIM no título e detalhe ampliado embaixo |
| [`mascaras.png`](../resultados/mascaras.png) | `figura_mascaras()` | página | uma imagem por espécie: filtrada com o contorno da máscara (em cima) e a máscara (embaixo) |
| [`matrizes_confusao.png`](../resultados/matrizes_confusao.png) | `figura_matrizes_confusao()` | página | as 9 matrizes de confusão numa grade (linhas = descritores, colunas = classificadores); 7,35 polegadas de altura |
| [`matrizes_confusao/`](../resultados/matrizes_confusao/) (9 PNG) | `figura_matrizes_confusao()` | coluna | uma matriz por arquivo: `HOG_SVM.png`, `HOG_Naive_Bayes.png`, `HOG_k-NN.png`, `Hu_SVM.png`, `Hu_Naive_Bayes.png`, `Hu_k-NN.png`, `LBP_SVM.png`, `LBP_Naive_Bayes.png`, `LBP_k-NN.png` |
| [`grafico_acuracia.png`](../resultados/grafico_acuracia.png) | `plotar_acuracia()` | coluna | barras agrupadas com a acurácia das 9 combinações |
| [`classificacao_imagem_nova.png`](../resultados/classificacao_imagem_nova.png) | `demonstrar_classificacao()` | página (com 4 ou mais imagens) | imagens de `imagens_novas/` (ou uma de teste por classe, se a pasta estiver vazia) com máscara e classe prevista |
| [`analise_ruido.png`](../resultados/analise_ruido.png) | `analisar_impacto_ruido()` | coluna | gráfico de pontos: acurácia de Hu + SVM nas versões (a), (b) e (c) da base, na divisão da pipeline e em média nas 20 divisões (± desvio-padrão) |
| [`robustez_combinacoes.png`](../resultados/robustez_combinacoes.png) | `avaliar_robustez()` | coluna | gráfico de pontos: acurácia das 9 combinações na divisão da pipeline e em média nas 20 divisões (± desvio-padrão) |
| [`teste_condicoes.png`](../resultados/teste_condicoes.png) | `figura_condicoes()` | coluna | barras: acurácia dos 3 modelos com SVM nas imagens de teste como estão, giradas 90° e 180°, espelhadas e sem ruído |

## 11.2 Tabelas e textos (`resultados/`)

| Arquivo | Gerado por | Conteúdo |
|---|---|---|
| [`tabela_filtros.csv`](../resultados/tabela_filtros.csv) | `salvar_tabela_metricas()` | MSE, PSNR e SSIM (média ± desvio-padrão) da imagem com ruído e dos 3 filtros, no formato do enunciado |
| [`calibracao_filtros.csv`](../resultados/calibracao_filtros.csv) | `calibrar_filtros()` (`--calibrar`) | grade de parâmetros dos filtros com SSIM e PSNR médios em 60 imagens |
| [`metricas_classificacao.csv`](../resultados/metricas_classificacao.csv) | `salvar_metricas_classificacao()` | acurácia, precisão, revocação e F1 (macro) das 9 combinações |
| [`relatorios_por_classe.txt`](../resultados/relatorios_por_classe.txt) | `salvar_metricas_classificacao()` | precisão, revocação e F1 de cada classe, para cada combinação (`classification_report`) |
| [`analise_ruido.csv`](../resultados/analise_ruido.csv) | `analisar_impacto_ruido()` | SSIM médio, acurácia no teste, validação cruzada no treino, média em 20 divisões e comparação com a versão (b) divisão a divisão, para cada versão da base |
| [`robustez_combinacoes.csv`](../resultados/robustez_combinacoes.csv) | `avaliar_robustez()` | acurácia no teste, validação cruzada no treino, média ± desvio-padrão e mínimo–máximo em 20 divisões, para as 9 combinações |
| [`teste_condicoes.csv`](../resultados/teste_condicoes.csv) | `testar_condicoes()` | acurácia dos 3 modelos com SVM nas imagens de teste como estão, giradas 90° e 180°, espelhadas e sem ruído |
| [`parametros_usados.txt`](../resultados/parametros_usados.txt) | `salvar_parametros()` | resumo de todos os parâmetros, etapa por etapa (base, ruído, filtros, segmentação, descritores, classificação e robustez) |

## 11.3 Modelo (`modelo/`)

| Arquivo | Conteúdo |
|---|---|
| `modelo_final.joblib` (6,9 KB) | `Pipeline` ajustado (StandardScaler + SVM), descritor, filtro, classes, parâmetros, acurácia e versão do scikit-learn ([cap. 9](09_modelo_e_imagem_nova.md#91-o-que-é-salvo)) |

## 11.4 Imagens novas (`imagens_novas/`)

| Arquivo | Conteúdo |
|---|---|
| `Ginkgo_biloba_1.jpg`, `Ginkgo_biloba_2.jpg` | imagens originais do Wikimedia Commons |
| `Acer_palmatum_1.png`, `Acer_palmatum_2.png` | recortes de uma imagem do Wikimedia Commons |
| [`FONTES.txt`](../imagens_novas/FONTES.txt) | autor, licença, link e alteração de cada imagem, e frase de crédito para o relatório |

## 11.5 Amostras da base (`amostras/`)

15 imagens da Flavia (3 por espécie, numa subpasta por espécie) e o [`LEIAME.txt`](../amostras/LEIAME.txt) com
o link da base completa, as faixas de arquivos, a referência e como testar o modelo sem baixar a base.

## 11.6 Documentação e instalação

- [`documentacao/`](README.md): esta pasta, com o `README.md` (índice e resumo) e os capítulos de 01 a 12.
- [`requirements.txt`](../requirements.txt): as versões testadas das bibliotecas, para instalar com
  `pip install -r requirements.txt` ([cap. 2](02_ambiente_e_execucao.md#22-instalação)). Não é gerado pela
  pipeline.

## 11.7 O que usar em cada seção do relatório

A seção 7 do enunciado lista o conteúdo mínimo do relatório. Onde está cada parte:

| Seção do relatório | Arquivos que alimentam | Capítulos desta documentação |
|---|---|---|
| Resumo e palavras-chave | — | [README](README.md#resultados-principais), [12.5](12_decisoes_e_limitacoes.md#125-resumo-para-a-conclusão-do-relatório) |
| Introdução (problema, objetivo, base) | `parametros_usados.txt`, `amostras/LEIAME.txt` | [3](03_base_de_dados.md) |
| Fundamentação teórica | — | partes "Como funciona" de [4](04_ruido.md) a [8](08_classificacao.md) |
| Metodologia (pipeline e parâmetros) | `parametros_usados.txt`, `calibracao_filtros.csv` | [3](03_base_de_dados.md) a [9](09_modelo_e_imagem_nova.md) |
| Resultados: imagens com ruído e filtradas | `exemplos_ruido.png`, `comparacao_filtros.png` | [4](04_ruido.md), [5](05_filtragem_e_metricas.md) |
| Resultados: tabela MSE/PSNR/SSIM | `tabela_filtros.csv` | [5](05_filtragem_e_metricas.md) |
| Resultados: máscaras | `mascaras.png` | [6](06_segmentacao.md) |
| Resultados: métricas e matrizes de confusão | `metricas_classificacao.csv`, `relatorios_por_classe.txt`, `matrizes_confusao.png` ou PNGs individuais | [8](08_classificacao.md) |
| Resultados: gráfico de acurácia | `grafico_acuracia.png` | [8](08_classificacao.md) |
| Resultados: análise da seção 5 | `analise_ruido.csv`, `analise_ruido.png` | [10](10_impacto_do_ruido.md) |
| Resultados: imagem nova classificada | `classificacao_imagem_nova.png`, `imagens_novas/FONTES.txt` | [9](09_modelo_e_imagem_nova.md) |
| Resultados: robustez (opcional, além do enunciado) | `robustez_combinacoes.csv` e `.png`, `teste_condicoes.csv` e `.png` | [8.8](08_classificacao.md#88-robustez-as-9-combinações-em-20-divisões), [9.7](09_modelo_e_imagem_nova.md#97-condições-diferentes-das-do-treino) |
| Conclusão (resultados, limitações, melhorias) | — | [10](10_impacto_do_ruido.md#107-resumo-para-o-relatório), [12](12_decisoes_e_limitacoes.md) |
| Referências | Flavia (Wu et al., 2007) e imagens do Wikimedia Commons | [3](03_base_de_dados.md#31-a-base), [9](09_modelo_e_imagem_nova.md#95-imagens-externas-usadas) |

**Para caber em 4 a 6 páginas.** O enunciado pede, nos resultados, imagens com ruído e filtradas, a tabela de
MSE/PSNR/SSIM, as máscaras, as métricas e matrizes de confusão, o gráfico de acurácia, a análise da seção 5 e a
imagem nova classificada. Uma seleção que cobre tudo isso:

- **Largura da página:** `comparacao_filtros.png` (com ruído e os 3 filtros; o `exemplos_ruido.png` fica
  opcional), `mascaras.png` e `classificacao_imagem_nova.png`.
- **Uma coluna:** `grafico_acuracia.png` e `analise_ruido.png` (ou só a tabela da seção 5).
- **Tabelas:** MSE/PSNR/SSIM (`tabela_filtros.csv`), métricas das 9 combinações
  (`metricas_classificacao.csv`) e seção 5 (`analise_ruido.csv`).
- **Matrizes de confusão:** o enunciado pede a de cada classificador. A grade com as 9 ocupa cerca de 3/4 de
  página. Se faltar espaço, use as matrizes individuais do melhor descritor, uma por classificador
  (`Hu_SVM.png`, `Hu_Naive_Bayes.png` e `Hu_k-NN.png`, uma coluna cada).
- **Se sobrar espaço:** `robustez_combinacoes.png` e `teste_condicoes.png` (uma coluna cada), que sustentam a
  discussão sobre a escolha do modelo salvo.

## 11.8 Sugestão de conteúdo do .zip

A seção 8 do enunciado pede um `.zip` com o nome dos integrantes (ex.: `TP_PDI_Ana_Bruno_Carla.zip`) contendo
o `.py`, o modelo, algumas imagens da base com o link da base completa e o relatório em PDF:

```
TP_PDI_<nomes>.zip
├── pipeline_pdi.py              59 KB
├── requirements.txt            0,4 KB   (versões das bibliotecas)
├── modelo/modelo_final.joblib    7 KB
├── amostras/                   7,8 MB   (15 imagens + LEIAME.txt com o link da base)
├── imagens_novas/              784 KB   (opcional: imagens da seção 4 + FONTES.txt)
├── resultados/                 3,1 MB   (opcional: figuras e tabelas)
├── documentacao/               160 KB   (opcional: esta pasta)
└── relatorio.pdf                        (a cargo do grupo)
```

**Não incluir:** `dados/` (a base inteira, 168 MB; o enunciado proíbe), `.venv/` (ambiente virtual, que é
recriado pela instalação) e `__pycache__/` (arquivos temporários do Python).

Antes de enviar, o enunciado pede para executar o código do zero. Por exemplo: apagar `resultados/` e
`modelo/`, rodar `.venv/bin/python pipeline_pdi.py` (≈ 35 s) e conferir se tudo foi recriado. A
`calibracao_filtros.csv` só volta com `.venv/bin/python pipeline_pdi.py --calibrar`; guarde uma cópia antes de
apagar a pasta, ou rode também essa opção.
