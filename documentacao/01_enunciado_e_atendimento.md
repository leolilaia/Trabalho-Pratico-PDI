# 1. Enunciado e como cada exigência foi atendida

O enunciado ([`Trabalho_2.pdf`](../Trabalho_2.pdf)) pede uma pipeline de classificação de imagens em Python,
em que a saída de cada etapa é a entrada da seguinte, nesta ordem:

> Base de dados → Ruído → Filtragem → Segmentação (opcional) → Descritores → Classificação → Gráfico de acurácia

Além disso, pede a classificação de uma imagem nova com o modelo salvo (seção 4) e a análise do impacto do
ruído e da filtragem (seção 5). As tabelas abaixo cruzam cada exigência com o que foi implementado.

## 1.1 Exigências das seções 2 a 6

| Exigência do enunciado | O que foi feito | Onde está |
|---|---|---|
| Base pública com ≥ 3 classes e ≥ 30 imagens por classe | Flavia, 5 classes, de 56 a 66 imagens por classe (301 no total). A pipeline para com erro se alguma classe tiver menos de 30 | `carregar_base()` · [cap. 3](03_base_de_dados.md) |
| Informar nome, link, referência, nº de classes, imagens por classe, resolução e formato | Está no topo do `.py`, no [`LEIAME.txt`](../amostras/LEIAME.txt) e em [`parametros_usados.txt`](../resultados/parametros_usados.txt) | [cap. 3](03_base_de_dados.md) |
| 1 modelo de ruído, em todas as imagens, com um único nível e parâmetros informados | Gaussiano aditivo, média 0, σ = 20, semente 42, nas 301 imagens | `aplicar_ruido()` · [cap. 4](04_ruido.md) |
| Exemplos de imagens antes e depois do ruído | Uma imagem por espécie, original × com ruído | [`exemplos_ruido.png`](../resultados/exemplos_ruido.png) |
| ≥ 3 filtros, com os parâmetros informados | Média 7×7; Non-Local Means (h = 18, patch 7×7, busca 21×21); difusão anisotrópica (15 iterações, κ = 40, γ = 0,2) | `aplicar_filtros()` · [cap. 5](05_filtragem_e_metricas.md) |
| MSE, PSNR e SSIM contra a original sem ruído, em todas as imagens, com média e desvio-padrão em tabela | 301 imagens × 4 versões (com ruído e os 3 filtros), média ± desvio-padrão amostral | `calcular_metricas()`, `salvar_tabela_metricas()` · [`tabela_filtros.csv`](../resultados/tabela_filtros.csv) |
| Escolher o filtro com os melhores resultados; se as métricas discordarem, usar o SSIM e justificar | Regra implementada: se um filtro vence nas três métricas é ele, senão vale o maior SSIM. O Non-Local Means venceu nas três | `escolher_melhor_filtro()` |
| Só as imagens com o filtro escolhido seguem adiante | `imagens = filtradas[nome_filtro]` em `main()`; segmentação e descritores usam só essas imagens | `main()` |
| Segmentação (opcional), com exemplos das máscaras | Otsu + abertura e fechamento + maior contorno preenchido | `segmentar()` · [cap. 6](06_segmentacao.md) · [`mascaras.png`](../resultados/mascaras.png) |
| ≥ 2 tipos de descritores, com o tamanho de cada vetor | 3 tipos: HOG (1764 valores), Hu (7) e LBP (10). O HOG é calculado sobre recortes de mesmo tamanho; o Hu usa −sinal(h)·log₁₀\|h\| | `extrair_descritores()` · [cap. 7](07_descritores.md) |
| Divisão treino/teste estratificada (ex.: 70/30) | 70/30 estratificada, `random_state = 42`: 210 imagens de treino e 91 de teste | `dividir_treino_teste()` · [cap. 8](08_classificacao.md) |
| ≥ 2 classificadores | 3: SVM (kernel RBF), Naive Bayes gaussiano e k-NN (k = 5) | `treinar_classificadores()` |
| Normalizador ajustado só com o treino | `StandardScaler` dentro de um `Pipeline` do scikit-learn: o `fit` só vê o treino | `criar_modelo()` |
| Acurácia, precisão, revocação, F1 e matriz de confusão no teste | Para as 9 combinações de descritor e classificador | [`metricas_classificacao.csv`](../resultados/metricas_classificacao.csv), [`relatorios_por_classe.txt`](../resultados/relatorios_por_classe.txt), [`matrizes_confusao.png`](../resultados/matrizes_confusao.png) |
| CNN não pode ser o classificador principal | Só classificadores clássicos sobre descritores | — |
| Gráfico de barras com título, eixos identificados e o valor de cada barra | Barras agrupadas por descritor, uma cor por classificador, valor em cima de cada barra | `plotar_acuracia()` · [`grafico_acuracia.png`](../resultados/grafico_acuracia.png) |
| Classificador salvo (joblib ou pickle) com tudo o que foi ajustado no treino | `Pipeline` ajustado (normalizador + SVM), mais descritor, filtro, classes e todos os parâmetros, num `.joblib` | `salvar_modelo()` · [cap. 9](09_modelo_e_imagem_nova.md) |
| Função `classificar_imagem(caminho)` que devolve a classe prevista | Implementada com esse nome; também pode ser chamada pela linha de comando com `--classificar` | `classificar_imagem()` |
| Imagem nova passa pelas mesmas etapas e parâmetros, e o classificador não é treinado de novo | Usa os parâmetros gravados dentro do próprio modelo; só carrega o arquivo e chama `predict` | `processar_imagem_nova()` |
| Resultado para pelo menos uma imagem que não pertence à base de treino | 4 imagens do Wikimedia Commons (de fora da Flavia), todas classificadas corretamente | [`classificacao_imagem_nova.png`](../resultados/classificacao_imagem_nova.png) |
| Seção 5: melhor combinação em (a) originais, (b) com ruído e (c) filtradas; comparar e discutir | Hu + SVM nas três versões (em c, com cada um dos 3 filtros), mesma divisão treino/teste, mais validação cruzada dentro do treino e média em 20 divisões treino/teste | `analisar_impacto_ruido()` · [cap. 10](10_impacto_do_ruido.md) |
| Um único `.py`, uma função por etapa e `main()` chamando as etapas na ordem | Todas as funções sugeridas existem com o mesmo nome: `carregar_base()`, `aplicar_ruido()`, `aplicar_filtros()`, `calcular_metricas()`, `segmentar()`, `extrair_descritores()`, `treinar_classificadores()`, `plotar_acuracia()` e `classificar_imagem()` | [`pipeline_pdi.py`](../pipeline_pdi.py) |
| Comentário no início com as bibliotecas e como executar | Docstring no topo do arquivo, com versões, instalação, link e citação da base e comandos. As versões também estão em [`requirements.txt`](../requirements.txt) | topo do `pipeline_pdi.py` |
| Só as bibliotecas permitidas | OpenCV, NumPy, scikit-image, scikit-learn e Matplotlib, além do joblib (dependência do scikit-learn, sugerido na seção 4) e da biblioteca padrão do Python | — |
| Nomes claros, comentários e semente fixa | Nomes em português, docstring em cada função e `SEED = 42` no ruído, na divisão treino/teste, na validação cruzada, nas 20 divisões da análise de robustez e no SVM | — |

**Além do que o enunciado pede**, a pipeline termina com uma análise complementar de robustez (etapa 11 do
`main()`): as 9 combinações e a seção 5 avaliadas em 20 divisões treino/teste
([8.8](08_classificacao.md#88-robustez-as-9-combinações-em-20-divisões) e
[10.3](10_impacto_do_ruido.md#103-resultados)), e os modelos com SVM testados com as imagens de teste giradas,
espelhadas e sem ruído ([9.7](09_modelo_e_imagem_nova.md#97-condições-diferentes-das-do-treino)). Ela mostra o
quanto os números dependem da divisão treino/teste e justifica a escolha do modelo salvo.

## 1.2 Orientações gerais (seção 10)

- **Funções prontas podem ser usadas, mas o grupo deve saber explicar como funcionam.** Cada capítulo desta
  documentação tem uma parte "Como funciona" para os métodos usados: `cv2.fastNlMeansDenoising`,
  `cv2.threshold` com Otsu, `skimage.feature.hog`, `cv2.HuMoments`, `local_binary_pattern` e os
  classificadores do scikit-learn. A difusão anisotrópica não usa função pronta: foi implementada em NumPy.
- **As imagens de teste não podem treinar o classificador nem ajustar o normalizador.** O normalizador fica
  dentro do `Pipeline`, e a divisão treino/teste é feita uma única vez e reaproveitada em tudo (comparação dos
  classificadores e seção 5). A validação cruzada da seção 5 roda só dentro do treino. Nas 20 divisões da análise de robustez, o
  normalizador e o classificador são ajustados de novo com o treino de cada divisão e testados só nas imagens de
  teste daquela divisão.
- **Citar todas as fontes externas.** A Flavia é citada no topo do `.py`, no `LEIAME.txt` e em
  `parametros_usados.txt`. As imagens externas têm autor, licença e link em
  [`imagens_novas/FONTES.txt`](../imagens_novas/FONTES.txt). No relatório, as duas fontes também precisam
  aparecer nas referências.

## 1.3 Critérios de avaliação (seção 9)

| Critério | Peso | Onde está nesta documentação |
|---|---|---|
| Escolha da base de dados e aplicação do ruído | 10% | [cap. 3](03_base_de_dados.md) e [cap. 4](04_ruido.md) |
| Filtragem e escolha do filtro com MSE, PSNR e SSIM | 20% | [cap. 5](05_filtragem_e_metricas.md) |
| Segmentação (quando usada) e descritores | 20% | [cap. 6](06_segmentacao.md) e [cap. 7](07_descritores.md) |
| Classificação, métricas e gráfico de acurácia | 25% | [cap. 8](08_classificacao.md) |
| Classificação de imagem nova e análise da seção 5 | 10% | [cap. 9](09_modelo_e_imagem_nova.md) e [cap. 10](10_impacto_do_ruido.md) |
| Organização do código e relatório no padrão IEEE | 15% | código: [cap. 2](02_ambiente_e_execucao.md) e [cap. 12](12_decisoes_e_limitacoes.md); relatório: a cargo do grupo |

## 1.4 Checklist de entrega (seção 12)

- [x] Base pública com pelo menos 3 classes e 30 imagens por classe, com a fonte citada
- [x] 1 modelo de ruído aplicado a todas as imagens, com os parâmetros informados
- [x] 3 filtros comparados com MSE, PSNR e SSIM, com tabela e escolha justificada
- [x] Segmentação com exemplos das máscaras
- [x] 2 tipos de descritores com o tamanho de cada vetor (foram usados 3)
- [x] 2 classificadores com métricas e matriz de confusão (foram usados 3)
- [x] Gráfico de barras da acurácia
- [x] Comparação entre imagens originais, com ruído e filtradas (seção 5)
- [x] Função `classificar_imagem()` e modelo salvo
- [x] Código em um único `.py`, com uma função por etapa, executando do zero (última execução completa em
      04/12/2026, em 34 s, sem erros)
- [ ] Relatório em PDF, em português, no padrão IEEE, com 4 a 6 páginas: **a cargo do grupo**
- [ ] Grupo com até 4 pessoas, com todos os nomes no relatório e no nome do `.zip`: **a cargo do grupo**
- [ ] Arquivo `.zip` enviado pelo SIGAA até 09/12/2026 às 13:00: **a cargo do grupo** (sugestão de conteúdo
      em [cap. 11](11_arquivos_gerados.md#118-sugestão-de-conteúdo-do-zip))
