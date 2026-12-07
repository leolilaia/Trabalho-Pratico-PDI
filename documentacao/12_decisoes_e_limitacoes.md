# 12. Decisões, mudanças, limitações e melhorias

Este capítulo reúne o porquê de cada escolha, o que mudou durante o desenvolvimento, as limitações dos
resultados e as melhorias possíveis. Ele alimenta a conclusão do relatório, que pede "principais resultados,
limitações e melhorias possíveis" (seção 7 do enunciado), e ajuda a responder perguntas sobre o trabalho.

## 12.1 Decisões de projeto

As escolhas gerais seguem o exemplo de escopo da seção 11 do enunciado: base de folhas com 5 espécies, ruído
gaussiano com σ = 20, filtros de média, Non-Local Means e difusão anisotrópica, Otsu, HOG e Hu com SVM e Naive
Bayes. Foram acrescentados um descritor (LBP), um classificador (k-NN) e uma análise complementar de robustez.

### Base e pré-processamento

| Decisão | Motivo |
|---|---|
| **Flavia, 5 espécies** | Base pública e citável, com fotos padronizadas: uma folha por imagem, fundo claro e uniforme. Cada espécie tem de 56 a 66 imagens, acima das 30 exigidas, e as 5 têm formas bem diferentes entre si ([cap. 3](03_base_de_dados.md#33-espécies-usadas)) |
| **Tons de cinza** | Ruído, filtros, métricas, Otsu, HOG e LBP trabalham com um canal. A forma distingue melhor as espécies do que a cor, que é verde nas 5 e muda com a estação e a iluminação. Por exemplo, a folha de *Ginkgo* de outono usada no [cap. 9](09_modelo_e_imagem_nova.md#95-imagens-externas-usadas) é amarelo-alaranjada |
| **Completar até ficar quadrada antes de redimensionar** | As fotos são 1600×1200 (4:3). Redimensionar direto para um quadrado achataria a folha e mudaria a silhueta, que é justamente o que o Hu e o HOG descrevem |
| **Preencher com a cor do fundo (mediana da borda)** | As faixas acrescentadas ocupam 25% da imagem. Se fossem pretas, o Otsu as tomaria por folha |
| **256×256 pixels** | Guarda o contorno e as nervuras principais e deixa tudo rápido: a pipeline completa roda em ≈ 35 s, e a calibração testa 22 combinações de parâmetros em 60 imagens |
| **Redução com `INTER_AREA`** | É o método indicado pelo OpenCV para reduzir imagens: faz a média dos pixels de origem e evita serrilhado |
| **Leitura com `np.fromfile` + `cv2.imdecode`** | O `cv2.imread` não abre caminhos com acentos no Windows, e a pasta do projeto tem "4° período" e "Gráfica" no caminho |

### Ruído

| Decisão | Motivo |
|---|---|
| **Gaussiano aditivo, σ = 20** | Modelo clássico de ruído eletrônico de sensor e o valor do exemplo do enunciado. É forte o bastante para derrubar o SSIM de 1 para 0,35 e tornar a filtragem necessária ([cap. 4](04_ruido.md#43-efeito-medido)) |
| **Ruído aplicado depois do redimensionamento** | Se fosse aplicado na foto de 1600 pixels, o `INTER_AREA` faria a média de ≈ 6×6 pixels e o desvio-padrão do ruído cairia de 20 para ≈ 3. Aplicado depois, o σ = 20 vale na imagem que a pipeline realmente usa |
| **Soma em ponto flutuante, corte em [0, 255] e arredondamento** | Somar direto em `uint8` faria os valores "darem a volta" (250 + 10 viraria 4) e criaria pontos pretos no fundo branco |
| **Semente fixa (42)** | O mesmo ruído em todas as execuções, como pede a seção 6 do enunciado |

### Filtragem

| Decisão | Motivo |
|---|---|
| **Parâmetros escolhidos por calibração** | Com parâmetros arbitrários a comparação seria injusta, porque um filtro poderia perder só por estar mal ajustado. Cada filtro usa o valor de maior SSIM médio numa grade de parâmetros, e o SSIM é o critério principal do enunciado ([cap. 5](05_filtragem_e_metricas.md#52-calibração-dos-parâmetros)) |
| **Calibração em 60 imagens (as 12 primeiras de cada classe)** | Mantém a calibração rápida e cobre as 5 espécies. Algumas dessas imagens estão no conjunto de teste, mas a calibração só compara cada imagem filtrada com a sua original: não usa rótulos nem classificador. O enunciado proíbe usar o teste para treinar o classificador ou ajustar o normalizador, e nenhum dos dois acontece aqui |
| **Difusão de Perona–Malik implementada em NumPy** | O `opencv-python` e o scikit-image não trazem essa difusão (o `skimage.restoration` tem NLM, bilateral, variação total e wavelet). Existe uma versão no pacote extra `opencv-contrib-python`, que não é dependência do projeto. A implementação tem cerca de 10 linhas e deixa claro o papel de cada parâmetro |
| **Borda com `np.pad(mode="edge")` na difusão** | Replicar a borda dá diferença zero com o vizinho de fora, então não há fluxo para fora da imagem. Com `np.roll`, o pixel da borda trocaria intensidade com o lado oposto da imagem |
| **Métricas nas 301 imagens, com desvio-padrão amostral (`ddof = 1`)** | O enunciado pede todas as imagens. As 301 são uma amostra das folhas possíveis |
| **Regra de escolha: vence nas três métricas ou, senão, maior SSIM** | É a regra do enunciado, implementada em `escolher_melhor_filtro()`. O NLM venceu nas três |

### Segmentação e descritores

| Decisão | Motivo |
|---|---|
| **Usar a segmentação (opcional no enunciado)** | O Hu precisa de uma máscara, o LBP conta só os pixels da folha e o HOG usa o recorte da folha. Sem segmentação, os três descreveriam também o fundo |
| **Otsu com `THRESH_BINARY_INV`** | Folha escura sobre fundo claro dá um histograma com dois picos, o caso ideal do Otsu. O `INV` deixa a folha branca (255) na máscara |
| **Abertura e fechamento com elipse 5×5 e maior contorno preenchido** | Removem pontos soltos e fecham buracos (nervuras claras, reflexos). O maior contorno descarta o resto, como a régua de uma das imagens testadas no [cap. 9](09_modelo_e_imagem_nova.md#96-outros-testes-com-imagens-externas) |
| **Três descritores de natureza diferente** | HOG (estrutura dos gradientes), Hu (silhueta) e LBP (textura). O enunciado pede 2; o LBP entrou para ter um descritor de textura |
| **HOG sobre o recorte da folha, com fundo zerado, em 128×128** | Todos os vetores ficam com o mesmo tamanho, como exige o enunciado, e o descritor deixa de depender da posição e do tamanho da folha na foto |
| **Hu com −sinal(h)·log₁₀\|h\|** | Recomendação do enunciado: os 7 momentos vão de $10^{-1}$ a $10^{-17}$ e, sem o log, os menores seriam desprezados ([cap. 7](07_descritores.md#72-momentos-invariantes-de-hu)) |
| **Histograma do LBP só dentro da máscara** | O fundo branco é a maior parte da imagem e dominaria o histograma |

### Classificação e avaliação

| Decisão | Motivo |
|---|---|
| **Três classificadores: SVM (RBF), Naive Bayes gaussiano e k-NN** | Três ideias diferentes: margem máxima, modelo probabilístico e votação dos vizinhos. O enunciado pede 2 |
| **Hiperparâmetros fixos (C = 10, `gamma="scale"`, k = 5)** | Valores usuais, definidos antes de ver o teste. Ajustá-los exigiria uma busca com validação dentro do treino (ver [12.4](#124-melhorias-possíveis)) |
| **`StandardScaler` dentro de um `Pipeline`** | O normalizador é ajustado só com o treino, como exige o enunciado, e vai salvo junto com o SVM. Uma imagem nova recebe exatamente a mesma normalização ([cap. 8](08_classificacao.md#82-normalização-sem-vazamento-de-informação)) |
| **Uma única divisão estratificada 70/30, reaproveitada em tudo** | As 9 combinações e a seção 5 são avaliadas nas mesmas 91 imagens. As diferenças vêm do método, e não da sorte de cada divisão. Quanto os números mudariam com outra divisão é medido à parte, nas 20 divisões da análise de robustez |
| **Precisão, revocação e F1 macro** | As classes têm tamanhos parecidos (56 a 66 imagens), e a média macro dá o mesmo peso a cada espécie |
| **Melhor combinação pela acurácia, com desempate pelo F1** | Critério simples e explícito, e o Hu + SVM ficou sozinho no topo (100%). Nas 20 divisões, o HOG + SVM tem média maior (98,8% contra 96,7%), mas só o Hu + SVM se mantém com as folhas giradas, espelhadas e sem ruído, que é o caso de uma foto nova ([9.7](09_modelo_e_imagem_nova.md#97-condições-diferentes-das-do-treino)). Por isso a regra e o modelo salvo foram mantidos |
| **Seção 5 com os três filtros, e não só com o escolhido** | É o único jeito de responder à segunda pergunta do enunciado, sobre o filtro de melhor SSIM levar ou não à melhor classificação |
| **Validação cruzada de 5 partes dentro do treino, na seção 5** | Mede a variação da acurácia sem tocar nas imagens de teste ([cap. 10](10_impacto_do_ruido.md#106-cuidados-na-interpretação)) |
| **20 divisões treino/teste para as 9 combinações e para a seção 5 (análise complementar)** | Com 91 imagens de teste, uma diferença de 1 ou 2 imagens pode ser sorte da divisão. As 20 divisões (`StratifiedShuffleSplit`, semente 42; a primeira é a divisão da pipeline) dão a média, o desvio-padrão e a comparação divisão a divisão ([8.8](08_classificacao.md#88-robustez-as-9-combinações-em-20-divisões), [10.3](10_impacto_do_ruido.md#103-resultados)) |
| **Teste com imagens giradas, espelhadas e sem ruído (análise complementar)** | Uma foto nova pode estar em qualquer posição e não tem o ruído artificial. O teste mede, sem treinar de novo, se cada modelo continua funcionando nessas condições ([9.7](09_modelo_e_imagem_nova.md#97-condições-diferentes-das-do-treino)) |

### Modelo salvo e código

| Decisão | Motivo |
|---|---|
| **Parâmetros de todas as etapas gravados dentro do `.joblib`** | `classificar_imagem()` repete o pré-processamento, o filtro, a segmentação e o descritor com os valores do treino, mesmo que alguém mude o código depois |
| **A imagem nova passa pelo filtro, mas não recebe ruído** | O ruído é parte do experimento, não algo que se aplica a uma foto real. Com o Hu + SVM, uma foto limpa passa pelo NLM sem prejuízo: as 91 imagens de teste sem ruído (100%), as 15 amostras da base e 10 das 11 imagens externas são classificadas corretamente. Isso não vale para qualquer descritor: o LBP + SVM, treinado com imagens com ruído, acerta só 18,7% das imagens de teste sem ruído ([9.7](09_modelo_e_imagem_nova.md#97-condições-diferentes-das-do-treino)) |
| **Versão do scikit-learn gravada no modelo** | O scikit-learn avisa quando um modelo é carregado com outra versão, e a versão gravada diz qual instalar |
| **Um único `.py`, com as funções sugeridas pelo enunciado e um dicionário `PARAMETROS`** | Atende à seção 6 do enunciado. Todos os valores ajustáveis ficam num só lugar, e o resumo de `parametros_usados.txt` sai desse dicionário |
| **CSV em UTF-8 com BOM** | O Excel abre os acentos corretamente |
| **Figuras no tamanho do relatório IEEE, a 300 dpi** | Cada figura é gerada com a largura de uma coluna (3,5 polegadas) ou da página (7,16 polegadas) e textos de 7 a 8 pt. No relatório ela entra sem redução, e as letras ficam legíveis ([cap. 11](11_arquivos_gerados.md)) |
| **`requirements.txt` com as versões fixadas** | Qualquer pessoa instala as versões testadas com um comando, e o modelo salvo é carregado com a mesma versão do scikit-learn com que foi treinado ([cap. 2](02_ambiente_e_execucao.md#22-instalação)) |
| **Cores dos gráficos de uma paleta testada para daltonismo** | Azul, laranja e verde distinguíveis com os tipos comuns de daltonismo. Os textos ficam em cinza-escuro, e cada barra tem o valor escrito em cima, então a leitura não depende só da cor |

## 12.2 O que mudou durante o desenvolvimento

- **Parâmetros dos filtros.** O plano inicial usava a média 3×3. A calibração mostrou que, na média, janelas
  maiores aumentam o SSIM até 7×7 (de 0,786 para 0,881), enquanto o PSNR cai desde a 3×3 (de 28,70 para
  27,47 dB). Pelo critério do enunciado, a média ficou 7×7. No NLM, o maior SSIM veio com h = 18. A
  calibração pode ser refeita com `--calibrar`.
- **Mais combinações.** O LBP e o k-NN estavam no plano como opcionais e foram incluídos, totalizando 9
  combinações de descritor e classificador.
- **Validação cruzada na seção 5.** As diferenças entre as versões da base ficaram em 1 a 4 imagens de teste.
  Por isso foi acrescentada uma coluna de validação cruzada dentro do treino, que mostra uma variação de ≈ 3
  pontos.
- **Imagens novas.** A demonstração da seção 4 usava inicialmente uma imagem de teste por classe. Como o grupo
  não tem como fotografar as espécies, foram buscadas imagens no Wikimedia Commons. Só havia imagens
  adequadas (folha isolada, fundo liso) de *Ginkgo* e *Acer*. Foram testadas 11 e escolhidas 4. O único erro
  entre as 11 está documentado no [cap. 9](09_modelo_e_imagem_nova.md#96-outros-testes-com-imagens-externas).
- **Análise de robustez (04/12/2026).** Para saber se os 100% do Hu + SVM e as diferenças da seção 5 se
  mantinham com outra divisão treino/teste, a pipeline ganhou uma etapa 11: as 20 divisões treino/teste e o
  teste com imagens giradas, espelhadas e sem ruído. Nas imagens da Flavia, o HOG + SVM tem média um pouco
  maior, mas só o Hu + SVM se mantém fora das condições da Flavia. Na seção 5, a filtragem ajuda em 13 a 16 das
  20 divisões, com +1,5 a +1,7 ponto. O modelo salvo continua sendo o Hu + SVM.
- **Figuras para o modelo IEEE (04/12/2026).** As figuras passaram de 200 para 300 dpi e foram geradas na
  largura de uma coluna ou da página, com textos de 7 a 8 pt. A legenda dos gráficos foi para baixo, e a figura
  da seção 5 virou um gráfico de pontos com a divisão da pipeline e a média nas 20 divisões.
- **`requirements.txt` (04/12/2026).** As versões testadas das bibliotecas foram fixadas num arquivo de
  instalação.

## 12.3 Limitações

**Da avaliação**

- **O conjunto de teste é pequeno.** São 91 imagens, e cada erro vale 1,1 ponto percentual. Os 100% de Hu + SVM
  significam 91 acertos em 91, não um modelo perfeito.
- **A estimativa da divisão da pipeline é otimista.** A melhor das 9 combinações foi escolhida olhando o
  próprio teste, e essa divisão foi favorável ao Hu. Nas 20 divisões, o Hu + SVM tem 96,7% ± 1,9 (de 93,4% a
  100%), e a validação cruzada no treino dá 95,2% ± 3,4. São esses os números realistas para citar
  ([8.8](08_classificacao.md#88-robustez-as-9-combinações-em-20-divisões)).
- **Nas imagens da Flavia, o Hu + SVM não é a combinação de maior média.** O HOG + SVM tem 98,8% ± 1,1 nas 20
  divisões e ganha do Hu + SVM em 13 delas. A regra da pipeline (maior acurácia no teste) escolheu o Hu + SVM,
  e a análise de robustez justifica mantê-lo, mas por outro motivo: a robustez à posição da folha e à ausência
  do ruído ([9.7](09_modelo_e_imagem_nova.md#97-condições-diferentes-das-do-treino)), e não a acurácia na Flavia.
- **Os hiperparâmetros não foram ajustados** (C = 10, k = 5). Outras combinações talvez melhorassem com
  ajuste, principalmente as de LBP.

**Da base e do método**

- **A base é controlada.** Fundo claro e uniforme, uma folha por foto e sem sombra: é isso que faz o Otsu
  funcionar. Fotos de campo, com grama ao fundo, várias folhas ou sombras, quebrariam a segmentação, e com
  ela o Hu.
- **O Hu depende só da silhueta.** Pecíolo grosso, recorte atípico, folha rasgada ou dobrada mudam a previsão,
  como no erro da imagem Gingko2.jpg ([cap. 9](09_modelo_e_imagem_nova.md#96-outros-testes-com-imagens-externas)).
  Espécies diferentes com silhuetas parecidas seriam confundidas: os 3 erros do Hu + k-NN e o erro das imagens
  originais na seção 5 já são confusões entre *Ginkgo* e *Lagerstroemia*
  ([cap. 8](08_classificacao.md#erros-de-cada-combinação-lidos-das-matrizes-de-confusão)).
- **São só 5 espécies, de formas bem diferentes.** O problema é bem mais fácil que o da Flavia completa (32
  espécies). Com mais espécies, 7 números de silhueta provavelmente não bastariam.
- **A cor não foi usada.** Para estas 5 espécies não fez falta, mas poderia ajudar a separar espécies de
  formas parecidas.
- **O HOG não é invariante à rotação.** Funciona na Flavia porque as folhas de cada espécie estão em posições
  parecidas. Com as imagens de teste giradas 90°, o HOG + SVM classificou todas como *Acer palmatum* (18,7%), e
  com elas espelhadas acertou 50,5% ([9.7](09_modelo_e_imagem_nova.md#97-condições-diferentes-das-do-treino)). Nas imagens
  externas, acertou 6 de 11, contra 10 do Hu + SVM.
- **O LBP perde informação com a filtragem.** O NLM apaga boa parte da textura fina junto com o ruído
  ([cap. 7](07_descritores.md#73-lbp-local-binary-patterns)). O resultado do LBP reflete o descritor e também o
  filtro escolhido. E ele depende do ruído: treinado com imagens com ruído e filtradas, o LBP + SVM classifica
  todas as imagens de teste sem ruído como *Acer palmatum* (18,7%). Parte do que ele aprende é o ruído que sobra
  depois do filtro ([cap. 7](07_descritores.md#limitação-observada)).
- **Um só tipo e nível de ruído.** O enunciado deixa outros níveis como opcionais. Além disso, a calibração e as
  métricas usam a imagem limpa como referência, o que só é possível porque o ruído é sintético. Numa foto real
  não existe essa referência.

**Da demonstração com imagens novas**

- **As imagens externas cobrem só *Ginkgo* e *Acer*.** As outras três espécies não foram testadas com imagens
  de fora da Flavia.
- **As 4 imagens da figura foram escolhidas entre 11 testadas.** O resultado honesto dos testes externos é 10
  acertos em 11, e não 4 em 4. Vale citar isso no relatório.

## 12.4 Melhorias possíveis

1. **Escolher o modelo sem usar o teste.** A pipeline já mede a variação em 20 divisões, mas ainda escolhe a
   melhor combinação pela divisão da pipeline. Com validação cruzada aninhada, a escolha da combinação (e o
   ajuste de hiperparâmetros) seria feita só dentro do treino, e a estimativa final não teria o viés da escolha.
2. **Ajuste de hiperparâmetros** com `GridSearchCV` dentro do treino: C e gamma do SVM, k do k-NN.
3. **Combinar descritores.** Por exemplo, Hu com medidas simples de forma (razão de aspecto, solidez,
   circularidade), descritores de Fourier do contorno ou Hu com HOG.
4. **Segmentação mais robusta para fotos reais.** Remover o pecíolo, com uma abertura maior (cuidando para não
   arredondar as pontas finas dos lobos) ou pela largura ao longo do contorno. Para fundos não uniformes,
   GrabCut ou limiar adaptativo.
5. **Aumento de dados** (rotação, espelhamento, escala) no treino, para o HOG depender menos da orientação. O
   teste da [9.7](09_modelo_e_imagem_nova.md#97-condições-diferentes-das-do-treino) mostra o tamanho do problema: 18,7% com a
   folha girada 90°.
6. **Treinar com imagens com e sem ruído juntas,** para descritores de textura como o LBP não dependerem do
   nível de ruído (o LBP + SVM atual cai para 18,7% em imagens sem ruído).
7. **Outros níveis e tipos de ruído** (σ = 10, 30 e 40; sal e pimenta; *speckle*), para ver em que ponto a
   segmentação deixa de funcionar e o filtro passa a fazer diferença maior.
8. **Mais espécies da Flavia,** até as 32, para testar se o Hu continua suficiente ou se é preciso combinar
   descritores.
9. **Fotos próprias das 5 espécies,** sobre papel branco, para testar o modelo de verdade fora da base
   ([dicas no cap. 9](09_modelo_e_imagem_nova.md#98-dicas-para-fotografar-folhas-próprias)).

## 12.5 Resumo para a conclusão do relatório

1. O Non-Local Means foi o melhor filtro nas três métricas e levou o SSIM médio de 0,35 (com ruído) para 0,94.
2. A melhor combinação foi Hu + SVM, com 100% no teste (91 imagens), seguida de HOG + SVM e HOG + k-NN,
   com 98,9%. O LBP ficou entre 81% e 86%, porque a textura fina se perde na filtragem. Em 20 divisões
   treino/teste, o HOG + SVM tem a maior média (98,8% ± 1,1), e o Hu + SVM fica em 96,7% ± 1,9.
3. O ruído afetou pouco o Hu + SVM (98,9% → 95,6%), porque o descritor depende só da silhueta e a segmentação
   resistiu. A filtragem recuperou a acurácia (100% com NLM; +1,7 ponto em média nas 20 divisões, melhor em 15
   delas), e o filtro de maior SSIM também deu a maior acurácia, embora os três filtros fiquem próximos.
4. Com as imagens de teste giradas, espelhadas ou sem ruído, só o Hu + SVM manteve 100%: o HOG + SVM caiu para
   18,7% com a folha girada 90°, e o LBP + SVM, para 18,7% sem ruído. Por isso o Hu + SVM é o modelo salvo, e
   ele acertou 10 de 11 imagens externas.
5. Limitações principais: teste pequeno com escolha otimista (Hu + SVM: 96,7% ± 1,9 em 20 divisões), base com
   fundo controlado e dependência da silhueta. Melhorias principais: escolha do modelo com validação cruzada
   aninhada, descritores combinados e segmentação mais robusta.
