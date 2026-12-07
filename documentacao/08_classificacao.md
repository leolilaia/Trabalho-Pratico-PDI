# 8. Classificação e gráfico de acurácia

Cada um dos 3 descritores foi combinado com cada um dos 3 classificadores, num total de **9 combinações**.
Todas foram treinadas com as mesmas imagens de treino e avaliadas nas mesmas imagens de teste.

## 8.1 Divisão em treino e teste

`dividir_treino_teste()` divide os **índices** das imagens com
`train_test_split(indices, test_size=0.30, stratify=rotulos, random_state=42)`:

- **Estratificada:** cada classe mantém a mesma proporção nos dois conjuntos, como pede o enunciado.
- **Feita uma única vez:** os mesmos índices servem para as 9 combinações e para a seção 5. Assim, as
  diferenças de acurácia vêm dos métodos, não de sortes diferentes na divisão.

| Classe | Treino | Teste | Total |
|---|---|---|---|
| *Ginkgo biloba* | 43 | 19 | 62 |
| *Acer palmatum* | 39 | 17 | 56 |
| *Nerium oleander* | 46 | 20 | 66 |
| *Lagerstroemia indica* | 43 | 18 | 61 |
| *Citrus reticulata* | 39 | 17 | 56 |
| **Total** | **210** | **91** | **301** |

## 8.2 Normalização sem vazamento de informação

Os descritores têm escalas muito diferentes entre si. Por exemplo, depois do logaritmo, o $h_1$ de Hu vai
só de 0,26 a 0,79 nas 301 imagens, e o $h_7$, de −13,8 a 16,9. SVM com kernel RBF e k-NN medem distâncias, então a característica de
maior escala dominaria. Por isso cada vetor passa pelo `StandardScaler`:

$$
z_j = \frac{x_j - \mu_j}{\sigma_j}
$$

$\mu_j$ e $\sigma_j$ são a média e o desvio-padrão da característica $j$ **calculados só no treino**. Para
garantir isso, o normalizador e o classificador ficam juntos num `Pipeline` (`criar_modelo()`):

```python
def criar_modelo(nome_classificador):
    return make_pipeline(StandardScaler(), CLASSIFICADORES[nome_classificador]())
```

- **No `fit` (treino):** o normalizador aprende $\mu$ e $\sigma$ das 210 imagens de treino, transforma os
  dados e treina o classificador.
- **No `predict` (teste ou imagem nova):** o normalizador só aplica a transformação já aprendida.

Nenhuma informação do teste entra no ajuste, como exige o enunciado (seções 3.6 e 10). O mesmo `Pipeline`
ajustado é o que vai para o arquivo do modelo.

## 8.3 Os classificadores

| Classificador | Configuração (scikit-learn) |
|---|---|
| SVM | `SVC(kernel="rbf", C=10, gamma="scale", random_state=42)` |
| Naive Bayes | `GaussianNB()` |
| k-NN | `KNeighborsClassifier(n_neighbors=5)` |

### SVM (máquina de vetores de suporte)

**Como funciona.** O SVM procura a fronteira que separa as classes com a **maior margem** possível, ou seja,
a maior distância até os exemplos mais próximos de cada lado (os **vetores de suporte**). Com o kernel RBF,

$$
K(\mathbf{x}, \mathbf{x}') = \exp\!\big(-\gamma\, \lVert \mathbf{x} - \mathbf{x}' \rVert^2\big),
$$

a fronteira pode ser curva: é como separar os dados por um hiperplano num espaço de dimensão muito maior.

- **`gamma="scale"`** usa $\gamma = 1/(n_\text{características} \cdot \operatorname{Var}(X))$. Com os dados
  padronizados ($\operatorname{Var} \approx 1$), fica $\gamma \approx 1/7$ para Hu, $1/1764$ para HOG e
  $1/10$ para LBP.
- **`C = 10`** é a penalidade para exemplos do lado errado da margem. Com valor maior que o padrão (1), o
  modelo se ajusta mais ao treino.
- **Várias classes:** o scikit-learn treina um SVM para cada par de classes (10 SVMs para 5 classes), e a
  classe final é decidida por votação.

### Naive Bayes gaussiano

**Como funciona.** Aplica o teorema de Bayes supondo que, dentro de cada classe, as características são
**independentes** e cada uma segue uma normal:

$$
P(y \mid \mathbf{x}) \propto P(y) \prod_{j} \mathcal{N}\!\big(x_j;\, \mu_{jy},\, \sigma_{jy}^2\big)
$$

As médias e variâncias de cada característica em cada classe, e as proporções das classes $P(y)$, são
estimadas no treino. A classe prevista é a de maior probabilidade. É rápido e funciona com poucos dados, mas a
hipótese de independência raramente é verdadeira.

### k-NN (k vizinhos mais próximos)

**Como funciona.** O k-NN não tem uma fase de treino propriamente dita: ele guarda os exemplos de treino. Para
classificar um vetor, encontra os **5 exemplos de treino mais próximos** (distância euclidiana, no espaço já
padronizado), e a classe mais frequente entre eles vence. É simples, mas sensível à escala das características
(daí o `StandardScaler`) e a vetores muito longos.

## 8.4 Métricas

Calculadas no **conjunto de teste** (91 imagens) para cada combinação, em `treinar_classificadores()`. Para
uma classe $c$, com VP, FP e FN = verdadeiros positivos, falsos positivos e falsos negativos:

| Métrica | Fórmula | Pergunta que responde |
|---|---|---|
| Acurácia | acertos / total | que fração das imagens foi classificada corretamente? |
| Precisão | $\text{VP}_c / (\text{VP}_c + \text{FP}_c)$ | das imagens que o modelo chamou de $c$, quantas eram $c$? |
| Revocação | $\text{VP}_c / (\text{VP}_c + \text{FN}_c)$ | das imagens que eram $c$, quantas o modelo encontrou? |
| F1-score | $2 \cdot \text{P} \cdot \text{R} / (\text{P} + \text{R})$ | média harmônica de precisão e revocação |

Precisão, revocação e F1 são **médias macro**: calcula-se a métrica de cada classe e faz-se a média simples
entre as 5, com o mesmo peso para todas. Os valores de cada classe estão em
[`relatorios_por_classe.txt`](../resultados/relatorios_por_classe.txt). A **matriz de confusão** tem a classe
real nas linhas e a prevista nas colunas.

## 8.5 Resultados

[`metricas_classificacao.csv`](../resultados/metricas_classificacao.csv):

| Descritor | Classificador | Acurácia (%) | Precisão (%) | Revocação (%) | F1 (%) |
|---|---|---|---|---|---|
| HOG | SVM | 98,9 | 98,9 | 98,8 | 98,8 |
| HOG | Naive Bayes | 90,1 | 91,8 | 90,2 | 90,3 |
| HOG | k-NN | 98,9 | 98,9 | 98,8 | 98,9 |
| **Hu** | **SVM** | **100,0** | **100,0** | **100,0** | **100,0** |
| Hu | Naive Bayes | 97,8 | 98,1 | 97,6 | 97,8 |
| Hu | k-NN | 96,7 | 96,8 | 96,8 | 96,8 |
| LBP | SVM | 85,7 | 86,6 | 85,3 | 85,4 |
| LBP | Naive Bayes | 81,3 | 83,6 | 80,9 | 81,5 |
| LBP | k-NN | 81,3 | 83,2 | 81,0 | 81,6 |

Com 91 imagens de teste, cada erro custa 1,1 ponto percentual de acurácia.

### Erros de cada combinação (lidos das matrizes de confusão)

| Combinação | Erros (de 91) | Quais |
|---|---|---|
| HOG + SVM | 1 | 1 *Citrus* → *Acer* |
| HOG + Naive Bayes | 9 | 2 *Ginkgo* → *Acer*; 3 *Lagerstroemia* → *Acer*; 2 *Citrus* → *Acer*; 2 *Nerium* → *Citrus* |
| HOG + k-NN | 1 | 1 *Acer* → *Lagerstroemia* |
| Hu + SVM | 0 | — |
| Hu + Naive Bayes | 2 | 2 *Citrus* → *Ginkgo* |
| Hu + k-NN | 3 | 2 *Ginkgo* → *Lagerstroemia*; 1 *Lagerstroemia* → *Ginkgo* |
| LBP + SVM | 13 | espalhados; 8 envolvem *Lagerstroemia* |
| LBP + Naive Bayes | 17 | 13 envolvem *Lagerstroemia* |
| LBP + k-NN | 17 | 15 envolvem *Lagerstroemia* |

![Matrizes de confusão](../resultados/matrizes_confusao.png)

*Arquivo: [`resultados/matrizes_confusao.png`](../resultados/matrizes_confusao.png) (linhas = descritores,
colunas = classificadores). Cada combinação também tem um PNG separado em
[`resultados/matrizes_confusao/`](../resultados/matrizes_confusao/), para escolher o que entra no relatório.*

### Análise por descritor

- **Hu foi o melhor descritor** com os três classificadores (100%, 97,8% e 96,7%). As 5 espécies têm
  silhuetas muito diferentes, e o Hu descreve exatamente a silhueta, com só 7 números e sem depender da
  rotação. As poucas confusões do Hu com k-NN são entre *Ginkgo* e *Lagerstroemia*, as duas silhuetas mais
  compactas e menos alongadas.
- **HOG foi quase perfeito com SVM e k-NN** (98,9%, um erro cada), **mas caiu para 90,1% com Naive Bayes.** O
  Naive Bayes supõe características independentes, e as 1764 do HOG são fortemente correlacionadas: células
  vizinhas descrevem bordas contínuas, e cada célula aparece em até 4 blocos sobrepostos. O modelo acaba
  contando a mesma evidência várias vezes. Dos 9 erros, 7 foram imagens classificadas como *Acer*.
- **LBP foi o mais fraco** (81% a 86%). Com a textura fina apagada pelo filtro ([cap. 7](07_descritores.md#73-lbp-local-binary-patterns)),
  o histograma de padrões distingue pouco as espécies. A maioria dos erros envolve a *Lagerstroemia*, como
  classe real ou prevista. Uma explicação provável é que ela é a folha mais clara e lisa, e depois do filtro sua
  superfície fica quase uniforme, parecida com a das outras espécies.
- **Entre os classificadores, o SVM foi o melhor ou empatou com o melhor em todos os descritores.** O k-NN
  empatou com o SVM no HOG, e o Naive Bayes só foi competitivo com o Hu, que tem poucas características.

## 8.6 Gráfico de acurácia

![Gráfico de acurácia](../resultados/grafico_acuracia.png)

*Arquivo: [`resultados/grafico_acuracia.png`](../resultados/grafico_acuracia.png), gerado por `plotar_acuracia()`.*

O gráfico atende ao que a seção 3.7 do enunciado pede:

- barras agrupadas por descritor, uma cor por classificador: SVM em azul, Naive Bayes em laranja e k-NN em
  verde-água;
- o valor de cada barra escrito em cima dela;
- título ("Acurácia por descritor e classificador") e eixos identificados ("Descritor" e "Acurácia no teste
  (%)"), com legenda.

O eixo vertical vai de 0 a 100%, com folga até 112 para os rótulos. As três cores formam uma paleta testada para
ser distinguível por pessoas com daltonismo. A grade e os eixos são discretos, para os dados ficarem em
primeiro plano. A figura tem 3,5 polegadas de largura, a de uma coluna do modelo IEEE, com textos de 7 a 8 pt e
300 dpi, e a legenda fica embaixo, fora da área do gráfico ([cap. 11](11_arquivos_gerados.md)).

## 8.7 Melhor combinação

`salvar_modelo()` escolhe a combinação de **maior acurácia no teste**, com empate decidido pelo F1. A escolhida
foi **Hu + SVM, com 100% (91 de 91 imagens)**, e ela é a que vai para o arquivo do modelo
([cap. 9](09_modelo_e_imagem_nova.md)).

O SVM treinado usa **66 vetores de suporte** das 210 imagens de treino. Por classe: *Ginkgo* 19, *Acer* 13,
*Nerium* 11, *Lagerstroemia* 19 e *Citrus* 4. *Citrus* precisa de poucos vetores porque a sua silhueta, com o
pecíolo alado, é a mais fácil de separar. *Ginkgo* e *Lagerstroemia* precisam de mais, coerente com as
confusões entre as duas no Hu + k-NN.

**Cuidado ao interpretar os 100%.** O valor significa zero erros **nestas 91 imagens**. Estimativas mais
realistas para esta mesma configuração (Non-Local Means + Hu + SVM) são a validação cruzada de 5 partes dentro
do treino, **95,2% ± 3,4**, e a média em 20 divisões treino/teste, **96,7% ± 1,9**
([8.8](#88-robustez-as-9-combinações-em-20-divisões)).


## 8.8 Robustez: as 9 combinações em 20 divisões

Com 91 imagens de teste, cada imagem vale 1,1 ponto percentual, e a tabela da [8.5](#85-resultados) depende de
quais imagens caíram no teste. Para medir essa dependência, `avaliar_robustez()` (etapa 11 da pipeline, uma
análise complementar que o enunciado não pede) avalia as 9 combinações de mais duas formas:

- **validação cruzada estratificada de 5 partes dentro do treino** (as 210 imagens), como na seção 5;
- **20 divisões treino/teste 70/30 estratificadas** (`StratifiedShuffleSplit(n_splits=20, test_size=0.3,
  random_state=42)`). Em cada divisão, o normalizador e o classificador são ajustados de novo, só com o treino
  daquela divisão, e testados nas 91 imagens de teste dela. A primeira das 20 é a própria divisão da pipeline.

Os descritores são os mesmos em todas as divisões: os das imagens com ruído filtradas pelo NLM.

[`robustez_combinacoes.csv`](../resultados/robustez_combinacoes.csv):

| Combinação | Acurácia no teste | Validação cruzada no treino | Média em 20 divisões | Mínimo–máximo |
|---|---|---|---|---|
| HOG + SVM | 98,9% | 98,1% ± 2,0 | **98,8% ± 1,1** | 96,7% a 100% |
| HOG + Naive Bayes | 90,1% | 88,1% ± 3,4 | 91,2% ± 3,3 | 83,5% a 97,8% |
| HOG + k-NN | 98,9% | 96,7% ± 2,1 | 97,6% ± 1,5 | 94,5% a 100% |
| **Hu + SVM** (modelo salvo) | **100,0%** | 95,2% ± 3,4 | 96,7% ± 1,9 | 93,4% a 100% |
| Hu + Naive Bayes | 97,8% | 97,1% ± 1,1 | 96,9% ± 1,9 | 92,3% a 100% |
| Hu + k-NN | 96,7% | 93,8% ± 3,6 | 94,0% ± 2,1 | 90,1% a 96,7% |
| LBP + SVM | 85,7% | 88,1% ± 5,6 | 89,0% ± 3,8 | 80,2% a 94,5% |
| LBP + Naive Bayes | 81,3% | 81,0% ± 6,1 | 80,7% ± 3,2 | 71,4% a 86,8% |
| LBP + k-NN | 81,3% | 87,1% ± 7,8 | 85,8% ± 4,0 | 73,6% a 91,2% |

![Acurácia em 20 divisões treino/teste](../resultados/robustez_combinacoes.png)

*Arquivo: [`resultados/robustez_combinacoes.png`](../resultados/robustez_combinacoes.png). Ponto azul: média nas
20 divisões; barra: ± 1 desvio-padrão; losango vazio: acurácia na divisão da pipeline (a da tabela da 8.5).*

O que a análise mostra:

- **A divisão da pipeline foi favorável ao Hu.** Nas três combinações com Hu, a acurácia dessa divisão ficou
  acima da média das 20. Os 100% do Hu + SVM estão no topo da sua faixa (93,4% a 100%), e os 96,7% do
  Hu + k-NN são o máximo dele. Já duas das três combinações com LBP ficaram abaixo da média.
- **Pela média, a melhor combinação é HOG + SVM (98,8% ± 1,1), e não Hu + SVM (96,7% ± 1,9).** Divisão a
  divisão, o Hu + SVM foi melhor que o HOG + SVM em 2, empatou em 5 e foi pior em 13 das 20. O HOG + SVM também
  tem o menor desvio-padrão e o maior mínimo (96,7%).
- **As conclusões sobre os descritores continuam valendo** ([8.5](#análise-por-descritor)). Com HOG e Hu, SVM e
  k-NN ficam entre 94,0% e 98,8%, e o Hu + Naive Bayes também vai bem (96,9%). O HOG com Naive Bayes cai para
  91,2%, e o LBP fica entre 80,7% e 89,0% com qualquer classificador.
- **A validação cruzada no treino e as 20 divisões concordam:** a diferença entre as duas estimativas é de no
  máximo 3,1 pontos, e para o Hu + SVM as duas ficam abaixo dos 100% da divisão da pipeline.

**Por que o modelo salvo continua sendo o Hu + SVM.** A regra de escolha (maior acurácia no teste, desempate
pelo F1) não mudou e escolhe o Hu + SVM. Na divisão da pipeline, a diferença para o HOG + SVM é de uma imagem;
nas 20 divisões, a vantagem se inverte, e o HOG + SVM fica 2,1 pontos acima. Mas o teste com imagens giradas,
espelhadas e sem ruído ([9.7](09_modelo_e_imagem_nova.md#97-condições-diferentes-das-do-treino)) mostra que o
HOG + SVM depende da posição das folhas na Flavia, e o Hu + SVM não: com a folha girada 90°, o HOG + SVM acerta
18,7%, e o Hu + SVM, 100%. Nas imagens externas, o HOG + SVM acerta 6 de 11, e o Hu + SVM, 10
([9.6](09_modelo_e_imagem_nova.md#96-outros-testes-com-imagens-externas)). Para classificar fotos novas, que
podem estar em qualquer posição, o Hu + SVM é a escolha mais segura. No relatório, vale apresentar as duas
coisas: nas imagens da Flavia, o HOG + SVM é um pouco melhor em média; fora das condições da Flavia, só o
Hu + SVM se mantém.
