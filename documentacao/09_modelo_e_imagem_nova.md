# 9. Modelo salvo e classificação de imagem nova

A seção 4 do enunciado pede três coisas:

1. Salvar o classificador treinado em arquivo, junto com tudo o que foi ajustado no treino.
2. Ter uma função `classificar_imagem(caminho)` que devolve a classe prevista.
3. Mostrar o resultado para pelo menos uma imagem que não pertence à base de treino.

A imagem nova deve passar pelas mesmas etapas e parâmetros, e o classificador **não** é treinado de novo.

## 9.1 O que é salvo

`salvar_modelo()` grava em [`modelo/modelo_final.joblib`](../modelo/) (6,9 KB, com `joblib.dump(...,
compress=3)`) um dicionário com:

| Chave | Conteúdo |
|---|---|
| `modelo` | o `Pipeline` **já ajustado**: `StandardScaler` (médias e desvios do treino) + `SVC` (66 vetores de suporte) |
| `descritor` | `"Hu"` |
| `classificador` | `"SVM"` |
| `filtro` | `"Non-Local Means"` |
| `classes` | `["Ginkgo biloba", "Acer palmatum", "Nerium oleander", "Lagerstroemia indica", "Citrus reticulata"]` |
| `parametros` | cópia completa do dicionário `PARAMETROS` (tamanho da imagem, parâmetros dos filtros, elemento da morfologia, HOG e LBP) |
| `acuracia_teste` | `1.0` |
| `versao_sklearn` | `"1.9.1"` |

Guardar os parâmetros dentro do próprio arquivo garante que a imagem nova seja processada com **exatamente** os
valores usados no treino, mesmo que alguém altere `PARAMETROS` no código depois. Com HOG + bag of visual words
seria preciso salvar também o vocabulário; com Hu, o normalizador e o SVM bastam.

## 9.2 Como `classificar_imagem()` funciona

```python
def processar_imagem_nova(caminho, pacote):
    p = pacote["parametros"]
    imagem = preprocessar_imagem(ler_imagem(caminho), p["tamanho"])      # cinza, quadrada, 256×256
    filtrada = aplicar_filtro(imagem, pacote["filtro"], p)                # Non-Local Means, h = 18
    mascara = segmentar_imagem(filtrada, p["kernel_morfologia"])          # Otsu + morfologia
    vetor = extrair_descritor(filtrada, mascara, pacote["descritor"], p)  # 7 momentos de Hu
    return filtrada, mascara, vetor

def classificar_imagem(caminho, caminho_modelo=CAMINHO_MODELO):
    pacote = joblib.load(caminho_modelo)
    _, _, vetor = processar_imagem_nova(caminho, pacote)
    indice = pacote["modelo"].predict(vetor.reshape(1, -1))[0]            # normaliza + SVM
    return pacote["classes"][indice]
```

O caminho da imagem nova é o mesmo do treino: leitura → tons de cinza → quadrada → 256×256 → filtro escolhido →
segmentação → descritor → normalização (dentro do `Pipeline`) → SVM.

- **O classificador não é treinado de novo.** Ele só é carregado do arquivo e usado no `predict`.
- **O ruído artificial não é aplicado.** O ruído foi uma degradação controlada para comparar filtros. O
  enunciado lista as etapas que a imagem nova deve repetir ("filtragem, segmentação (se usada), extração dos
  descritores e normalização"), e o ruído não está entre elas. Uma foto real já tem o seu próprio ruído, e o
  filtro é aplicado do mesmo jeito. Para o Hu + SVM, isso não é problema: as 91 imagens de teste sem ruído,
  passando por esse mesmo caminho, foram todas classificadas corretamente
  ([9.7](#97-condições-diferentes-das-do-treino)).
- **Formatos aceitos:** os que o OpenCV lê (JPG, PNG, BMP, TIFF...). Imagens coloridas são convertidas para
  cinza, e qualquer tamanho ou proporção é aceito: a imagem é completada com a cor do fundo até ficar quadrada.

## 9.3 Como usar

Pela linha de comando (não precisa da base, só do `.joblib`):

```bash
.venv/bin/python pipeline_pdi.py --classificar imagens_novas/Ginkgo_biloba_1.jpg imagens_novas/Acer_palmatum_2.png
```

```
imagens_novas/Ginkgo_biloba_1.jpg: Ginkgo biloba
imagens_novas/Acer_palmatum_2.png: Acer palmatum
```

Ou em Python:

```python
from pipeline_pdi import classificar_imagem
print(classificar_imagem("imagens_novas/Ginkgo_biloba_1.jpg"))   # Ginkgo biloba
```

## 9.4 Demonstração automática no fim da pipeline

Depois de salvar o modelo, `demonstrar_classificacao()` classifica as imagens que estiverem em
[`imagens_novas/`](../imagens_novas/) (JPG, JPEG, PNG, BMP, TIF ou TIFF; outros arquivos, como o `FONTES.txt`,
são ignorados). Ela imprime a classe prevista de cada uma e gera
[`resultados/classificacao_imagem_nova.png`](../resultados/classificacao_imagem_nova.png), com a imagem
filtrada, o contorno da máscara e a previsão.

Se a pasta estiver vazia, a função usa uma imagem do **conjunto de teste** de cada classe. Essas imagens também
nunca foram usadas no treino nem no ajuste do normalizador, e a figura mostra a classe prevista e a real. Para
voltar a essa versão, basta esvaziar `imagens_novas/` e rodar a pipeline de novo.

## 9.5 Imagens externas usadas

O grupo não tinha como fotografar folhas das 5 espécies. Para ter imagens de fato **de fora da Flavia**, como
no exemplo da seção 11 do enunciado ("uma foto de folha que não estava na base"), foram buscadas imagens no
**Wikimedia Commons** com três critérios:

1. Licença livre.
2. Folha isolada sobre fundo claro, que é a condição em que a segmentação por Otsu funciona.
3. Espécie entre as 5 do modelo.

A busca percorreu as categorias de folhas de cada espécie e a categoria *Leaves on white background*. Quase
todas as fotos de *Nerium*, *Lagerstroemia* e *Citrus* são da folha na planta, com folhagem atrás, e não servem.
Só *Ginkgo biloba* e *Acer palmatum* tinham imagens adequadas.

As 4 imagens escolhidas (créditos completos em [`imagens_novas/FONTES.txt`](../imagens_novas/FONTES.txt)):

| Arquivo | Original no Commons | Autor | Licença | Alteração | Previsto |
|---|---|---|---|---|---|
| `Ginkgo_biloba_1.jpg` | [Ginkgo biloba scanned leaf.jpg](https://commons.wikimedia.org/wiki/File:Ginkgo_biloba_scanned_leaf.jpg) (2564×2650, folha escaneada) | Andrew Butko | CC BY-SA 3.0 | nenhuma | ***Ginkgo biloba*** ✓ |
| `Ginkgo_biloba_2.jpg` | [Autumn Ginkgo Leaf.jpg](https://commons.wikimedia.org/wiki/File:Autumn_Ginkgo_Leaf.jpg) (1552×1944, folha de outono) | Ninjatacoshell | CC BY-SA 3.0 | nenhuma | ***Ginkgo biloba*** ✓ |
| `Acer_palmatum_1.png` | [Acer-palmatum-ssp.jpg](https://commons.wikimedia.org/wiki/File:Acer-palmatum-ssp.jpg) (566×157, 4 folhas lado a lado) | Abrahami | CC BY-SA 2.5 | recorte da 2ª folha (verde) | ***Acer palmatum*** ✓ |
| `Acer_palmatum_2.png` | mesmo arquivo | Abrahami | CC BY-SA 2.5 | recorte da 3ª folha (vermelho-escura) | ***Acer palmatum*** ✓ |

Os arquivos baixados conferem com o *hash* SHA-1 publicado pelo Commons. Os recortes foram feitos separando as
folhas pelas colunas vazias entre elas, com 12 pixels de margem branca, e salvos em PNG para não recomprimir o
JPEG.

![Classificação das imagens novas](../resultados/classificacao_imagem_nova.png)

*Arquivo: [`resultados/classificacao_imagem_nova.png`](../resultados/classificacao_imagem_nova.png). Imagem
filtrada pelo Non-Local Means, contorno da máscara em laranja e classe prevista. O nome do arquivo indica a
espécie real.*

As 4 imagens foram classificadas corretamente. Elas são bem diferentes das da Flavia: outro aparelho de
captura, outra resolução, folha de outono amarelada (em cinza, mais clara), variedade vermelho-escura do bordo,
pecíolos longos. Nas duas de *Ginkgo*, a abertura morfológica removeu o pecíolo fino, e a silhueta ficou
comparável à das folhas da base.

As licenças CC BY-SA exigem crédito ao autor, link para a licença e indicação das alterações. A frase sugerida
para a legenda da figura no relatório está no fim do `FONTES.txt`.

## 9.6 Outros testes com imagens externas

Antes de escolher as 4 imagens, **11 imagens externas** foram testadas (7 de *Ginkgo* e os 4 recortes de
*Acer*). Dez foram classificadas corretamente:

| Imagem no Commons | Espécie real | Previsto | Observação |
|---|---|---|---|
| Ginkgo biloba scanned leaf.jpg | *Ginkgo* | *Ginkgo* ✓ | escolhida (`Ginkgo_biloba_1.jpg`) |
| Autumn Ginkgo Leaf.jpg | *Ginkgo* | *Ginkgo* ✓ | escolhida (`Ginkgo_biloba_2.jpg`) |
| Ginkgo biloba 02.jpg | *Ginkgo* | *Ginkgo* ✓ | tem uma régua embaixo; a máscara pegou só a folha (maior contorno) |
| Ginkgoblatt1.jpg | *Ginkgo* | *Ginkgo* ✓ | imagem pequena (236×240) |
| Ginkgo biloba - leaf.jpg | *Ginkgo* | *Ginkgo* ✓ | folha pequena na foto (≈ 3% da imagem) |
| Green Ginkgo Tree Leaf.jpg | *Ginkgo* | *Ginkgo* ✓ | fundo azul-claro, folha pequena (≈ 5% da imagem) |
| **Gingko2.jpg** | ***Ginkgo*** | ***Acer*** ✗ | **erro**, ver abaixo |
| Acer-palmatum-ssp.jpg, 1ª folha | *Acer* | *Acer* ✓ | |
| Acer-palmatum-ssp.jpg, 2ª folha | *Acer* | *Acer* ✓ | escolhida (`Acer_palmatum_1.png`) |
| Acer-palmatum-ssp.jpg, 3ª folha | *Acer* | *Acer* ✓ | escolhida (`Acer_palmatum_2.png`) |
| Acer-palmatum-ssp.jpg, 4ª folha | *Acer* | *Acer* ✓ | variedade de folha rendada (*dissectum*); a máscara pegou só a parte central |

**O erro (Gingko2.jpg, CC BY-SA 3.0).** É uma folha de *Ginkgo* com um recorte central muito profundo, quase
dividindo a folha em dois lobos, e com um pecíolo grosso que chega à borda da foto. O pecíolo é mais largo que
o elemento estruturante e sobreviveu à abertura, então entrou na máscara. Com o recorte profundo e o pecíolo,
a silhueta ficou parecida com a de uma folha lobada, e o modelo respondeu *Acer palmatum*. É um bom exemplo da
principal limitação do modelo: como o Hu descreve só a silhueta, qualquer coisa que mude a silhueta (pecíolo,
recorte atípico, folha danificada) muda a previsão ([cap. 12](12_decisoes_e_limitacoes.md)).

**Comparação com HOG + SVM (teste à parte, fora da pipeline).** As mesmas 11 imagens foram classificadas também
por um HOG + SVM treinado do mesmo jeito (mesmas 210 imagens de treino, mesmos parâmetros). Ele acertou só 6:
as 4 de *Acer* e 2 das 7 de *Ginkgo*, e respondeu *Acer palmatum* para as outras 5. Entre os erros estão as três
folhas de *Ginkgo* giradas ou inclinadas em relação à posição das folhas da Flavia (leque para cima), que o
Hu + SVM acertou. É o mesmo efeito medido com as imagens de teste giradas na
[9.7](#97-condições-diferentes-das-do-treino).

Testes feitos antes, com imagens da própria base (servem só para conferir o comando, não como "imagem nova"):

- As amostras de [`amostras/`](../amostras/) são classificadas corretamente com `--classificar`.
- Imagens do conjunto de teste **giradas em 90°** e salvas em PNG e em JPG também foram classificadas
  corretamente usando só o arquivo `.joblib`, o que confirma na prática a invariância dos momentos de Hu à
  rotação. O teste com as 91 imagens de teste giradas e espelhadas, feito pela própria pipeline, está na
  [9.7](#97-condições-diferentes-das-do-treino).

## 9.7 Condições diferentes das do treino

As fotos da Flavia são padronizadas: fundo claro, uma folha por foto e, em cada espécie, folhas quase sempre na
mesma posição. Uma foto nova pode fugir desse padrão. Para medir o efeito, `testar_condicoes()` (etapa 11 da
pipeline, análise complementar) pega os três modelos com SVM já treinados na pipeline, sem treinar de novo, e
classifica as 91 imagens de teste em cinco condições:

| Condição | Imagens classificadas | O que muda |
|---|---|---|
| Como no teste | as imagens de teste com ruído e filtradas, as mesmas da [8.5](08_classificacao.md#85-resultados) | nada: repete a acurácia da classificação |
| Girada 90° | as mesmas, giradas 90° (`np.rot90`) | a orientação da folha |
| Girada 180° | as mesmas, giradas 180° | a orientação da folha |
| Espelhada | as mesmas, espelhadas na horizontal | o lado da folha |
| Sem ruído | as originais de teste, sem ruído, pelo caminho de uma imagem nova (NLM → segmentação → descritor) | o ruído |

Em todas, a segmentação e o descritor são refeitos sobre a imagem classificada. A condição "sem ruído" é o que
acontece com uma foto real, que não recebe o ruído artificial ([9.2](#92-como-classificar_imagem-funciona)).

[`teste_condicoes.csv`](../resultados/teste_condicoes.csv):

| Combinação | Como no teste | Girada 90° | Girada 180° | Espelhada | Sem ruído |
|---|---|---|---|---|---|
| HOG + SVM | 98,9% | **18,7%** | 91,2% | **50,5%** | 98,9% |
| **Hu + SVM** (modelo salvo) | **100,0%** | **100,0%** | **100,0%** | **100,0%** | **100,0%** |
| LBP + SVM | 85,7% | 84,6% | 85,7% | 85,7% | **18,7%** |

![Teste em condições diferentes das do treino](../resultados/teste_condicoes.png)

*Arquivo: [`resultados/teste_condicoes.png`](../resultados/teste_condicoes.png). Um painel por modelo, com a
acurácia nas 91 imagens de teste em cada condição.*

- **O Hu + SVM acertou todas, nas cinco condições.** Os momentos de Hu não mudam com a rotação, e o ruído não
  atrapalha, porque o descritor usa só a silhueta. No espelhamento, $h_1$ a $h_6$ ficam iguais e o $h_7$ troca
  de sinal, mas isso não afetou o modelo: o $h_7$ aparece com os dois sinais em todas as espécies
  ([cap. 7](07_descritores.md#72-momentos-invariantes-de-hu)), então o sinal não indica a espécie. Na
  rotação de 90°, os momentos mudam um pouco, porque o elemento estruturante elíptico 5×5 do OpenCV não é
  igual quando girado 90° e altera alguns pixels da borda da máscara, mas não o bastante para mudar alguma
  previsão.
- **O HOG + SVM depende da posição da folha.** Com a folha girada 90°, ele classificou as 91 imagens como
  *Acer palmatum* e só acertou as 17 que eram de *Acer* (18,7%). Espelhadas, acertou metade (50,5%). O HOG
  descreve a direção das bordas em cada célula de uma grade fixa, e a rotação de 90° muda as duas coisas: as
  direções e a posição das células. O espelhamento troca a direção das bordas inclinadas (uma borda a 45° passa a
  135°). Girada 180°, a queda é menor (91,2%): o HOG usa a direção da borda sem o sentido (de 0° a 180°), que não
  muda numa rotação de 180°, e só a posição das células se inverte. Na Flavia, as folhas de cada espécie estão
  em posições parecidas, e por isso o HOG funciona tão bem lá (98,8% em média nas 20 divisões,
  [8.8](08_classificacao.md#88-robustez-as-9-combinações-em-20-divisões)).
- **O LBP + SVM não depende da posição, mas depende do ruído.** O modo `uniform` é invariante à rotação, e girar
  ou espelhar quase não muda a acurácia (84,6% a 85,7%; a pequena diferença na rotação de 90° vem do mesmo
  elemento estruturante). Já nas imagens sem ruído, ele classificou as 91 como *Acer palmatum* (18,7%). O modelo
  foi treinado com imagens com ruído e filtradas, e o histograma de uma imagem limpa filtrada é muito diferente:
  os padrões não uniformes, gerados em grande parte pelo ruído que o NLM não removeu, caem de 21,9% para 1,4% dos
  pixels da folha ([cap. 7](07_descritores.md#limitação-observada)).

**Consequência para o modelo salvo.** As imagens que `classificar_imagem()` recebe são fotos reais, sem o ruído
artificial e em qualquer posição. Entre os três modelos com SVM, só o Hu + SVM se manteve nas cinco condições,
e é ele o modelo salvo. Isso compensa a média um pouco menor que a do HOG + SVM nas imagens da Flavia
([8.8](08_classificacao.md#88-robustez-as-9-combinações-em-20-divisões)). As imagens externas confirmam: das 11
testadas, o Hu + SVM acertou 10, e o HOG + SVM, 6 ([9.6](#96-outros-testes-com-imagens-externas)).

## 9.8 Dicas para fotografar folhas próprias

Se o grupo conseguir fotos próprias depois, basta colocá-las em `imagens_novas/` e rodar a pipeline, ou usar
`--classificar`. Para a segmentação funcionar:

- Uma folha só, sobre papel branco, sem outros objetos na foto.
- Luz difusa, sem sombra forte (por exemplo, perto de uma janela, sem sol direto).
- Folha enquadrada inteira, ocupando boa parte da foto.
- Pecíolo cortado rente à folha, como na Flavia.
- A posição da folha na foto não importa: o modelo (Hu + SVM) não depende da rotação
  ([9.7](#97-condições-diferentes-das-do-treino)).
- Nome do arquivo começando pela espécie (ex.: `Citrus_reticulata_foto1.jpg`), para a figura deixar claro qual
  era a classe real.
