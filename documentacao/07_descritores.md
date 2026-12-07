# 7. Descritores

Um descritor transforma cada imagem num vetor de números de tamanho fixo, que o classificador consegue
comparar. O enunciado pede pelo menos 2 tipos; foram usados **3**, que olham para aspectos diferentes da folha:

| Descritor | O que descreve | Entrada | Tamanho do vetor |
|---|---|---|---|
| **HOG** | forma e estrutura pelas direções dos gradientes (contorno, nervuras) | folha recortada pela máscara, 128×128 | **1764** |
| **Momentos de Hu** | forma da silhueta | máscara binária | **7** |
| **LBP** | textura da superfície da folha | imagem filtrada, só os pixels dentro da máscara | **10** |

Os três são extraídos das imagens filtradas pelo Non-Local Means e das suas máscaras, em
`extrair_descritores()`, que devolve uma matriz de 301 linhas por descritor. Os parâmetros ficam em `PARAMETROS`
e são gravados no modelo.

## 7.1 HOG (*Histogram of Oriented Gradients*)

### Como funciona

1. **Gradiente.** Em cada pixel, calcula-se o gradiente com diferenças centradas ($[-1, 0, 1]$ na horizontal e
   na vertical): a magnitude $\sqrt{G_x^2 + G_y^2}$ e a direção $\theta = \arctan(G_y / G_x)$. As direções são
   "sem sinal", de 0° a 180°.
2. **Células.** A imagem é dividida em células de 16×16 pixels. Em cada célula, monta-se um histograma de 9
   faixas de direção (de 20° cada), e cada pixel vota na faixa da sua direção com peso igual à magnitude.
3. **Blocos.** Grupos de 2×2 células formam blocos que se sobrepõem (deslizam de uma em uma célula). Os 4
   histogramas de cada bloco são concatenados e normalizados com **L2-Hys**: normaliza pela norma L2, limita
   cada valor a 0,2 e normaliza de novo. Isso deixa o descritor pouco sensível a variações de iluminação e
   contraste.
4. **Vetor final.** É a concatenação de todos os blocos.

**Tamanho do vetor:** imagem de 128×128 → 8×8 células → 7×7 = 49 posições de bloco → cada bloco tem
2 × 2 × 9 = 36 valores → **49 × 36 = 1764 valores**.

### Implementação

O enunciado pede que todas as imagens tenham o mesmo tamanho antes do HOG, para os vetores terem o mesmo
comprimento. Antes do HOG, `recortar_objeto()` faz:

1. Recorta a caixa delimitadora da máscara (`cv2.boundingRect`).
2. Zera o fundo dentro do recorte (pixels fora da máscara viram 0).
3. Completa com zeros até ficar quadrado, para não distorcer a forma.
4. Redimensiona para 128×128 (`INTER_AREA`).

Depois, `skimage.feature.hog(recorte, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys")`.

Recortar pela caixa da folha deixa o HOG **invariante a translação e escala**: não importa onde está nem de que
tamanho é a folha na foto. Zerar o fundo transforma o contorno numa borda forte (folha × preto), que domina
o descritor junto com as nervuras.

O HOG **não é invariante à rotação**: a mesma folha girada gera outro vetor. Ele funciona bem aqui porque,
dentro de cada espécie da Flavia, as folhas estão em orientações parecidas ([cap. 3](03_base_de_dados.md)).

## 7.2 Momentos invariantes de Hu

### Como funciona

Para uma imagem $I(x, y)$ (aqui, a máscara: 1 dentro da folha, 0 fora), os **momentos** descrevem como a massa
se distribui:

$$
m_{pq} = \sum_x \sum_y x^p\, y^q\, I(x, y), \qquad
\mu_{pq} = \sum_x \sum_y (x - \bar x)^p (y - \bar y)^q\, I(x, y), \qquad
\bar x = \frac{m_{10}}{m_{00}},\; \bar y = \frac{m_{01}}{m_{00}}
$$

- $m_{00}$ é a área.
- Os momentos centrais $\mu_{pq}$ não mudam com a **translação**.
- Os momentos normalizados $\eta_{pq} = \mu_{pq} / \mu_{00}^{\,1 + (p+q)/2}$ também não mudam com a
  **escala**.

Hu (1962) combinou os $\eta_{pq}$ de ordem 2 e 3 em **7 valores que também não mudam com a rotação**. Os dois
primeiros são:

$$
h_1 = \eta_{20} + \eta_{02}, \qquad h_2 = (\eta_{20} - \eta_{02})^2 + 4\eta_{11}^2
$$

O $h_1$ mede o quanto a área se espalha em torno do centro, e o $h_2$, o quanto a forma é alongada.

<details>
<summary>Os 7 momentos de Hu</summary>

$$
\begin{aligned}
h_1 &= \eta_{20} + \eta_{02} \\
h_2 &= (\eta_{20} - \eta_{02})^2 + 4\eta_{11}^2 \\
h_3 &= (\eta_{30} - 3\eta_{12})^2 + (3\eta_{21} - \eta_{03})^2 \\
h_4 &= (\eta_{30} + \eta_{12})^2 + (\eta_{21} + \eta_{03})^2 \\
h_5 &= (\eta_{30} - 3\eta_{12})(\eta_{30} + \eta_{12})\big[(\eta_{30} + \eta_{12})^2 - 3(\eta_{21} + \eta_{03})^2\big] \\
    &\quad + (3\eta_{21} - \eta_{03})(\eta_{21} + \eta_{03})\big[3(\eta_{30} + \eta_{12})^2 - (\eta_{21} + \eta_{03})^2\big] \\
h_6 &= (\eta_{20} - \eta_{02})\big[(\eta_{30} + \eta_{12})^2 - (\eta_{21} + \eta_{03})^2\big] + 4\eta_{11}(\eta_{30} + \eta_{12})(\eta_{21} + \eta_{03}) \\
h_7 &= (3\eta_{21} - \eta_{03})(\eta_{30} + \eta_{12})\big[(\eta_{30} + \eta_{12})^2 - 3(\eta_{21} + \eta_{03})^2\big] \\
    &\quad - (\eta_{30} - 3\eta_{12})(\eta_{21} + \eta_{03})\big[3(\eta_{30} + \eta_{12})^2 - (\eta_{21} + \eta_{03})^2\big]
\end{aligned}
$$

O $h_7$ troca de sinal quando a forma é espelhada, e isso permite distinguir uma forma da sua imagem no espelho.

</details>

**Escala logarítmica.** Os 7 valores têm ordens de grandeza muito diferentes. Nas 301 máscaras, o $h_1$ fica
entre 0,16 e 0,55, e o $|h_7|$ vai de $10^{-17}$ a $10^{-6}$. Como recomenda o enunciado, aplica-se
$-\operatorname{sinal}(h) \cdot \log_{10}|h|$, que mantém o sinal e traz todos para valores entre −14 e 17. As
escalas ainda são diferentes (o $h_1$ transformado vai de 0,26 a 0,79), e o `StandardScaler` as iguala antes
da classificação ([cap. 8](08_classificacao.md#82-normalização-sem-vazamento-de-informação)).

### Implementação

```python
def descritor_hu(imagem, mascara, params):
    hu = cv2.HuMoments(cv2.moments(mascara, binaryImage=True)).ravel()
    return -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)   # 1e-30 evita log(0)
```

Com `binaryImage=True`, todo pixel diferente de zero conta como 1. O descritor depende **só da silhueta**, não
dos níveis de cinza nem da textura. Isso tem duas consequências importantes:

- **O desempenho do Hu depende inteiramente da segmentação.** Se a máscara for boa, o ruído nos níveis de cinza
  não importa ([cap. 10](10_impacto_do_ruido.md)).
- **Ele é invariante à rotação.** Uma folha girada gera praticamente o mesmo vetor, e por isso o modelo final
  (Hu + SVM) acerta 100% das imagens de teste giradas 90° ou 180°
  ([9.7](09_modelo_e_imagem_nova.md#97-condições-diferentes-das-do-treino)). Espelhadas, elas também são todas
  acertadas: o $h_7$ troca de sinal, mas, como as folhas são quase simétricas, ele fica perto de zero e aparece
  com os dois sinais em todas as espécies (de 43% a 54% positivos em cada uma). O sinal do $h_7$ não indica a
  espécie, e o modelo não depende dele.

**Tamanho do vetor: 7 valores.**

## 7.3 LBP (*Local Binary Patterns*)

### Como funciona

Para cada pixel central $g_c$, comparam-se $P$ vizinhos $g_p$ num círculo de raio $R$. Cada vizinho maior ou
igual ao centro vale 1, e cada vizinho menor vale 0:

$$
\text{LBP}_{P,R} = \sum_{p=0}^{P-1} s(g_p - g_c)\, 2^p, \qquad s(z) = \begin{cases} 1, & z \ge 0 \\ 0, & z < 0 \end{cases}
$$

Com $P = 8$ e $R = 1$, cada pixel recebe um código de 8 bits que descreve o padrão local: borda, canto, ponto
claro, região plana. Um padrão é **uniforme** quando tem no máximo duas transições 0↔1 ao percorrer o círculo.
No modo `uniform` do scikit-image, que é invariante à rotação, cada padrão uniforme vira o seu número de bits
1 (de 0 a $P$), e todos os não uniformes vão para um único código $P + 1$. São **$P + 2 = 10$ códigos
possíveis**.

Como só compara cada vizinho com o centro, o LBP é invariante a mudanças monotônicas de brilho (clarear ou
escurecer a imagem inteira não muda os códigos).

### Implementação

```python
def descritor_lbp(imagem, mascara, params):
    lbp = local_binary_pattern(imagem, 8, 1, method="uniform")        # códigos de 0 a 9
    histograma, _ = np.histogram(lbp[mascara > 0], bins=np.arange(11), density=True)
    return histograma
```

O descritor é o **histograma normalizado** (soma 1) dos códigos, contado **só dentro da máscara**, para que o
fundo branco, que é a maior parte da imagem, não domine.

**Tamanho do vetor: 10 valores.**

### Limitação observada

O LBP depende de diferenças finas entre pixels vizinhos. Depois do Non-Local Means, boa parte da textura fina
(nervuras) é apagada junto com o ruído ([cap. 5](05_filtragem_e_metricas.md#56-comparação-visual)), e o que
sobra da superfície da folha distingue pouco as espécies. Por isso o LBP teve as menores acurácias, de 81% a
86% ([cap. 8](08_classificacao.md)).

**O LBP também depende do ruído.** O NLM não remove o ruído por completo, e o grão que sobra gera padrões
irregulares. Nas imagens de teste com ruído e filtradas, 21,9% dos pixels da folha têm padrão não uniforme
(código 9). Nas mesmas imagens sem ruído, filtradas do mesmo jeito, são só 1,4%, e o código 8 (nenhum vizinho
menor que o centro, típico de regiões lisas) sobe de 17,3% para 37,3%. Como as folhas e o filtro são os
mesmos, a diferença vem do ruído. Treinado com imagens com ruído, o LBP + SVM classifica todas as 91 imagens de
teste sem ruído como *Acer palmatum* (18,7% de acurácia;
[9.7](09_modelo_e_imagem_nova.md#97-condições-diferentes-das-do-treino)). Parte do que o LBP aprendeu foi o
ruído que sobrou depois do filtro, e não só a textura da folha.

## 7.4 Resumo

| Descritor | Parâmetros | Tamanho | Invariâncias |
|---|---|---|---|
| HOG | recorte 128×128, 9 orientações, células 16×16, blocos 2×2, L2-Hys | 1764 | translação e escala (pelo recorte); iluminação (normalização); **não** rotação |
| Hu | momentos da máscara, −sinal(h)·log₁₀\|h\| | 7 | translação, escala e rotação; no espelhamento, só o $h_7$ muda (troca de sinal) |
| LBP | uniforme, P = 8, R = 1, histograma dentro da máscara | 10 | rotação (modo `uniform`); brilho monotônico; **não** ao nível de ruído |

As invariâncias foram conferidas na prática com as imagens de teste giradas, espelhadas e sem ruído
([9.7](09_modelo_e_imagem_nova.md#97-condições-diferentes-das-do-treino)). Com a folha girada 90°, o HOG + SVM
acerta 18,7%, o LBP + SVM 84,6% e o Hu + SVM 100%. Sem ruído, o LBP + SVM cai para 18,7%.
