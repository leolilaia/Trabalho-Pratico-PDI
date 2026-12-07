# 6. Segmentação

A segmentação é opcional no enunciado, mas foi usada porque dois descritores dependem dela: os momentos de Hu
são calculados sobre a **máscara** da folha, e o HOG e o LBP usam a máscara para recortar a folha e ignorar o
fundo ([cap. 7](07_descritores.md)). Ela é aplicada às imagens filtradas pelo Non-Local Means, o filtro
escolhido.

## 6.1 Como funciona

A segmentação tem três passos: limiarização por Otsu, morfologia para limpar a máscara e escolha do maior
contorno.

### Limiarização por Otsu

O método de Otsu escolhe automaticamente o limiar $t$ que melhor separa o histograma em dois grupos (aqui,
fundo claro e folha escura). Para cada $t$ possível, ele calcula a **variância entre classes**:

$$
\sigma_B^2(t) = \omega_0(t)\, \omega_1(t)\, \big[\mu_0(t) - \mu_1(t)\big]^2
$$

$\omega_0, \omega_1$ são as frações de pixels abaixo e acima de $t$, e $\mu_0, \mu_1$ são as médias de cada
grupo. O limiar escolhido é o que maximiza $\sigma_B^2$. Isso equivale a minimizar a variância dentro de cada
grupo. Com `THRESH_BINARY_INV`, os pixels **acima** do limiar (fundo claro) viram 0 e os demais (folha) viram
255, então a folha fica branca na máscara.

### Abertura e fechamento

São operações morfológicas com um elemento estruturante $B$ (uma elipse 5×5, praticamente um disco de raio 2):

- **Erosão** $A \ominus B$: um pixel só continua branco se o elemento inteiro, centrado nele, couber dentro da
  região branca. Encolhe a região.
- **Dilatação** $A \oplus B$: um pixel fica branco se o elemento, centrado nele, tocar a região branca.
  Expande a região.
- **Abertura** $A \circ B = (A \ominus B) \oplus B$: remove pontos isolados e estruturas mais finas que o
  elemento, e quase não altera o resto.
- **Fechamento** $A \bullet B = (A \oplus B) \ominus B$: fecha pequenos buracos e falhas dentro da região.

### Maior contorno preenchido

Depois da morfologia, podem sobrar manchas soltas (sujeira, sombras). O `cv2.findContours` com
`RETR_EXTERNAL` encontra só os contornos externos de cada região branca, e fica o de **maior área**, que é a
folha. Desenhado preenchido (`cv2.FILLED`), ele também tapa os buracos internos da folha (reflexos e nervuras
claras que ficaram acima do limiar).

## 6.2 Implementação

```python
def segmentar_imagem(imagem, kernel=5):
    _, mascara = cv2.threshold(imagem, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    elemento = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, elemento)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, elemento)
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contornos:                      # nada segmentado: usa a imagem inteira
        return np.full_like(imagem, 255)
    final = np.zeros_like(imagem)
    cv2.drawContours(final, [max(contornos, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)
    return final
```

- `segmentar(imagens)` aplica `segmentar_imagem()` a todas as imagens e devolve um array de máscaras
  (folha = 255, fundo = 0).
- O tamanho do elemento estruturante fica em `PARAMETROS["kernel_morfologia"] = 5` e é gravado no modelo.
- Se nada for segmentado, a máscara vira a imagem inteira, para a pipeline não parar. Isso não aconteceu em
  nenhuma das 301 imagens.

## 6.3 Resultados

- **301 máscaras**, uma por imagem filtrada.
- **Limiar de Otsu:** em média 186,5 (de 154 a 211). O fundo fica perto de 255 e as folhas têm nível médio
  entre 103 e 159, então há uma separação clara no histograma.
- **Área da folha:** em média 26,6% da imagem 256×256 (de 10,9% a 47,1%). Por espécie: *Lagerstroemia*
  39,3%, *Ginkgo* 33,2%, *Citrus* 28,6%, *Acer* 16,7% e *Nerium* 15,2%.
- **Fidelidade:** a máscara obtida da imagem com ruído e filtrada foi comparada com a máscara da imagem
  original sem ruído, pela interseção sobre união (IoU, 1 = idênticas). Com o Non-Local Means, a IoU média é
  **0,9916** (mínima 0,9427). Ou seja, depois do filtro a segmentação recupera praticamente a mesma silhueta
  da imagem limpa. Sem filtro, a IoU média cai para 0,9734 e a mínima para 0,7349. Esse ponto é retomado na
  seção 5 ([cap. 10](10_impacto_do_ruido.md)).

![Máscaras obtidas](../resultados/mascaras.png)

*Arquivo: [`resultados/mascaras.png`](../resultados/mascaras.png), gerado por `figura_mascaras()`.* Na linha
de cima, a imagem filtrada com o contorno da máscara em laranja; na de baixo, a máscara binária. Há uma imagem
por espécie (a primeira de cada uma).

## 6.4 Efeitos da morfologia que vale conhecer

- **Pecíolos finos somem.** A abertura com a elipse 5×5 remove estruturas com menos de ≈ 5 pixels de largura
  na imagem 256×256. Na Flavia isso quase não importa, porque as folhas já vêm sem pecíolo, mas nas imagens
  externas ([cap. 9](09_modelo_e_imagem_nova.md)) o pecíolo fino ficou de fora da máscara. Isso é bom: deixa
  a silhueta comparável à das folhas da base.
- **Pecíolos grossos ficam.** Um pecíolo mais largo que o elemento sobrevive à abertura e muda a silhueta. Foi
  o que causou o único erro entre as imagens externas testadas ([cap. 9](09_modelo_e_imagem_nova.md#96-outros-testes-com-imagens-externas)).
- **O pecíolo alado da *Citrus* faz parte da silhueta.** Ele é largo e continua na máscara, o que ajuda a
  distinguir *Citrus* da outra folha elíptica, a *Lagerstroemia*.

## 6.5 Limitações

- **Depende de fundo claro e uniforme.** Num fundo escuro, o `THRESH_BINARY_INV` inverteria tudo e o "objeto"
  seria o fundo. Num fundo com textura (folhagem, grama), o Otsu não separa a folha. Isso apareceu na busca
  por imagens externas: a maioria das fotos de folhas na planta não serve ([cap. 9](09_modelo_e_imagem_nova.md#95-imagens-externas-usadas)).
- **Uma folha por imagem.** Com várias folhas, só a maior é considerada.
- **Sombras e reflexos fortes** podem se juntar à folha ou abrir falhas na borda, e isso muda a silhueta.
