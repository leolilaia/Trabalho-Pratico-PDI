# 3. Base de dados (Flavia)

## 3.1 A base

| Item | Valor |
|---|---|
| Nome | Flavia (*Leaf Image Dataset*) |
| Conteúdo completo | 1907 imagens de folhas de 32 espécies de plantas |
| Página do projeto | <http://flavia.sourceforge.net> |
| Download | <https://sourceforge.net/projects/flavia/files/Leaf%20Image%20Dataset/1.0/Leaves.tar.bz2/download> (≈ 966 MB) |
| Imagens | JPEG colorido, 1600×1200 pixels, uma folha por imagem sobre fundo branco |
| Usado no trabalho | 5 espécies, 301 imagens |

**Referência (formato IEEE):**

S. G. Wu, F. S. Bao, E. Y. Xu, Y.-X. Wang, Y.-F. Chang, and Q.-L. Xiang, "A leaf recognition algorithm for
plant classification using probabilistic neural network," in *Proc. IEEE Int. Symp. Signal Processing and
Information Technology (ISSPIT)*, 2007, pp. 11–16, doi: 10.1109/ISSPIT.2007.4458016.

O enunciado também pede que se verifique a licença de uso. A base é pública, com download livre no SourceForge,
e no relatório deve ser citada pela referência acima e pelo link.

## 3.2 Por que a Flavia

- **É pública e conhecida**, com um artigo de referência para citar.
- **Tem fundo branco e uniforme.** O próprio enunciado dá a dica: "bases com o objeto sobre um fundo uniforme
  facilitam a segmentação por limiarização". Nas imagens usadas, a cor do fundo (mediana dos pixels da borda)
  é em média 254,9 numa escala de 0 a 255.
- **Tem uma folha por imagem, em alta resolução**, e todas as 301 imagens usadas têm o mesmo tamanho
  (1600×1200).
- **Bate com o exemplo de escopo** da seção 11 do enunciado: uma base pública de folhas com 5 espécies.

## 3.3 Espécies usadas

O enunciado permite usar só algumas classes da base. A Flavia identifica cada espécie por uma faixa de
numeração dos arquivos (tabela do site do projeto). As faixas ficam no dicionário `CLASSES` do código, e o
índice da classe (0 a 4) segue a ordem da tabela abaixo.

| # | Espécie | Nome popular | Arquivos | Imagens | Treino | Teste | Forma da folha | Área da folha* |
|---|---|---|---|---|---|---|---|---|
| 0 | *Ginkgo biloba* | ginkgo | 2424–2485 | 62 | 43 | 19 | em leque, com um recorte no meio da borda | 33,2% |
| 1 | *Acer palmatum* | bordo-japonês | 1268–1323 | 56 | 39 | 17 | palmada, com 5 a 7 lobos pontudos e profundos | 16,7% |
| 2 | *Nerium oleander* | espirradeira | 2547–2612 | 66 | 46 | 20 | lanceolada: longa, estreita e pontuda | 15,2% |
| 3 | *Lagerstroemia indica* | resedá | 2486–2546 | 61 | 43 | 18 | elíptica, de borda lisa | 39,3% |
| 4 | *Citrus reticulata* | tangerina, mexerica | 3566–3621 | 56 | 39 | 17 | elíptica, com pecíolo alado que parece uma segunda folha menor | 28,6% |
| | **Total** | | | **301** | **210** | **91** | | 26,6% |

\* Área média da máscara da folha, em porcentagem da imagem 256×256 (detalhes no [cap. 6](06_segmentacao.md)).

Todas as classes têm bem mais que as 30 imagens exigidas, e `carregar_base()` para com erro se alguma
tiver menos. O conjunto mistura formas muito diferentes (leque, palmada, lanceolada) com duas espécies de
contorno parecido (as elípticas *Lagerstroemia* e *Citrus*), então o problema não é trivial.

<table>
<tr>
<td align="center"><img src="../amostras/Ginkgo_biloba/2424.jpg" width="150"><br><i>Ginkgo biloba</i> (2424)</td>
<td align="center"><img src="../amostras/Acer_palmatum/1268.jpg" width="150"><br><i>Acer palmatum</i> (1268)</td>
<td align="center"><img src="../amostras/Nerium_oleander/2547.jpg" width="150"><br><i>Nerium oleander</i> (2547)</td>
<td align="center"><img src="../amostras/Lagerstroemia_indica/2486.jpg" width="150"><br><i>Lagerstroemia indica</i> (2486)</td>
<td align="center"><img src="../amostras/Citrus_reticulata/3566.jpg" width="150"><br><i>Citrus reticulata</i> (3566)</td>
</tr>
</table>

Algumas características das imagens que importam nas etapas seguintes:

- **Quase todas as folhas estão sem pecíolo** (o "cabinho"). A exceção é *Citrus*, cujo pecíolo alado faz
  parte do contorno da folha.
- **Dentro de cada espécie, a orientação é parecida.** Por exemplo, as folhas de *Nerium* estão quase sempre
  na diagonal. Isso favorece o HOG, que não é invariante à rotação ([cap. 7](07_descritores.md)).
- **O tom das folhas varia por espécie.** Em tons de cinza, o nível médio da folha vai de 103 (*Citrus*, a
  mais escura) a 159 (*Lagerstroemia*, a mais clara e mais próxima do fundo branco). Isso pesa na segmentação
  das imagens com ruído ([cap. 10](10_impacto_do_ruido.md)).

## 3.4 Leitura e pré-processamento

A função `carregar_base()` percorre a pasta (busca recursiva por `*.jpg`), ignora arquivos fora das faixas
das 5 espécies e aplica `preprocessar_imagem()` a cada imagem:

1. **Leitura** com `np.fromfile` + `cv2.imdecode` (função `ler_imagem()`). O `cv2.imread` comum falha no
   Windows quando o caminho tem acentos, e o caminho deste projeto tem ("4° período", "Comp. Gráfica").
2. **Conversão para tons de cinza** (`cv2.COLOR_BGR2GRAY`), que calcula a luminância
   $Y = 0{,}299\,R + 0{,}587\,G + 0{,}114\,B$. Ruído, filtros, métricas e descritores trabalham num único
   canal.
3. **Imagem quadrada.** A imagem é completada com a cor do fundo até ficar quadrada (1600×1200 →
   1600×1600), centralizada. A cor de preenchimento é a mediana dos pixels da borda, que é o fundo. Isso evita
   distorcer a folha ao redimensionar: esticar 4:3 para 1:1 mudaria a forma e, portanto, os descritores.
4. **Redimensionamento para 256×256** com `cv2.INTER_AREA`, que faz a média dos pixels de cada região e evita
   *aliasing* numa redução de 6,25 vezes. O tamanho 256 preserva bem o contorno (a folha ocupa em média
   ≈ 17 mil pixels) e deixa as etapas pesadas rápidas: o Non-Local Means e a difusão anisotrópica rodam em
   301 imagens várias vezes.

O resultado é um array `uint8` de forma 301×256×256. Essas são as **imagens originais de referência** (sem
ruído) usadas para calcular MSE, PSNR e SSIM. A função também devolve os rótulos (0 a 4), os caminhos dos
arquivos e a contagem por classe. A resolução original encontrada (`{'1600×1200': 301}`) é registrada em
`parametros_usados.txt`.

## 3.5 O que vai na entrega

A seção 8 do enunciado pede "algumas imagens de exemplo da base e o link para a base completa (não envie a
base inteira)". Por isso:

- [`amostras/`](../amostras/) tem 3 imagens de cada espécie (15 arquivos, a primeira, uma do meio e a última
  de cada faixa) e o [`LEIAME.txt`](../amostras/LEIAME.txt) com link, faixas de arquivos, referência e
  instruções.
- `dados/flavia/` (168 MB) **não** vai no `.zip`.

As amostras pertencem à base e, portanto, não servem como "imagem nova" na seção 4. Elas servem só para
testar o comando `--classificar` sem baixar a base.
