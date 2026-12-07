# 5. Filtragem, métricas e escolha do filtro

Três filtros foram aplicados às 301 imagens com ruído: **média**, **Non-Local Means** e **difusão
anisotrópica**, os três sugeridos no enunciado. Cada imagem filtrada foi comparada com a original sem ruído por
MSE, PSNR e SSIM, e o melhor filtro seguiu para as próximas etapas.

## 5.1 Os três filtros

### Média 7×7

**Como funciona.** Cada pixel vira a média aritmética dos pixels de uma janela $m \times n$ centrada nele:

$$
\hat f(x, y) = \frac{1}{mn} \sum_{(s, t) \in S_{xy}} g(s, t)
$$

É um filtro passa-baixas linear. Para ruído independente, a média de 49 pixels divide a variância do ruído
por 49 (σ de 20 cai para ≈ 2,9). O preço é que bordas e detalhes finos também são borrados, porque o filtro
trata do mesmo jeito os pixels de fundo e os da folha.

**Implementação.** `filtro_media()` → `cv2.blur(imagem, (7, 7))`. Na borda da imagem, o OpenCV reflete os
pixels (`BORDER_REFLECT_101`).

**Parâmetro:** janela 7×7, escolhida pela calibração (seção 5.2).

### Non-Local Means (NLM)

**Como funciona.** Em vez de fazer a média dos vizinhos próximos, o NLM faz a média ponderada de pixels
**parecidos**, onde quer que estejam numa janela de busca. A semelhança entre dois pixels $p$ e $q$ é medida
comparando as vizinhanças (*patches*) em torno deles:

$$
\hat f(p) = \frac{1}{C(p)} \sum_{q \in S(p)} w(p, q)\, g(q), \qquad
w(p, q) = \exp\!\left(-\frac{d^2(p, q)}{h^2}\right), \qquad
C(p) = \sum_{q \in S(p)} w(p, q)
$$

$d^2(p, q)$ é a diferença quadrática média entre os *patches* 7×7 centrados em $p$ e em $q$, e $S(p)$ é a
janela de busca 21×21 em volta de $p$. *Patches* parecidos recebem peso perto de 1 e *patches* diferentes,
peso perto de 0. O parâmetro $h$ controla a força: com $h$ grande, até *patches* bem diferentes entram na
média (remove mais ruído e mais detalhe); com $h$ pequeno, quase só o próprio pixel conta (sobra ruído).

Por que funciona tão bem aqui: as imagens têm muita redundância. O fundo branco e o interior da folha se
repetem em toda parte, então cada pixel encontra dezenas de *patches* parecidos para fazer a média. Um pixel
da borda da folha só se parece com outros pixels de borda, então folha e fundo não se misturam e a borda
continua nítida.

**Implementação.** `filtro_nlm()` →
`cv2.fastNlMeansDenoising(imagem, None, h=18, templateWindowSize=7, searchWindowSize=21)`.

**Parâmetros:** $h = 18$ (escolhido pela calibração), *patch* 7×7 e janela de busca 21×21 (os valores
recomendados na documentação do OpenCV).

### Difusão anisotrópica de Perona–Malik

**Como funciona.** A imagem é tratada como uma distribuição de calor que se espalha entre pixels vizinhos,
mas com um coeficiente de condução que **diminui nas bordas**:

$$
\frac{\partial I}{\partial t} = \operatorname{div}\!\big(g(\lVert \nabla I \rVert)\, \nabla I\big), \qquad
g(s) = e^{-(s/\kappa)^2}
$$

Discretizada com os 4 vizinhos (norte, sul, leste, oeste), cada iteração faz:

$$
I^{t+1}_{i,j} = I^{t}_{i,j} + \gamma \sum_{d \in \{N,\,S,\,L,\,O\}} g\big(|\nabla_d I^{t}_{i,j}|\big)\, \nabla_d I^{t}_{i,j},
\qquad \nabla_N I_{i,j} = I_{i-1,j} - I_{i,j} \;\; \text{(e análogos)}
$$

O parâmetro $\kappa$ separa o que é ruído do que é borda:

- Entre dois pixels vizinhos com ruído σ = 20, a diferença típica é σ√2 ≈ 28, e $g(28) = e^{-(28/40)^2}
  \approx 0{,}61$: há troca de intensidade, e o ruído é suavizado.
- Na borda folha/fundo, a diferença é de 100 ou mais, e $g(100) = e^{-6{,}25} \approx 0{,}002$: quase nada
  passa, e a borda é preservada.

O passo $\gamma$ precisa ser no máximo 1/4 para o esquema com 4 vizinhos ser estável. Foi usado
$\gamma = 0{,}2$.

**Implementação própria** em NumPy (`difusao_anisotropica()`), sem função pronta:

```python
u = imagem.astype(np.float64)
for _ in range(iteracoes):
    p = np.pad(u, 1, mode="edge")      # borda replicada: diferença zero, sem fluxo para fora
    diferencas = (p[:-2, 1:-1] - u,    # vizinho de cima
                  p[2:, 1:-1] - u,     # vizinho de baixo
                  p[1:-1, 2:] - u,     # vizinho da direita
                  p[1:-1, :-2] - u)    # vizinho da esquerda
    u = u + gamma * sum(np.exp(-(d / kappa) ** 2) * d for d in diferencas)
return np.clip(u, 0, 255).round().astype(np.uint8)
```

**Parâmetros:** 15 iterações, $\kappa = 40$ (os dois escolhidos pela calibração) e $\gamma = 0{,}2$.

## 5.2 Calibração dos parâmetros

Os parâmetros não foram chutados. A opção `--calibrar` (função `calibrar_filtros()`) testa uma grade de valores
de cada filtro num subconjunto de **60 imagens** (as 12 primeiras de cada classe), com o mesmo ruído da
pipeline, e mede o SSIM e o PSNR médios. Para cada filtro, ficou o valor de **maior SSIM médio**, que é o
critério principal do enunciado. Resultado ([`calibracao_filtros.csv`](../resultados/calibracao_filtros.csv)):

| Filtro | Parâmetros | SSIM médio | PSNR médio (dB) |
|---|---|---|---|
| Média | 3×3 | 0,7858 | 28,70 |
| Média | 5×5 | 0,8718 | 28,31 |
| Média | **7×7** | **0,8812** ← maior SSIM | 27,47 |
| Média | 9×9 | 0,8720 | 26,66 |
| Non-Local Means | h = 10 | 0,8038 | 26,64 |
| Non-Local Means | h = 12 | 0,8585 | 28,31 |
| Non-Local Means | h = 15 | 0,9251 | 30,01 |
| Non-Local Means | **h = 18** | **0,9354** ← maior SSIM | 30,32 |
| Non-Local Means | h = 20 | 0,9347 | 30,29 |
| Non-Local Means | h = 25 | 0,9295 | 30,02 |
| Difusão anisotrópica | 10 iterações, κ = 20 | 0,7530 | 27,97 |
| Difusão anisotrópica | 10 iterações, κ = 30 | 0,9008 | 29,52 |
| Difusão anisotrópica | 10 iterações, κ = 40 | 0,9151 | 29,54 |
| Difusão anisotrópica | 15 iterações, κ = 20 | 0,8071 | 28,50 |
| Difusão anisotrópica | 15 iterações, κ = 30 | 0,9149 | 29,47 |
| Difusão anisotrópica | **15 iterações, κ = 40** | **0,9176** ← maior SSIM | 29,25 |
| Difusão anisotrópica | 20 iterações, κ = 20 | 0,8324 | 28,70 |
| Difusão anisotrópica | 20 iterações, κ = 30 | 0,9172 | 29,34 |
| Difusão anisotrópica | 20 iterações, κ = 40 | 0,9151 | 28,98 |
| Difusão anisotrópica | 30 iterações, κ = 20 | 0,8541 | 28,81 |
| Difusão anisotrópica | 30 iterações, κ = 30 | 0,9153 | 29,08 |
| Difusão anisotrópica | 30 iterações, κ = 40 | 0,9085 | 28,55 |

O que a tabela mostra:

- **Média:** janelas pequenas deixam ruído, e janelas grandes borram demais. O SSIM sobe até 7×7 e cai em 9×9.
  Aqui o PSNR e o SSIM discordam: o PSNR prefere a janela 3×3. Pelo critério do enunciado vale o SSIM. A
  tabela de exemplo do enunciado cita "Média 3×3", mas é só um exemplo; com 3×3 o SSIM fica bem pior
  (0,7858).
- **Non-Local Means:** com $h$ = 10 ou 12 sobra ruído. O máximo está em $h = 18$, praticamente empatado com
  $h = 20$, e a partir daí o filtro começa a apagar detalhes.
- **Difusão anisotrópica:** com κ = 20, boa parte das diferenças causadas pelo ruído é tratada como borda e
  não é suavizada (SSIM de 0,75 a 0,85). Com κ = 30 ou 40 o resultado é bom. Com κ = 40, mais iterações
  passam a borrar (30 iterações: 0,9085).

A calibração usa só a qualidade da imagem (comparação com a original). Ela não usa os rótulos das classes nem
o classificador, então a escolha dos parâmetros não depende do resultado da classificação.

## 5.3 Métricas

Cada imagem filtrada $\hat f$ é comparada com a sua original sem ruído $f$ (imagens 256×256, `calcular_metricas()`):

**MSE** (erro quadrático médio; quanto menor, melhor):

$$
\text{MSE} = \frac{1}{MN} \sum_{x=1}^{M} \sum_{y=1}^{N} \big[f(x, y) - \hat f(x, y)\big]^2
$$

**PSNR** (relação sinal-ruído de pico, em dB; quanto maior, melhor), com valor máximo 255:

$$
\text{PSNR} = 10 \log_{10} \frac{255^2}{\text{MSE}}
$$

**SSIM** (índice de similaridade estrutural, de 0 a 1; quanto maior, melhor). Ele compara luminância
($\mu$), contraste ($\sigma$) e estrutura (covariância $\sigma_{xy}$) em janelas locais 7×7 que percorrem a
imagem, e o SSIM da imagem é a média dos valores locais:

$$
\text{SSIM}(x, y) = \frac{(2\mu_x \mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)},
\qquad C_1 = (0{,}01 \cdot 255)^2, \quad C_2 = (0{,}03 \cdot 255)^2
$$

Implementação: `mean_squared_error`, `peak_signal_noise_ratio(..., data_range=255)` e
`structural_similarity(..., data_range=255)` do scikit-image, com os padrões da biblioteca (janela 7×7,
$K_1 = 0{,}01$, $K_2 = 0{,}03$). As métricas são calculadas para **todas as 301 imagens**, e a tabela traz a
média ± o desvio-padrão amostral (`ddof=1`), como pede o enunciado.

## 5.4 Resultados

[`tabela_filtros.csv`](../resultados/tabela_filtros.csv) (média ± desvio-padrão nas 301 imagens):

| Ruído | Filtro | MSE | PSNR (dB) | SSIM |
|---|---|---|---|---|
| Gaussiano (σ = 20) | Sem filtro (referência) | 254,66 ± 20,02 | 24,08 ± 0,34 | 0,3475 ± 0,0278 |
| Gaussiano (σ = 20) | Média 7×7 | 118,02 ± 35,42 | 27,61 ± 1,34 | 0,8849 ± 0,0298 |
| Gaussiano (σ = 20) | **Non-Local Means** | **59,39 ± 8,61** | **30,44 ± 0,65** | **0,9378 ± 0,0300** |
| Gaussiano (σ = 20) | Difusão anisotrópica | 76,21 ± 11,60 | 29,36 ± 0,69 | 0,9207 ± 0,0280 |

Ganho de cada filtro em relação à imagem com ruído:

| Filtro | Redução do MSE | Ganho de PSNR | SSIM |
|---|---|---|---|
| Média 7×7 | −53,7% | +3,53 dB | 0,3475 → 0,8849 |
| Non-Local Means | −76,7% | +6,36 dB | 0,3475 → 0,9378 |
| Difusão anisotrópica | −70,1% | +5,28 dB | 0,3475 → 0,9207 |

Por espécie, o Non-Local Means também vence em todas as classes, nas duas métricas:

| MSE médio | *Ginkgo* | *Acer* | *Nerium* | *Lagerstroemia* | *Citrus* |
|---|---|---|---|---|---|
| Com ruído | 267,7 | 235,6 | 231,5 | 280,9 | 258,1 |
| Média 7×7 | 92,0 | 124,7 | 133,2 | 74,3 | 169,9 |
| Non-Local Means | 50,5 | 65,0 | 60,9 | 51,4 | 70,4 |
| Difusão anisotrópica | 63,2 | 81,8 | 85,8 | 64,4 | 86,5 |

| SSIM médio | *Ginkgo* | *Acer* | *Nerium* | *Lagerstroemia* | *Citrus* |
|---|---|---|---|---|---|
| Com ruído | 0,3161 | 0,3640 | 0,3628 | 0,3194 | 0,3786 |
| Média 7×7 | 0,8990 | 0,9052 | 0,9058 | 0,8766 | 0,8333 |
| Non-Local Means | 0,9452 | 0,9595 | 0,9713 | 0,9089 | 0,8999 |
| Difusão anisotrópica | 0,9325 | 0,9436 | 0,9434 | 0,9000 | 0,8804 |

O desvio-padrão grande do MSE da média (±35,42) vem dessa variação entre espécies, de 74,3 em
*Lagerstroemia* a 169,9 em *Citrus*. O erro de borrar uma borda cresce com o contraste dela. A folha de
*Citrus* é a mais escura (nível de cinza médio 103, contraste de ≈ 150 com o fundo), e a de *Lagerstroemia*
é a mais clara (159, contraste de ≈ 95). Folhas compridas ou recortadas (*Nerium*, *Acer*) têm muito contorno
em relação à área e também sofrem mais com o borramento.

## 5.5 Escolha do filtro

A regra implementada em `escolher_melhor_filtro()` segue o enunciado:

1. Se um filtro tem o melhor resultado nas três métricas (menor MSE, maior PSNR e maior SSIM), ele é o
   escolhido.
2. Se as métricas discordarem, vale o maior SSIM, e a justificativa registra qual filtro venceu em cada
   métrica.

**Resultado:** o Non-Local Means teve o melhor resultado nas três métricas e foi o escolhido. A pipeline
registra: "Non-Local Means teve o melhor resultado nas três métricas." Daqui em diante **só as imagens
filtradas pelo Non-Local Means seguem na pipeline** (`imagens = filtradas[nome_filtro]` em `main()`). O nome
do filtro escolhido também fica gravado no modelo, para que a imagem nova passe pelo mesmo filtro.

## 5.6 Comparação visual

![Comparação dos filtros](../resultados/comparacao_filtros.png)

*Arquivo: [`resultados/comparacao_filtros.png`](../resultados/comparacao_filtros.png), gerado por `figura_filtros()`.*

A figura usa a primeira imagem de *Acer palmatum* (1268.jpg), com o SSIM daquela imagem no título de cada
versão. A linha de baixo amplia o quadrado laranja marcado na original (a região central de 96×96 pixels).

- **Com ruído** (SSIM 0,364): o granulado cobre o fundo e a folha.
- **Média 7×7** (0,897): o ruído some, mas o contorno fica borrado e os dentes da borda e as nervuras
  desaparecem.
- **Non-Local Means** (0,950): o contorno fica nítido e o interior da folha e o fundo ficam lisos. As
  nervuras finas são quase todas apagadas, junto com o ruído.
- **Difusão anisotrópica** (0,931): o contorno também fica nítido, mas sobram manchas suaves no interior e no
  fundo, além de alguns pontos isolados. São picos de ruído cuja diferença para os vizinhos passou de κ, e o
  filtro tratou como borda.

## 5.7 Discussão

- **O NLM venceu por usar a redundância da imagem inteira.** A média e a difusão olham só a vizinhança
  imediata de cada pixel. O NLM procura *patches* parecidos numa janela 21×21, e nestas imagens o fundo e o
  interior da folha se repetem muito.
- **A média é a mais simples e a que mais perde.** Ela não distingue borda de região plana, por isso borra
  justamente o contorno, que é a informação mais importante para a segmentação e para os descritores de forma.
- **A difusão anisotrópica fica no meio.** Ela preserva as bordas, como o NLM, mas é local e não remove bem o
  ruído de baixa frequência (as manchas).
- **O efeito colateral do NLM é apagar a textura fina** (nervuras). Isso quase não afeta os descritores de
  forma (Hu e HOG), mas tira informação do LBP, que é um descritor de textura ([cap. 7](07_descritores.md) e
  [cap. 8](08_classificacao.md)).
