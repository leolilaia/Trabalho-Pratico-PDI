# 4. Ruído

## 4.1 Como funciona

O modelo escolhido é o **ruído gaussiano aditivo**, um dos modelos vistos em aula. Cada pixel da imagem
original $f$ recebe um valor aleatório independente $\eta$, sorteado de uma distribuição normal:

$$
g(x, y) = f(x, y) + \eta(x, y), \qquad \eta \sim \mathcal{N}(\mu, \sigma^2), \qquad
p(z) = \frac{1}{\sqrt{2\pi}\,\sigma}\, e^{-\frac{(z-\mu)^2}{2\sigma^2}}
$$

Com $\mu = 0$ e $\sigma = 20$, cerca de 68% dos pixels mudam no máximo ±20 níveis de cinza e cerca de 95%
mudam no máximo ±40. É o modelo clássico do ruído eletrônico e térmico de sensores.

## 4.2 Implementação

```python
def aplicar_ruido(imagens, media=0.0, sigma=20.0, seed=42):
    gerador = np.random.default_rng(seed)
    ruido = gerador.normal(media, sigma, size=imagens.shape)
    return np.clip(imagens.astype(np.float64) + ruido, 0, 255).round().astype(np.uint8)
```

| Parâmetro | Valor |
|---|---|
| Modelo | gaussiano aditivo |
| Média | 0 |
| Desvio-padrão σ | 20 (escala de 0 a 255) |
| Semente | 42 (`np.random.default_rng(42)`) |
| Imagens | todas as 301, com o mesmo nível de ruído |

Detalhes da implementação:

- **Um único sorteio para a base inteira.** O array de ruído tem a forma 301×256×256, e a semente fixa
  garante que toda execução gere exatamente o mesmo ruído.
- **Soma em ponto flutuante e corte em [0, 255].** Se a soma fosse feita direto em `uint8`, os valores "dariam
  a volta": 270 viraria 14 e −5 viraria 251, criando pixels pretos no fundo branco e brancos na folha. Por isso
  a soma é feita em `float64` e o resultado é limitado a [0, 255], arredondado e só então convertido para
  `uint8`.
- **O ruído entra depois do pré-processamento**, já na imagem 256×256 em tons de cinza. Se fosse aplicado na
  imagem 1600×1200 antes de reduzir, a média feita pelo `INTER_AREA` dividiria a variância do ruído por cerca
  de 39 (6,25² pixels por pixel final), e o σ efetivo seria bem menor que 20.

**Por que σ = 20?** É o valor do exemplo do enunciado. Ele degrada bastante a imagem (o SSIM médio cai para
0,35), mas a folha continua reconhecível, então os filtros têm o que recuperar.

## 4.3 Efeito medido

Comparando cada imagem com ruído com a sua original (média ± desvio-padrão nas 301 imagens):

| Versão | MSE | PSNR (dB) | SSIM |
|---|---|---|---|
| Com ruído, sem filtro | 254,66 ± 20,02 | 24,08 ± 0,34 | 0,3475 ± 0,0278 |

### Por que o MSE ficou em ≈ 255, e não em σ² = 400

Sem o corte em [0, 255], o MSE esperado seria a variância do ruído, $\sigma^2 = 400$. O valor medido é menor
por causa do **fundo branco**:

- **72,2% dos pixels das imagens originais estão em 250 ou mais**, ou seja, são fundo quase branco. Num pixel
  em 255, a metade positiva do ruído é cortada pelo limite de 255 e o erro fica só com a metade negativa. O
  erro quadrático médio cai então para $\sigma^2/2 = 200$.
- **Nos pixels da folha**, com níveis de cinza médios entre 103 e 159, o corte praticamente não acontece, e o
  erro quadrático médio fica em ≈ $\sigma^2 = 400$.

Medido na base: o MSE do ruído é **200,0** nos pixels de fundo (≥ 250) e **396,5** no resto. A média ponderada,
$0{,}722 \times 200{,}0 + 0{,}278 \times 396{,}5 \approx 254{,}6$, reproduz o MSE da tabela. O desvio-padrão
de ±20 entre imagens vem da área da folha: imagens com folhas maiores têm mais pixels sem corte e MSE maior. O
MSE médio é 280,9 em *Lagerstroemia* (folha ocupa 39% da imagem) e 231,5 em *Nerium* (15%).

O corte também desloca a média do fundo. O valor esperado da parte negativa do ruído é
$-\sigma/\sqrt{2\pi} \approx -8$, então o fundo com ruído fica, em média, perto de 247 em vez de 255.

### Por que o SSIM caiu tanto (0,35)

O SSIM compara média, contraste e estrutura em janelas pequenas (7×7). Numa janela de fundo liso, o contraste
da original é zero ($\sigma_x \approx 0$), e o termo de contraste/estrutura do SSIM vira

$$
\frac{2\sigma_{xy} + C_2}{\sigma_x^2 + \sigma_y^2 + C_2} \approx \frac{C_2}{\sigma_y^2 + C_2}
\approx \frac{58{,}5}{136 + 58{,}5} \approx 0{,}30,
$$

em que $C_2 = (0{,}03 \cdot 255)^2 \approx 58{,}5$ e $\sigma_y^2 \approx 136$ é a variância do ruído depois
do corte em 255. Como quase três quartos da imagem são fundo, o SSIM médio fica perto de 0,3. O SSIM é muito
sensível a ruído em regiões planas, e é justamente aí que os bons filtros mais recuperam
([cap. 5](05_filtragem_e_metricas.md)).

## 4.4 Exemplos antes e depois

Na figura, a linha de cima tem a imagem original (a primeira de cada espécie) e a linha de baixo, a mesma
imagem com ruído. É a figura pedida na seção 3.2 do enunciado.

![Exemplos de imagens antes e depois do ruído](../resultados/exemplos_ruido.png)

*Arquivo: [`resultados/exemplos_ruido.png`](../resultados/exemplos_ruido.png), gerado por `figura_ruido()`.*

## 4.5 Papel na pipeline

- As **imagens com ruído** são a entrada dos três filtros.
- As **imagens originais** são a referência das métricas MSE, PSNR e SSIM.
- Na seção 5, as imagens com ruído e sem filtro formam a versão (b) da base ([cap. 10](10_impacto_do_ruido.md)).
- A imagem nova da seção 4 **não** recebe ruído artificial ([cap. 9](09_modelo_e_imagem_nova.md#92-como-classificar_imagem-funciona)).
