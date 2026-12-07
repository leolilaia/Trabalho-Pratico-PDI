# 10. Impacto do ruído e da filtragem (seção 5 do enunciado)

## 10.1 O que o enunciado pede

Usando a **melhor combinação de descritor e classificador**, repetir a extração de descritores, o treino e o
teste em três versões da base:

- **(a)** imagens originais, sem ruído;
- **(b)** imagens com ruído, sem filtragem;
- **(c)** imagens com ruído, filtradas com o filtro escolhido.

Depois, comparar as três acurácias e responder a duas perguntas: **a filtragem melhorou a classificação? O
filtro com melhor SSIM também levou à melhor classificação?**

## 10.2 Como foi feito

`analisar_impacto_ruido()` usa a melhor combinação, **Hu + SVM**, e para cada versão da base:

1. segmenta as imagens (Otsu + morfologia + maior contorno);
2. extrai os momentos de Hu;
3. treina um `Pipeline` novo (`StandardScaler` + SVM) com as **mesmas 210 imagens de treino** e testa nas
   **mesmas 91 imagens de teste** da classificação principal;
4. faz uma **validação cruzada estratificada de 5 partes só dentro do treino**
   (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), para medir a variação da acurácia sem tocar
   nas imagens de teste;
5. repete o treino e o teste nas **20 divisões treino/teste** da análise de robustez
   ([8.8](08_classificacao.md#88-robustez-as-9-combinações-em-20-divisões)) e compara cada versão com a (b), **divisão a
   divisão**. Com 91 imagens de teste, uma diferença de 1 ou 2 imagens pode ser sorte da divisão, e a
   comparação na mesma divisão mostra se ela se repete.

A versão (c) foi feita com **os três filtros**, e não só com o escolhido. Assim dá para responder à segunda
pergunta comparando filtros de SSIM diferentes.

## 10.3 Resultados

[`analise_ruido.csv`](../resultados/analise_ruido.csv):

| Versão da base | SSIM médio | Acurácia no teste | Validação cruzada no treino | Média em 20 divisões | Comparada com (b) nas 20 divisões |
|---|---|---|---|---|---|
| (a) Originais, sem ruído | 1,0000 | 98,9% | 95,7% ± 2,6 | 96,3% ± 1,9 | +1,3 pp; melhor em 14, empate em 3, pior em 3 |
| (b) Com ruído, sem filtro | 0,3475 | 95,6% | 94,3% ± 3,2 | 95,0% ± 2,5 | — |
| (c) Com ruído + Média 7×7 | 0,8849 | 98,9% | 94,8% ± 3,1 | 96,5% ± 1,8 | +1,5 pp; melhor em 13, empate em 4, pior em 3 |
| **(c) Com ruído + Non-Local Means** ← escolhido | **0,9378** | **100,0%** | 95,2% ± 3,4 | **96,7% ± 1,9** | +1,7 pp; melhor em 15, empate em 3, pior em 2 |
| (c) Com ruído + Difusão anisotrópica | 0,9207 | 100,0% | 94,3% ± 3,2 | 96,6% ± 1,7 | +1,6 pp; melhor em 16, empate em 0, pior em 4 |

pp = pontos percentuais. "Melhor em 15" quer dizer que, em 15 das 20 divisões, a versão teve acurácia maior
que a versão (b) na mesma divisão.

![Impacto do ruído e da filtragem](../resultados/analise_ruido.png)

*Arquivo: [`resultados/analise_ruido.png`](../resultados/analise_ruido.png). Hu + SVM em cada versão da base.
Ponto azul: média nas 20 divisões; barra: ± 1 desvio-padrão; losango vazio: acurácia na divisão da pipeline.*

Quais imagens de teste erraram em cada versão, na divisão da pipeline:

| Versão | Erros | Imagens erradas (real → previsto) |
|---|---|---|
| (a) Originais | 1 | 2484.jpg (*Ginkgo* → *Lagerstroemia*) |
| (b) Com ruído | 4 | 2491.jpg (*Lagerstroemia* → *Ginkgo*), 2493.jpg (*Lagerstroemia* → *Acer*), 2509.jpg (*Lagerstroemia* → *Acer*), 2524.jpg (*Lagerstroemia* → *Citrus*) |
| (c) Média 7×7 | 1 | 2484.jpg (*Ginkgo* → *Lagerstroemia*) |
| (c) Non-Local Means | 0 | — |
| (c) Difusão anisotrópica | 0 | — |

## 10.4 Respostas às perguntas do enunciado

**A filtragem melhorou a classificação?** Sim. Na divisão da pipeline, a acurácia sem filtro foi 95,6% (4 erros)
e, com o Non-Local Means, o filtro escolhido, 100% (nenhum erro). Os três filtros ficaram em 98,9% ou mais,
acima da versão sem filtro. Nas 20 divisões, a melhora se mantém, mas é menor: de 95,0% para 96,7% em média
(+1,7 ponto), com o NLM melhor que a versão sem filtro em 15 divisões, empatado em 3 e pior em 2. Os outros dois
filtros também melhoraram a média (+1,5 e +1,6 ponto).

**O filtro com melhor SSIM também levou à melhor classificação?** Sim, mas por pouco. Na divisão da pipeline, o
Non-Local Means, de maior SSIM (0,9378), teve a maior acurácia (100%), empatado com a difusão anisotrópica
(SSIM 0,9207), e a média 7×7, de menor SSIM entre os filtros (0,8849), teve a menor (98,9%). Nas 20 divisões,
as médias seguem a mesma ordem do SSIM (NLM 96,7%, difusão 96,6%, média 96,5%), mas a diferença entre o melhor
e o pior filtro é de só 0,2 ponto, bem menor que o desvio-padrão de cada um (≈ 1,8 ponto). O filtro de maior
SSIM ficou à frente, mas, para o Hu + SVM, os três filtros praticamente empatam: o que faz diferença é filtrar.

## 10.5 Por que o efeito do ruído é pequeno, e de onde vêm os erros

O Hu é calculado **só sobre a máscara** ([cap. 7](07_descritores.md#72-momentos-invariantes-de-hu)). O ruído
só afeta a classificação se estragar a **segmentação**. Comparando a máscara de cada versão com a máscara da
imagem original (IoU, 1 = idênticas), nas imagens de teste:

| Versão | IoU médio da máscara (teste) |
|---|---|
| (b) Com ruído, sem filtro | 0,9718 |
| (c) Média 7×7 | 0,9827 |
| (c) Difusão anisotrópica | 0,9887 |
| (c) Non-Local Means | 0,9915 |

- **Sem filtro, a segmentação ainda funciona razoavelmente.** O Otsu separa o fundo (≈ 255) das folhas (nível
  médio de 103 a 159). A abertura, o fechamento e o maior contorno removem a maior parte dos pontos soltos
  causados pelo ruído. Por isso a acurácia cai pouco: de 98,9% para 95,6% na divisão da pipeline e de 96,3%
  para 95,0% em média nas 20 divisões.
- **Os 4 erros sem filtro são todos de *Lagerstroemia*,** a folha mais clara da base (nível de cinza médio
  159, chegando a 176), a mais próxima do fundo e do limiar de Otsu (≈ 187 em média nas imagens filtradas).
  Com ruído de σ = 20,
  pixels da folha passam do limiar e a borda da máscara fica corroída. Em três dos quatro erros, a máscara sem
  filtro ficou bem diferente da máscara da imagem limpa (IoU de 0,735 a 0,893). Com a silhueta deformada, o
  Hu muda e a folha é confundida.
- **Os filtros devolvem máscaras quase iguais às das imagens limpas** (IoU de 0,98 a 0,99). O Non-Local Means
  dá as máscaras mais fiéis, o que é coerente com o seu SSIM mais alto e com a sua acurácia, a maior entre os
  filtros, ainda que por pouco nas 20 divisões.
- **O único erro das originais (2484.jpg) não vem do ruído,** porque ali a máscara é a da própria imagem limpa.
  É uma folha de *Ginkgo* que fica perto da fronteira com *Lagerstroemia* no espaço dos momentos de Hu, e ela
  também erra com a média 7×7.

## 10.6 Cuidados na interpretação

- **Cada imagem de teste vale 1,1 ponto percentual.** A diferença entre a versão sem filtro e o Non-Local
  Means (95,6% → 100%) é de 4 imagens. A diferença entre as originais (98,9%) e o Non-Local Means (100%) é de
  **uma** imagem e não quer dizer que filtrar seja melhor que não ter ruído.
- **As 20 divisões confirmam a direção, mas não o tamanho, das diferenças.** Na divisão da pipeline, filtrar
  com o NLM ganhou 4,4 pontos; em média nas 20 divisões, o ganho é de 1,7 ponto. Essa divisão foi favorável ao
  Hu ([8.8](08_classificacao.md#88-robustez-as-9-combinações-em-20-divisões)). Nas 20 divisões, as originais e as filtradas
  ficam praticamente empatadas (96,3% contra 96,5% a 96,7%).
- **A comparação divisão a divisão é mais sensível que as médias.** O desvio-padrão de cada versão nas 20
  divisões (≈ 2 pontos) é maior que as diferenças entre as médias, porque a dificuldade de cada divisão afeta
  todas as versões ao mesmo tempo. Comparando na mesma divisão, os filtros ganharam da versão sem filtro em 13 a
  16 das 20 e perderam em 2 a 4.
- **A validação cruzada no treino separa pouco as versões.** Com só 210 imagens, ela varia mais (desvio de ≈ 3
  pontos) e vai de 94,3% a 95,7%: a versão sem filtro empata com a difusão anisotrópica (94,3%), e a das
  originais é a melhor (95,7%).
- **A análise vale para Hu + SVM.** Como o Hu depende só da silhueta, ele é pouco sensível ao ruído.
  Descritores que usam diretamente os níveis de cinza, como o LBP, provavelmente seriam mais afetados. A seção 5
  com LBP não foi feita, porque o enunciado pede a análise só com a melhor combinação, mas o teste da
  [9.7](09_modelo_e_imagem_nova.md#97-condições-diferentes-das-do-treino) dá uma pista: o LBP + SVM treinado com imagens
  com ruído acerta só 18,7% das imagens de teste sem ruído, enquanto o Hu + SVM acerta todas.

## 10.7 Resumo para o relatório

1. O ruído gaussiano de σ = 20 derrubou o SSIM de 1 para 0,35, mas a acurácia de Hu + SVM só caiu de 98,9%
   para 95,6% (em média nas 20 divisões, de 96,3% para 95,0%), porque o descritor depende só da silhueta e a
   segmentação resistiu razoavelmente ao ruído.
2. A filtragem recuperou a acurácia: na divisão da pipeline, 98,9% com a média e 100% com a difusão
   anisotrópica e com o Non-Local Means. Nas 20 divisões, os três filtros ganham da versão sem filtro em 13 a 16
   divisões, com +1,5 a +1,7 ponto em média.
3. O filtro de maior SSIM (Non-Local Means) também teve a maior acurácia (empatado com a difusão na divisão da
   pipeline e 0,1 ponto acima dela na média das 20 divisões) e gerou as máscaras mais parecidas com as das
   imagens limpas. Mas a diferença entre os três filtros é pequena (0,2 ponto entre o melhor e o pior): para o
   Hu + SVM, o que mais importa é filtrar.
4. O efeito da filtragem é real, mas pequeno: ≈ 1,7 ponto em média, e não os 4,4 pontos da divisão da pipeline
   (1 imagem de teste = 1,1 ponto). A conclusão qualitativa (filtrar ajuda, e o filtro de maior SSIM fica à
   frente) se mantém nas 20 divisões.
