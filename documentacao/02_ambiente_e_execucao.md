# 2. Ambiente, instalação e execução

## 2.1 Ambiente testado

| Item | Versão |
|---|---|
| Sistema | macOS, processador Apple M2 |
| Python | 3.14.7 |
| numpy | 2.5.5 |
| opencv-python | 5.1.0.95 |
| scikit-image | 0.26.0 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| joblib | 1.6.0 (instalado junto com o scikit-learn) |

São as bibliotecas permitidas na seção 6 do enunciado. O joblib, que salva o modelo, é dependência do
scikit-learn e é a própria sugestão da seção 4. O resto vem da biblioteca padrão do Python (`argparse`,
`copy`, `csv`, `collections`, `pathlib`). As versões da tabela estão fixadas em
[`requirements.txt`](../requirements.txt), na pasta do projeto.

## 2.2 Instalação

O ambiente virtual (`.venv`) isola as bibliotecas do trabalho do Python do sistema.

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**Windows** (PowerShell ou Prompt de Comando)

```bat
py -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

O `requirements.txt` instala exatamente as versões testadas (seção 2.1), inclusive a do scikit-learn usada
para gerar o modelo salvo. Se o `pip` não encontrar alguma dessas versões para o seu Python (por exemplo,
numa versão bem mais antiga do Python), instale as bibliotecas sem fixar a versão:
`.venv/bin/pip install numpy opencv-python scikit-image scikit-learn matplotlib` (no Windows,
`.venv\Scripts\pip ...`). Nesse caso, veja a observação sobre versões na seção 2.5.

No Python instalado pelo Homebrew (macOS), o `pip install` fora de um ambiente virtual é bloqueado com o erro
`externally-managed-environment` (PEP 668). Por isso o venv é obrigatório nesse caso.

## 2.3 Base de dados

1. Baixe o arquivo `Leaves.tar.bz2` (cerca de 966 MB):
   <https://sourceforge.net/projects/flavia/files/Leaf%20Image%20Dataset/1.0/Leaves.tar.bz2/download>
2. Extraia as imagens em `dados/flavia/`, ao lado do `pipeline_pdi.py`. Pode extrair a base inteira (1907
   imagens): a pipeline só lê os arquivos das faixas de numeração das 5 espécies. A busca é recursiva, então
   a subpasta `Leaves/` criada pela extração não atrapalha.
3. Para usar outra pasta, rode com `--base caminho/da/pasta`.

Só as 301 imagens das 5 espécies são usadas (168 MB em `dados/flavia/`). A base não vai no `.zip`: o
enunciado pede algumas imagens de exemplo e o link (pasta [`amostras/`](../amostras/)).

## 2.4 Como executar

Os comandos são dados a partir da pasta do projeto. No Windows, troque `.venv/bin/python` por
`.venv\Scripts\python`.

| Comando | O que faz | Tempo (Apple M2) |
|---|---|---|
| `.venv/bin/python pipeline_pdi.py` | Pipeline completa: gera tudo em `resultados/` e o modelo em `modelo/` | ≈ 35 s |
| `.venv/bin/python pipeline_pdi.py --classificar foto1.jpg foto2.png` | Só classifica as imagens indicadas com o modelo salvo. Não precisa da base | ≈ 2 s |
| `.venv/bin/python pipeline_pdi.py --calibrar` | Só testa uma grade de parâmetros dos filtros e salva `resultados/calibracao_filtros.csv` ([cap. 5](05_filtragem_e_metricas.md#52-calibração-dos-parâmetros)) | — |
| `.venv/bin/python pipeline_pdi.py --base OUTRA_PASTA` | Pipeline completa lendo a base de outra pasta | ≈ 35 s |

A execução completa imprime 11 blocos, na ordem da pipeline:

1. **Base de dados**: número de imagens por espécie, total e resolução original.
2. **Ruído**: parâmetros e figura de exemplo.
3. **Filtragem**: parâmetros de cada filtro.
4. **Métricas**: tabela de MSE, PSNR e SSIM, filtro escolhido e justificativa.
5. **Segmentação**: número de máscaras e figura.
6. **Descritores**: tamanho de cada vetor.
7. **Classificação**: tamanho do treino e do teste, tabela das 9 combinações e matrizes de confusão.
8. **Gráfico de acurácia**.
9. **Modelo salvo e imagem nova**: melhor combinação e classe prevista para cada imagem de `imagens_novas/`.
10. **Seção 5**: tabela das versões da base (na divisão da pipeline e em média nas 20 divisões) e respostas
    diretas às duas perguntas do enunciado.
11. **Robustez (análise complementar)**: as 9 combinações em 20 divisões treino/teste e a acurácia dos modelos
    com SVM nas imagens de teste giradas, espelhadas e sem ruído.

Exemplo de saída do `--classificar`:

```
$ .venv/bin/python pipeline_pdi.py --classificar imagens_novas/Ginkgo_biloba_1.jpg imagens_novas/Acer_palmatum_2.png
imagens_novas/Ginkgo_biloba_1.jpg: Ginkgo biloba
imagens_novas/Acer_palmatum_2.png: Acer palmatum
```

## 2.5 Reprodutibilidade

- **Semente fixa.** `SEED = 42` é usado no gerador do ruído (`np.random.default_rng(42)`), na divisão
  treino/teste (`train_test_split(..., random_state=42)`), na validação cruzada da seção 5 e da robustez
  (`StratifiedKFold(shuffle=True, random_state=42)`), nas 20 divisões da robustez
  (`StratifiedShuffleSplit(n_splits=20, test_size=0.3, random_state=42)`) e no `SVC(random_state=42)`.
- **Mesmos resultados a cada execução.** A saída de execuções separadas foi comparada linha a linha e é
  idêntica (conferido de novo em 04/12/2026, depois da análise de robustez). A única diferença aparece no
  bloco 9 quando o conteúdo de `imagens_novas/` muda.
- **Parâmetros num só lugar.** Todos os parâmetros das etapas ficam no dicionário `PARAMETROS`, no topo do
  `.py`. O dicionário inteiro é gravado junto com o modelo, e o resumo vai para
  [`resultados/parametros_usados.txt`](../resultados/parametros_usados.txt).
- **Versões das bibliotecas.** As versões testadas estão em `requirements.txt`. Com versões muito
  diferentes, as últimas casas decimais podem mudar (por exemplo, se a implementação do Non-Local Means no
  OpenCV mudar). Ao carregar o modelo com outra versão do scikit-learn, aparece um aviso
  (`InconsistentVersionWarning`). A versão usada no treino fica gravada no próprio modelo (`versao_sklearn`).

## 2.6 Mensagens de erro comuns

| Mensagem | Causa | O que fazer |
|---|---|---|
| `Pasta da base não encontrada: ...` | A base não foi extraída em `dados/flavia/` | Extrair a base lá ou usar `--base` |
| `Cada classe precisa de pelo menos 30 imagens: confira a pasta da base.` | Extração incompleta ou pasta errada | Conferir a pasta |
| `Não foi possível ler a imagem: ...` | Caminho errado ou formato que o OpenCV não lê | Conferir o caminho; usar JPG, PNG, BMP ou TIFF |
| `FileNotFoundError` com `modelo_final.joblib` | `--classificar` sem o modelo salvo | Rodar a pipeline completa uma vez, ou copiar `modelo/modelo_final.joblib` |
| `externally-managed-environment` | `pip install` fora do ambiente virtual | Criar e usar o `.venv` (seção 2.2) |
