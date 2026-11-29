# SimpleTM: Uma Análise Experimental dos Componentes da Arquitetura para Previsão de Séries Temporais Multivariadas

**Integrantes:**
- Gabriel Gralow Rech
- Vinícius de Oliveira Carvalho

**Disciplina:** UFSM00993 - Aprendizado de Máquina Profundo, Universidade Federal de Santa Maria (UFSM), 2026/2.

## Contextualização e objetivo

Esse repositório contém o código, os scripts de execução, os logs e os resultados consolidados do trabalho experimental baseado no artigo **SimpleTM: A Simple Baseline for Multivariate Time Series Forecasting** (ICLR 2025). O SimpleTM propõe uma arquitetura leve para previsão de séries temporais multivariadas (MTSF) que combina decomposição multiescala via *Stationary Wavelet Transform* (SWT/ISWT) com *Geometric Product Attention*.

O objetivo desse trabalho é reproduzir o baseline original (**E0**) e avaliar experimentalmente, por meio de 6 variantes controladas (**E1-E6**), a contribuição individual de seus principais componentes arquiteturais (atenção geométrica, adaptabilidade dos filtros wavelet, representação multiescala, normalização interna, conexões residuais e substituição da SWT pela DWT) em termos de desempenho preditivo (MSE e MAE), número de parâmetros e custo computacional.

### Créditos ao trabalho original

Esse repositório deriva diretamente da implementação oficial dos autores do SimpleTM:

- **Artigo original:** Hui Chen, Viet Luong, Lopamudra Mukherjee e Vikas Singh. *SimpleTM: A Simple Baseline for Multivariate Time Series Forecasting*, ICLR 2025. Disponível no [OpenReview](https://openreview.net/forum?id=oANkBaVci5) ([PDF](https://openreview.net/pdf?id=oANkBaVci5)).
- **Repositório oficial:** [vsingh-group/SimpleTM](https://github.com/vsingh-group/SimpleTM).
- **Documentação original:** preservada integralmente em [`docs/README_original.md`](docs/README_original.md).

Todos os créditos da arquitetura e da base de código original pertencem aos autores do SimpleTM e aos projetos listados na seção de agradecimentos de `docs/README_original.md`.

## Experimentos (E0-E6)

| Código | Variante | Descrição resumida |
|---|---|---|
| **E0** | Baseline original | Implementação original do SimpleTM (SWT/ISWT treináveis, atenção geométrica com `alpha=0.3`, LayerNorm e conexões residuais). |
| **E1** | Dot-product attention | Substitui a atenção geométrica pela atenção escalar convencional (`alpha=0`, sem cálculo do *wedge product*). |
| **E2** | SWT/ISWT com filtros fixos | Congela os filtros de análise e síntese inicializados pelo PyWavelets (`db1` no ETTh1 e `db4` no Weather). |
| **E3** | Escala única | Remove a SWT e a ISWT, mantendo as projeções QKV e a atenção geométrica em escala única. |
| **E4** | RMSNorm | Substitui todas as instâncias de `LayerNorm` do encoder (blocos e normalização final) por `nn.RMSNorm(d_model, eps=1e-5)`. |
| **E5** | Blocos não residuais | Remove as duas conexões residuais de cada camada do encoder. |
| **E6** | DWT + IDWT | Substitui SWT/ISWT por DWT/IDWT com filtros treináveis (`db1`/`db4`), extensão periódica, decomposição única reutilizada para Q, K e V e projeções lineares independentes por banda. |

As hipóteses e especificações completas de cada variante constam em [`docs/experimentos.md`](docs/experimentos.md) e [`docs/mudancas_codigo.md`](docs/mudancas_codigo.md).

## Protocolo experimental

Todos os 70 treinamentos definitivos foram concluídos sob o mesmo protocolo controlado:

- **Escopo:** 7 configurações (E0-E6) x 2 datasets (ETTh1 e Weather) x 5 seeds (`2025`, `2026`, `2027`, `2028`, `2029`) em processos independentes (`--itr 1`), totalizando **70 treinamentos**.
- **Configuração compartilhada:** `seq_len=96`, `pred_len=96`, `d_model=32`, `d_ff=32`, `batch_size=256`, `alpha=0.3` (exceto E1), máximo de 10 épocas, *early stopping* com paciência 3, otimizador AdamW, scheduler OneCycleLR (`pct_start=0.2`) e seleção do checkpoint pela menor loss MSE de validação.
- **Hiperparâmetros específicos por dataset (seguindo os scripts oficiais):**
  - **ETTh1** (7 variáveis): `e_layers=1`, `wv=db1`, `m=3`, `learning_rate=0.02`, `l1_weight=0.0005`.
  - **Weather** (21 variáveis): `e_layers=4`, `wv=db4`, `m=1`, `learning_rate=0.01`, `l1_weight=0.00005`.

## Resultados consolidados

A tabela a seguir resume MSE e MAE (média ± desvio padrão amostral das 5 seeds) extraídos diretamente de [`results/combined/summary.csv`](results/combined/summary.csv), exibidos com quatro casas decimais:

| Exp. | ETTh1 MSE | ETTh1 MAE | Weather MSE | Weather MAE |
|---|---:|---:|---:|---:|
| **E0** | 0.3678 ± 0.0024 | 0.3935 ± 0.0014 | 0.1565 ± 0.0010 | 0.2024 ± 0.0011 |
| **E1** | 0.3674 ± 0.0022 | 0.3934 ± 0.0011 | 0.1568 ± 0.0008 | 0.2026 ± 0.0008 |
| **E2** | 0.3705 ± 0.0016 | 0.3940 ± 0.0010 | 0.1830 ± 0.0031 | 0.2208 ± 0.0026 |
| **E3** | 0.3703 ± 0.0013 | 0.3936 ± 0.0010 | 0.1810 ± 0.0021 | 0.2190 ± 0.0017 |
| **E4** | 0.3682 ± 0.0016 | 0.3936 ± 0.0013 | 0.1562 ± 0.0008 | 0.2019 ± 0.0008 |
| **E5** | 0.3990 ± 0.0018 | 0.4222 ± 0.0012 | 0.1999 ± 0.0035 | 0.2492 ± 0.0033 |
| **E6** | 0.3690 ± 0.0020 | 0.3947 ± 0.0017 | 0.1586 ± 0.0008 | 0.2046 ± 0.0009 |

Os arquivos CSV consolidados completos (com precisão total, número de parâmetros, tempos por época, *wall time* e curvas de treinamento) estão em:

- [`results/combined/summary.csv`](results/combined/summary.csv): médias e desvios padrão amostrais por `(experiment, dataset)`.
- [`results/combined/metrics.csv`](results/combined/metrics.csv): métricas finais de cada um dos 70 treinamentos individuais.
- [`results/combined/learning_curves.csv`](results/combined/learning_curves.csv): histórico por época (`train_loss`, `val_loss`, `test_loss` e tempo) de todas as execuções.

## Instalação do ambiente

Os experimentos definitivos foram executados em Linux com Conda, Python 3.9, PyTorch `2.8.0+cu128` (CUDA 12.8) e GPU NVIDIA GeForce RTX 3050 Laptop (6 GB).

1. Crie e ative o ambiente Conda a partir do [`environment.yml`](environment.yml):

```bash
conda env create -f environment.yml -n SimpleTM
conda activate SimpleTM
```

2. Instale o PyTorch com suporte a CUDA. O arquivo `environment.yml` original não lista o pacote `torch`, e a variante E4 usa `nn.RMSNorm` (disponível a partir do PyTorch 2.4). Nos experimentos definitivos, foi utilizado PyTorch 2.8.0 com CUDA 12.8:

```bash
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

Caso sua GPU utilize outra versão de CUDA, instale o build correspondente do PyTorch (>= 2.4) conforme as instruções oficiais do PyTorch.

3. Os scripts em `study/` utilizam GNU `time` em `/usr/bin/time` para medir o *wall time*. Em sistemas Debian/Ubuntu, caso não esteja instalado, instale o pacote `time` (`sudo apt install time`).

> Nota sobre Docker: o [`Dockerfile`](Dockerfile) original dos autores permanece no repositório, porém utiliza a imagem `nvcr.io/nvidia/pytorch:22.10-py3`, cuja versão de PyTorch é anterior à 2.4 e não inclui `nn.RMSNorm` (necessária para E4) sem atualização.

## Datasets

Os arquivos de dados não são versionados no Git (listados em `.gitignore`). Apenas os 2 datasets abaixo são necessários para reproduzir os experimentos E0-E6:

| Dataset | Caminho esperado | Fonte original documentada pelos autores |
|---|---|---|
| **ETTh1** | `dataset/ETT-small/ETTh1.csv` | [ETDataset (GitHub)](https://github.com/zhouhaoyi/ETDataset/tree/main) (`ETT-small/ETTh1.csv`) |
| **Weather** | `dataset/weather/weather.csv` | [Autoformer (GitHub)](https://github.com/thuml/Autoformer) (`weather/weather.csv`) |

Os autores do SimpleTM também disponibilizam um pacote com os datasets pré-processados via [Google Drive](https://drive.google.com/file/d/1hTpUrhe1yEIGa9mCiGxM5rDyzlYKAnyx/view?usp=sharing), devendo-se manter os caminhos `dataset/ETT-small/ETTh1.csv` e `dataset/weather/weather.csv` na raiz do repositório.

Os arquivos efetivamente utilizados nos 70 treinamentos apresentam as seguintes características para verificação de integridade (`sha256sum`):

- `dataset/ETT-small/ETTh1.csv`: 17.421 linhas (cabeçalho + 17.420 registros), SHA-256 `f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066`.
- `dataset/weather/weather.csv`: 52.697 linhas (cabeçalho + 52.696 registros), SHA-256 `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63`.

## Execução dos experimentos

Todos os comandos devem ser executados a partir da raiz do repositório, com o ambiente Conda `SimpleTM` ativo e os datasets nos caminhos indicados.

### Baseline (E0)

```bash
mkdir -p logs/baseline
bash study/run_baseline.sh
```

### Variantes E1-E5

Sem filtros, `study/run_experiments.sh` executa apenas as variantes E1 a E5 em ETTh1 e Weather, para as seeds 2025 a 2029:

```bash
bash study/run_experiments.sh
```

### Variante E6 (execução separada)

A variante E6 (DWT + IDWT) não está incluída na execução padrão sem filtros e deve ser chamada explicitamente:

```bash
bash study/run_experiments.sh --experiment E6
```

### Combinação individual

É possível filtrar experimento (`E1`-`E6`), dataset (`ETTh1` ou `Weather`) e seed (`2025`-`2029`), repetindo qualquer opção quando desejado:

```bash
bash study/run_experiments.sh --experiment E1 --dataset ETTh1 --seed 2025
```

### Consolidação dos resultados

O script `study/resume_resultados.py` valida e consolida os logs de `logs/baseline/` e `logs/E1/`-`logs/E6/` nos 3 arquivos CSV:

```bash
python study/resume_resultados.py --input-dir logs --output-dir results/combined
```

## Mecanismo de retomada e reprodução do zero

O script `study/run_experiments.sh` possui proteção contra sobrescrita e retomada automática:

- Antes de treinar cada combinação `(experiment, dataset, seed)`, verifica se o log definitivo `logs/<experiment>/<experiment>_<dataset>_seed<seed>.log` já existe. Em caso positivo, pula a execução.
- Durante o treinamento, a saída é gravada em um arquivo temporário (`*.partial.*`) e só é promovida ao log definitivo quando o processo termina com sucesso. Em caso de falha, o script interrompe imediatamente e preserva o arquivo `.partial.*` para diagnóstico.

Como esse repositório já inclui os 70 logs definitivos em `logs/`, executar `study/run_experiments.sh` diretamente no diretório atual pulará todas as combinações já presentes. Por outro lado, `study/run_baseline.sh` **não** verifica logs existentes e sobrescreve `logs/baseline/E0_*.log` diretamente.

Para reproduzir os experimentos do zero sem sobrescrever os logs e CSVs definitivos, mova o diretório `logs/` (ou trabalhe em um clone separado do repositório) e direcione a consolidação para outra pasta de saída:

```bash
mv logs logs_definitivos
mkdir -p logs/baseline
bash study/run_baseline.sh
bash study/run_experiments.sh
bash study/run_experiments.sh --experiment E6
python study/resume_resultados.py --input-dir logs --output-dir results/reproducao
```

Ao término, os novos logs ficarão em `logs/` e os CSVs em `results/reproducao/`, preservando intactos `logs_definitivos/` e `results/combined/`.

## Documentação

- [`docs/experimentos.md`](docs/experimentos.md): protocolo experimental, hipóteses de E0-E6, hiperparâmetros e ambiente.
- [`docs/modulos.md`](docs/modulos.md): mapeamento arquitetural e detalhamento matemático dos módulos do SimpleTM (incluindo DWT/IDWT do E6).
- [`docs/mudancas_codigo.md`](docs/mudancas_codigo.md): resumo das modificações de código para implementação de E1-E6 e scripts auxiliares.
- [`docs/reproducao_baseline.md`](docs/reproducao_baseline.md): comparação detalhada da reprodução do baseline E0 com os valores reportados no artigo.
- [`docs/README_original.md`](docs/README_original.md): README original dos autores do SimpleTM.

## Estrutura do repositório

```text
SimpleTM/
├── README.md                        # Documentação principal desse trabalho
├── environment.yml                  # Dependências Conda/pip base
├── Dockerfile                       # Dockerfile original dos autores
├── run.py                           # Ponto de entrada de treinamento e teste (opção --experiment E0..E6)
├── model/
│   └── SimpleTM.py                  # Arquitetura principal e seleção das variantes
├── layers/
│   ├── SWTAttention_Family.py       # SWT/ISWT, GeomAttentionLayer e GeomAttention (E0-E3)
│   ├── DWTAttention_Family.py       # DWT/IDWT, projeções por banda e atenção geométrica (E6)
│   ├── Transformer_Encoder.py       # Encoder, EncoderLayer, LayerNorm/RMSNorm e residuais (E4-E5)
│   ├── Embed.py                     # DataEmbedding_inverted
│   └── StandardNorm.py              # Normalização auxiliar original
├── experiments/
│   ├── exp_basic.py                 # Inicialização do modelo e contagem de parâmetros
│   └── exp_long_term_forecasting.py # Loop de treino, validação, early stopping e teste
├── data_provider/                   # Carregamento e particionamento dos datasets
├── utils/                           # Métricas, máscara, time features e utilitários
├── scripts/                         # Scripts originais dos autores por benchmark
├── study/
│   ├── run_baseline.sh              # Execução do baseline E0 (ETTh1 e Weather, 5 seeds)
│   ├── run_experiments.sh           # Execução controlada de E1-E5 e E6 (com retomada)
│   └── resume_resultados.py         # Validação de logs e geração dos CSVs consolidados
├── docs/                            # Documentação técnica do trabalho e README original
├── logs/                            # 70 logs definitivos (baseline/ e E1/..E6/)
├── results/
│   └── combined/                    # CSVs definitivos consolidados de E0-E6
├── dataset/                         # Datasets locais (não versionados no Git)
└── checkpoints/                     # Checkpoints locais (não versionados no Git)
```

## Citação

Caso use o código ou a arquitetura SimpleTM, cite o artigo original dos autores:

```bibtex
@inproceedings{
chen2025simpletm,
title={Simple{TM}: A Simple Baseline for Multivariate Time Series Forecasting},
author={Hui Chen and Viet Luong and Lopamudra Mukherjee and Vikas Singh},
booktitle={The Thirteenth International Conference on Learning Representations},
year={2025},
url={https://openreview.net/forum?id=oANkBaVci5}
}
```