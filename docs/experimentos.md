# Protocolo experimental do TFinal

## Objetivo

Reproduzir os resultados do SimpleTM (ICLR 2025) e investigar experimentalmente a contribuição de seus módulos da arquitetura por meio de trocas e ablações controladas.

## Configurações experimentais

### **E0: SimpleTM original (baseline)**
Usar a implementação original do SimpleTM, sem modificações na arquitetura. Os resultados dessa configuração serão usados como referência para a comparação com as demais variantes.

### **E1: Atenção geométrica --> Dot-product attention**
Substituir a atenção geométrica pela atenção convencional, preservando o restante da arquitetura. *Hipótese: a informação geométrica adicional contribui para modelar dependências entre variáveis.*

### **E2: SWT treinável --> SWT com filtros fixos**
Congelar os filtros originais da decomposição e reconstrução (db1 para ETTh1 e db4 para Weather). *Hipótese: a adaptação dos filtros aos dados melhora a capacidade de representar padrões temporais.*

### **E3: SWT + ISWT --> Processamento em escala única**
Substituir a decomposição e reconstrução multiescala por um caminho direto, mantendo a atenção e o restante do encoder. *Hipótese: a representação multiescala é importante para capturar padrões de diferentes frequências.*

### **E4: LayerNorm --> RMSNorm**
Alterar a técnica de normalização interna do encoder. *Hipótese: a centralização das ativações pode não ser indispensável para a arquitetura.*

### **E5: Blocos residuais --> Blocos não residuais**
Remover as skip connections. *Hipótese: a importância das conexões residuais aumenta com a profundidade do encoder, podendo ter maior impacto no Weather (4 camadas) do que no ETTh1 (1 camada).*

### **E6: SWT + ISWT --> DWT + IDWT**
Substituir a decomposição e reconstrução estacionárias pelas transformadas wavelet discretas convencionais, usando downsampling na decomposição e upsampling na reconstrução. Preservar os filtros treináveis, a família wavelet, a quantidade de níveis de decomposição e a atenção geométrica, adaptando as projeções às novas dimensões de cada escala. *Hipótese: a DWT pode reduzir o custo computacional da atenção devido à menor quantidade de tokens, mas a redução da resolução em cada escala pode prejudicar o desempenho preditivo*.

## Datasets e hiperparâmetros (baseline, do código original)

| Hiperparâmetro | ETTh1 | Weather |
|---|---:|---:|
| Variáveis | 7 | 21 |
| Janela histórica | 96 | 96 |
| Horizonte de previsão | 96 | 96 |
| Camadas do encoder | 1 | 4 |
| d_model | 32 | 32 |
| d_ff | 32 | 32 |
| Learning rate | 0.02 | 0.01 |
| Batch size | 256 | 256 |
| Wavelet | db1 | db4 |
| Níveis de decomposição Wavelet | 3 | 1 |
| Alpha | 0.3 | 0.3 |
| L1 weight | 0.0005 | 0.00005 |

## Protocolo de treinamento (mantém do artigo, só muda usar 5 seeds)

- 5 Seeds: 2025, 2026, 2027, 2028 e 2029.
- Máximo de épocas: 10.
- Early stopping patience: 3.
- Otimizador: AdamW.
- Scheduler: OneCycleLR.
- Seleção do checkpoint: menor loss de validação.
- Particionamento dos dados: conforme a implementação original.
- Total: 7 configurações (baseline + 6 variantes) x 2 datasets x 5 seeds = 70 treinamentos.

## Métricas

- MSE e MAE.
- Número de parâmetros totais e treináveis.
- Tempo acumulado dos loops de treinamento.
- Tempo médio por época.
- Tempo total de execução (wall time).
- Variação percentual de MSE, MAE e tempo de execução em relação ao baseline.
- Melhor época segundo a validação.
- Quantidade de épocas executadas.

Os resultados definitivos das 70 execuções foram agregados por média e desvio padrão amostral entre as cinco seeds e consolidados em `results/combined/` (`summary.csv`, `metrics.csv` e `learning_curves.csv`).

## Ambiente experimental

- Gerenciador de ambientes: Conda.
- Python: 3.9.
- PyTorch: 2.8.0+cu128.
- CUDA (PyTorch): 12.8.
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU (6 GB).

## Reprodução preliminar

Resultados obtidos com o código original e seed 2025:

| Dataset | MSE (artigo) | MAE (artigo) | MSE (reprodução) | MAE (reprodução) |
|---|---:|---:|---:|---:|
| ETTh1 | 0.366 | 0.392 | 0.364609 | 0.392107 |
| Weather | 0.162 | 0.207 | 0.156751 | 0.202479 |

Os logs completos dessas execuções teste estão em `docs/testes_iniciais/`. Os resultados definitivos da reprodução do baseline, considerando as 5 seeds, estão documentados em `docs/reproducao_baseline.md`.