# Protocolo experimental do TFinal

## Objetivo

Reproduzir os resultados do SimpleTM (ICLR 2025) e investigar experimentalmente a contribuição de seus módulos da arquitetura por meio de trocas e ablações controladas.

## Configurações experimentais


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

Cada variante será comparada individualmente em relação ao baseline.

## Datasets e hiperparâmetros (o baseline, do artigo original)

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
| Níveis SWT | 3 | 1 |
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
- Total: 6 configurações (baseline + 5 variantes) x 2 datasets x 5 seeds = 60 treinamentos.

## Métricas

- MSE e MAE.
- Número de parâmetros totais e treináveis.
- Tempo total de treinamento.
- Tempo médio por época.
- Melhor época segundo a validação.
- Quantidade de épocas executadas.

Os resultados serão agregados por média e desvio padrão entre as cinco seeds, quando possível.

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

Os logs completos dessas execuções teste estão em `docs/testes_iniciais/`.