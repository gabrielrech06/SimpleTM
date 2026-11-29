# Mapeamento dos módulos do SimpleTM

Paper: [SimpleTM: A Simple Baseline for Multivariate Time Series Forecasting (ICLR 2025)](https://proceedings.iclr.cc/paper_files/paper/2025/file/27c546ab1e4f1d7d638e6a8dfbad9a07-Paper-Conference.pdf).

## 1. Problema e motivação

O SimpleTM é uma arquitetura para previsão de séries temporais multivariadas (MTSF). O objetivo é prever os próximos **H** valores de **C** variáveis a partir de uma janela histórica de comprimento **L**. O modelo precisa capturar dependências temporais, dependências entre variáveis e padrões em diferentes escalas temporais.

A motivação dos autores é construir uma arquitetura **especializada e leve**, usando técnicas de processamento de sinais e uma adaptação do self-attention, em vez de usar Transformers gigantescos ou adaptar LLMs especificamente para essa tarefa. Nos nossos experimentos, usamos L = H = 96, com 7 variáveis no ETTh1 e 21 no Weather.

## 2. Visão geral da arquitetura

O fluxo de processamento do SimpleTM é composto pelas seguintes etapas:

1. Normalização da entrada.
2. Embedding linear da dimensão temporal.
3. Decomposição multiescala via SWT.
4. Projeções Q, K e V.
5. Geometric Product Attention.
6. Projeção e reconstrução via ISWT.
7. Conexões residuais, LayerNorm e FFN.
8. LayerNorm final do encoder.
9. Projeção para o horizonte de previsão.
10. Desnormalização da saída.

Os passos 3 a 7 formam um bloco do encoder, que é repetido uma vez no ETTh1 e 4 vezes no Weather. A previsão de todo o horizonte é realizada diretamente, sem um decoder autoregressivo.

### 2.1 Dimensões dos tensores

Considerando **B** como o batch size, **C** como o número de variáveis e **m** como o número de níveis de decomposição da SWT:

| Etapa | Dimensões |
|---|---|
| Entrada | B x 96 x C |
| Normalização | B x 96 x C |
| Embedding | B x C x 32 |
| SWT | B x C x (m+1) x 32 |
| Q, K e V após permutação | B x 32 x (m+1) x C |
| Scores de atenção | B x (m+1) x 32 x 32 |
| ISWT | B x C x 32 |
| Residuais, FFN e normalização | B x C x 32 |
| Projeção final e desnormalização | B x 96 x C |

Cada token representa uma posição latente em determinada escala, contendo informações dos C canais. A atenção opera entre essas posições latentes, considerando em conjunto as variáveis.

### 2.2 Localização dos módulos no código

| Arquivo | Classe | Responsabilidade |
|---|---|---|
| `model/SimpleTM.py` | Model | Arquitetura geral |
| `layers/Embed.py` | DataEmbedding_inverted | Embedding da entrada |
| `layers/SWTAttention_Family.py` | WaveletEmbedding | SWT e ISWT |
| `layers/SWTAttention_Family.py` | GeomAttentionLayer | Integração da decomposição, atenção e reconstrução |
| `layers/SWTAttention_Family.py` | GeomAttention | Cálculo da atenção geométrica |
| `layers/DWTAttention_Family.py` | DWTDecomposition, DWTReconstruction, DWTQKVProjection, DWTOutputProjection, DWTGeomAttentionLayer | DWT/IDWT, projeções independentes por banda e atenção geométrica na variante E6 |
| `layers/Transformer_Encoder.py` | EncoderLayer | Residuais, FFN e LayerNorm |
| `layers/Transformer_Encoder.py` | Encoder | Empilhamento dos blocos |

## 3. Normalização, embedding e projeção de saída

### 3.1. Normalização da entrada

**Localização:** `model/SimpleTM.py`, método `forecast()`.

Antes do embedding, é feito uma normalização por amostra e por variável, calculando a média e o desvio padrão ao longo da dimensão temporal.

$$
\mu_{b,c} = \frac{1}{L}\sum_{t=1}^{L}X_{b,t,c}
$$

$$
\sigma_{b,c} = \sqrt{\frac{1}{L}\sum_{t=1}^{L}(X_{b,t,c}-\mu_{b,c})^2+\epsilon}
$$

$$
Z_{b,t,c} = \frac{X_{b,t,c}-\mu_{b,c}}{\sigma_{b,c}}
$$

O objetivo é reduzir a influência das diferenças de magnitude, média e variância entre as janelas temporais. A entrada e a saída possuem dimensões B x L x C. As estatísticas calculadas possuem dimensões B x 1 x C e são reutilizadas na desnormalização da previsão. Além disso, o pré-processamento em `data_provider/data_loader.py` usa um StandardScaler ajustado sobre o conjunto de treinamento, que diferentemente da normalização interna do modelo, suas estatísticas são fixas.

### 3.2. Embedding invertido

**Localização:** `layers/Embed.py`, classe `DataEmbedding_inverted`.

O embedding aplica uma projeção linear sobre a dimensão temporal de cada variável. Inicialmente, o tensor é permutado de B x L x C para B x C x L. Em seguida, aplica-se:

$$
\tilde{x}_c = W_e z_c + b_e
$$

Nos nossos experimentos, a projeção transforma o histórico de 96 observações de cada variável em uma representação latente de 32 dimensões.

- Entrada: B x C x 96.
- Saída: B x C x 32.
- Parâmetros treináveis: 3,104.
- Dropout: 0.1.

Os pesos da projeção são compartilhados entre todas as variáveis. Cada dimensão latente representa uma combinação linear aprendida das observações históricas. O SimpleTM não usa positional encoding explícito nem atributos adicionais de calendário, como anotações de dia/mes/ano. A representação resultante é encaminhada ao encoder, onde será realizada a decomposição multiescala via SWT.

### 3.3. Projeção de saída e desnormalização

**Localização:** `model/SimpleTM.py`, método `forecast()`.

Após o encoder, uma camada linear transforma as 32 dimensões latentes de cada variável nos 96 valores previstos.

$$
\hat{z}_c = W_o u_c + b_o
$$

- Entrada: B x C x 32.
- Saída após permutação: B x 96 x C.
- Parâmetros treináveis: 3,168.

A previsão é desnormalizada usando as estatísticas calculadas na entrada:

$$
\hat{Y}_{b,t,c} = \sigma_{b,c}\hat{Z}_{b,t,c}+\mu_{b,c}
$$

A desnormalização recupera a escala recebida pelo modelo (que já passou pelo StandardScaler no pré-processamento). O horizonte completo é previsto em uma única passagem, sem decodificação autoregressiva.

## 4. Stationary Wavelet Transform (SWT)

**Localização:** `layers/SWTAttention_Family.py`, classe `WaveletEmbedding`, método `swt_decomposition()`.

A SWT realiza uma decomposição multiescala sobre a representação latente de cada variável, permitindo que o modelo processe separadamente padrões de diferentes escalas.

São usados 2 filtros convolucionais unidimensionais:

- Passa-baixa (h): gera coeficientes de aproximação.
- Passa-alta (g): gera coeficientes de detalhe.

Para a wavelet Haar (db1), os filtros iniciais são:

$$
h = \frac{1}{\sqrt{2}}[1,1]
$$

$$
g = \frac{1}{\sqrt{2}}[1,-1]
$$

Diferentemente da DWT convencional, a SWT não realiza downsampling. O comprimento da representação é preservado em todos os níveis, usando stride 1, padding circular e convoluções dilatadas.

### 4.1. Decomposição multiescala

A decomposição é realizada recursivamente para cada nível $s \in \{0, \dots, m-1\}$:

Partindo do embedding:

$$
a_t^{(0)} = \tilde{x}_t
$$

A decomposição é realizada recursivamente:

$$
a_t^{(s+1)} = \sum_k h^{(s)}(k)a_{t+k}^{(s)}
$$

$$
d_t^{(s+1)} = \sum_k g^{(s)}(k)a_{t+k}^{(s)}
$$

Os filtros de cada nível são versões dilatadas dos filtros originais, com dilatação = 2^s. A cada nível, apenas os coeficientes de aproximação são encaminhados para a próxima decomposição. Ao final, são armazenados a última aproximação e os detalhes de todos os níveis.

Para 3 níveis:

$$
U = [a^{(3)},d^{(3)},d^{(2)},d^{(1)}]
$$

### 4.2. Implementação

A decomposição é realizada usando `F.conv1d()` do PyTorch com `groups=C`, caracterizando convoluções depthwise (por canal, aqui nesse contexto váriavel, então não mistura informações entre diferentes variáveis). Cada variável possui seus próprios filtros, mas os filtros de uma variável são compartilhados entre os níveis de decomposição. Os filtros são inicializados com os coeficientes obtidos da biblioteca PyWavelets e são treináveis no baseline. Como a SWT atua sobre o embedding aprendido, suas escalas correspondem a padrões na representação latente, não necessariamente a frequências físicas da série temporal original.

### 4.3. Dimensões

- Entrada: B x C x 32.
- Saída: B x C x (m+1) x 32.

| Dataset | Wavelet | Kernel | Níveis | Escalas | Saída |
|---|---|---:|---:|---:|---|
| ETTh1 | db1 | 2 | 3 | 4 | B x 7 x 4 x 32 |
| Weather | db4 | 8 | 1 | 2 | B x 21 x 2 x 32 |

A SWT permite processar diferentes escalas sem perder a resolução da representação latente, mantendo 32 posições em todas elas. A saída é encaminhada às projeções Q, K e V e ao mecanismo de atenção geométrica.

## 5. Inverse Stationary Wavelet Transform (ISWT)

**Localização:** `layers/SWTAttention_Family.py`, classe `WaveletEmbedding`, método `swt_reconstruction()`.

Após o processamento dos coeficientes pela atenção geométrica, a ISWT junta as informações das diferentes escalas em uma única representação latente. A reconstrução ocorre na ordem inversa da decomposição, começando pelo nível mais amplo e reduzindo progressivamente a dilatação. Em cada nível, os coeficientes de aproximação e detalhe passam por filtros de síntese passa-baixa e passa-alta, respectivamente.

Considerando C_f como uma convolução dilatada com o filtro f, a implementação realiza:

$$
\hat{a}^{(s-1)} =
\frac{
\mathcal{C}_{h_r}(\hat{a}^{(s)})
+
\mathcal{C}_{g_r}(\hat{d}^{(s)})
}{2}
$$

A divisão por 2 está presente na implementação original, mesmo não estando explícito na equação 6 do paper.

- Entrada: B x C x (m+1) x 32.
- Saída: B x C x 32.

Assim como na SWT, os filtros de síntese são específicos por variável, compartilhados entre os níveis e treináveis no baseline. Como os coeficientes são modificados pela atenção e os filtros de síntese são aprendidos independentemente, não existe garantia de reconstrução exata do embedding original. O objetivo é produzir uma representação refinada que incorpore as informações processadas em diferentes escalas.

### 5.1. Quantidade de parâmetros

Considerando **C** variáveis, **K** coeficientes por filtro e **N** camadas do encoder:

$$
P_{\mathrm{SWT+ISWT}} = 4CKN
$$

| Dataset | SWT | ISWT | Total |
|---|---:|---:|---:|
| ETTh1 | 28 | 28 | 56 |
| Weather | 1344 | 1344 | 2688 |

### 5.2. Discrete Wavelet Transform (DWT) e sua inversa (IDWT)

**Localização:** `layers/DWTAttention_Family.py`, classes `DWTDecomposition`, `DWTReconstruction`, `DWTQKVProjection`, `DWTOutputProjection` e `DWTGeomAttentionLayer`.

A DWT usa filtros passa-baixa e passa-alta, assim como a SWT, mas realiza downsampling por um fator de 2 a cada nível de decomposição. Partindo de uma representação latente de comprimento 32, cada nível reduz progressivamente o comprimento dos coeficientes de aproximação e detalhe:

$$
a_t^{(s+1)} = \sum_k h(k)a_{2t+k}^{(s)}
$$

$$
d_t^{(s+1)} = \sum_k g(k)a_{2t+k}^{(s)}
$$

As equações omitem os deslocamentos de alinhamento dos filtros nas bordas do sinal. Na implementação definitiva do experimento E6, os filtros de análise (`dec_lo[::-1]`, `dec_hi[::-1]`) e de síntese (`rec_lo`, `rec_hi`) são treináveis por variável (`groups=C`) e inicializados pelo PyWavelets conforme a família wavelet de cada dataset (`db1` no ETTh1 e `db4` no Weather). A decomposição usa convoluções *depthwise* com `stride=2` (`F.conv1d`) e a reconstrução usa convoluções transpostas com `stride=2` (`F.conv_transpose1d`).

Quando o filtro possui comprimento maior que 2 (`padding = dec_len // 2 - 1 > 0`, caso de `db4` com comprimento 8 e `padding=3`), a decomposição aplica extensão periódica (indexação circular) antes da convolução, e a reconstrução dobra periodicamente as contribuições das bordas (`index_add` módulo `2 * L`), mantendo as dimensões exatas a cada nível. Para `db1` (`dec_len = 2`), `padding = 0`.

Diferentemente da SWT, os filtros não precisam ser dilatados a cada nível, já que o downsampling já reduz a resolução da representação. Na implementação, `DWTDecomposition` retorna as bandas na ordem $[d^{(1)}, \dots, d^{(m)}, a^{(m)}]$, com comprimentos:

| Dataset | Wavelet | Níveis | Comprimentos SWT | Comprimentos DWT (`[d^(1), ..., d^(m), a^(m)]`) |
|---|---|---:|---|---|
| ETTh1 | db1 | 3 | 32, 32, 32, 32 | 16, 8, 4, 4 |
| Weather | db4 | 1 | 32, 32 | 16, 16 |

Na `DWTGeomAttentionLayer`, a entrada é decomposta uma única vez pela DWT e as mesmas bandas são reutilizadas como entrada das projeções de Q, K e V. Como os coeficientes da DWT possuem comprimentos diferentes entre os níveis, `DWTQKVProjection` e `DWTOutputProjection` utilizam projeções lineares independentes por banda (`nn.Linear(T_s, T_s)`), com dropout `geomattn_dropout=0.5` em Q, K e V, e a atenção geométrica é aplicada separadamente em cada banda (`apply_dwt_attention`). A IDWT realiza a reconstrução na ordem inversa da decomposição, recuperando o comprimento latente original de 32 posições. Com essas projeções por banda, o total de parâmetros do modelo passa de 12.856 para 10.168 no ETTh1 e de 34.880 para 26.688 no Weather, mantendo a mesma quantidade de parâmetros nos filtros wavelet ($4CKN$). A redução da quantidade de tokens diminui o custo teórico da atenção, cuja complexidade é quadrática em relação ao comprimento da sequência.

### 5.3. Experimentos relacionados

**E2 Filtros fixos:** congelar os filtros de análise e síntese nos valores originais de inicialização (db1 ou db4), preservando a decomposição multiescala e a atenção. O objetivo é avaliar a contribuição da adaptação dos filtros.

**E3 Escala única:** remover a SWT e a ISWT, preservando as projeções QKV, a atenção geométrica e os demais componentes do encoder. A implementação usa `unsqueeze(-2)` e `squeeze(-2)` para manter a compatibilidade dimensional exigida pelo encoder.

**E6 DWT + IDWT:** substituir a SWT e a ISWT por DWT e IDWT com filtros treináveis (`db1`/`db4`), extensão periódica, reutilização da decomposição para Q, K e V e projeções lineares independentes por banda, reduzindo a quantidade de tokens processados pela atenção.

## 6. Geometric Product Attention

**Localização:** `layers/SWTAttention_Family.py`, classes `GeomAttentionLayer` e `GeomAttention`.

O módulo modifica a self-attention convencional para considerar tanto o alinhamento quanto a complementaridade geométrica entre tokens.

### 6.1. Projeções Q, K e V

Depois da SWT, são aplicadas 3 projeções lineares independentes sobre a dimensão latente de tamanho 32:

$$
Q^{(s)}=U^{(s)}W_Q+b_Q
$$

$$
K^{(s)}=U^{(s)}W_K+b_K
$$

$$
V^{(s)}=U^{(s)}W_V+b_V
$$

Cada projeção usa dropout de 0.5. Os pesos são compartilhados entre variáveis e escalas dentro de cada camada. Após a permutação, os tensores possuem dimensões B x 32 x (m+1) x C. Cada token representa uma posição latente em determinada escala, contendo informações de todas as variáveis.

### 6.2. Produto geométrico

O produto geométrico é composto pelo produto escalar e pelo produto exterior:

$$
qk=q\cdot k+q\wedge k
$$

O produto escalar mede o alinhamento entre os vetores:

$$
q\cdot k=\|q\|\|k\|\cos\theta
$$

O produto exterior gera um bivetor, cuja magnitude corresponde à área do paralelogramo formado pelos vetores:

$$
\|q\wedge k\|=\|q\|\|k\||\sin\theta|
$$

A magnitude pode ser calculada eficientemente sem construir explicitamente o bivetor:

$$
\|q\wedge k\|=
\sqrt{\|q\|^2\|k\|^2-(q\cdot k)^2}
$$

### 6.3. Implementação da atenção geométrica

O código calcula 2 matrizes de scores:

$$
D_{ij}=q_i\cdot k_j
$$

$$
W_{ij}=\|q_i\wedge k_j\|
$$

Os scores são combinados usando o hiperparâmetro alpha:

$$
S=\frac{(1-\alpha)D+\alpha W}{\sqrt{C}}
$$

A saída da atenção é dada por:

$$
O=\operatorname{Dropout}(\operatorname{softmax}(S))V
$$

O baseline usa alpha = 0.3 e dropout de atenção igual a 0.1. A orientação do bivetor não é usada. A atenção é calculada independentemente para cada escala, entre as 32 posições latentes multivariadas.

### 6.4. Dimensões

| Tensor | Dimensões |
|---|---|
| Q, K e V | B x 32 x (m+1) x C |
| Scores e pesos de atenção | B x (m+1) x 32 x 32 |
| Saída da atenção | B x 32 x (m+1) x C |

Depois da atenção, a saída é permutada, passa por uma projeção linear e é encaminhada à ISWT. As 4 projeções lineares (Q, K, V e saída) possuem, juntas, 4,224 parâmetros treináveis por camada. O mecanismo geométrico não adiciona parâmetros treináveis.

No experimento E6, a quantidade de posições latentes varia entre as escalas devido ao downsampling da DWT. A entrada é decomposta uma única vez pela DWT, as projeções Q, K, V e de saída são independentes por banda (`nn.Linear(T_s, T_s)`), e a atenção geométrica é aplicada separadamente em cada banda, gerando uma matriz de atenção de dimensões B x T_s x T_s.

A quantidade total de scores de atenção por amostra e camada passa a ser:

$$
\sum_s T_s^2
$$

| Dataset | Scores SWT | Scores DWT | Redução teórica |
|---|---:|---:|---:|
| ETTh1 | 4096 | 352 | 91.41% |
| Weather | 2048 | 512 | 75.00% |

Para manter a consistência da regularização L1 entre bandas de tamanhos distintos, a `DWTGeomAttentionLayer` calcula a média dos valores absolutos dos scores ponderada por $T_s^2$.

### 6.5. Experimento relacionado

**E1: Geometric Product Attention --> Dot-product Attention:** substituir o cálculo dos scores geométricos pelo produto escalar convencional, equivalente a alpha = 0.

A implementação evita o cálculo desnecessário do wedge product (`dot_product_only=True` em `GeomAttention`), permitindo avaliar também o impacto no custo computacional. O objetivo é investigar a contribuição do produto exterior na modelagem das dependências entre tokens multivariados.

## 7. Layer Normalization (LayerNorm)

**Localização:** `layers/Transformer_Encoder.py`, classe `EncoderLayer` (`norm1` e `norm2`) e `model/SimpleTM.py`, normalização final do encoder.

A LayerNorm é usada após cada conexão residual e ao final do encoder, com o objetivo de controlar a magnitude e a distribuição das ativações intermediárias.

Considerando um vetor de D dimensões:

$$
\mu=\frac{1}{D}\sum_{i=1}^{D}x_i
$$

$$
\sigma^2=\frac{1}{D}\sum_{i=1}^{D}(x_i-\mu)^2
$$

$$
y_i=\gamma_i\frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta_i
$$

Os parâmetros gamma e beta são treináveis e permitem ajustar a escala e o deslocamento das ativações normalizadas. No SimpleTM, a normalização é aplicada sobre a última dimensão do tensor B x C x 32, independentemente para cada amostra e variável. Cada camada do encoder possui 2 instâncias de LayerNorm. Além disso, existe uma LayerNorm depois do último bloco.

- ETTh1: 3 instâncias.
- Weather: 9 instâncias.

### 7.1. RMSNorm

A Root Mean Square Normalization, proposta por Zhang e Sennrich (2019), simplifica a LayerNorm removendo a centralização pela média.

$$
y_i=\gamma_i\frac{x_i}{\sqrt{\frac{1}{D}\sum_{j=1}^{D}x_j^2+\epsilon}}
$$

A RMSNorm controla a magnitude das ativações, mas não apresenta invariância a deslocamentos aditivos. Sua implementação no PyTorch possui apenas o parâmetro gamma, sem beta.

### 7.2. Experimento relacionado

**E4: LayerNorm --> RMSNorm:** substituir todas as instâncias de LayerNorm do encoder por RMSNorm, usando `nn.RMSNorm(d_model, eps=1e-5)`.

| Dataset | Parâmetros LayerNorm | Parâmetros RMSNorm |
|---|---:|---:|
| ETTh1 | 192 | 96 |
| Weather | 576 | 288 |

## 8. Conexões residuais e Feed-Forward Network

**Localização:** `layers/Transformer_Encoder.py`, classe `EncoderLayer`.

Cada camada do encoder possui 2 conexões residuais: uma envolvendo o módulo de atenção e outra envolvendo a FFN.

$$
u=\operatorname{LN}_1(x+\operatorname{Dropout}(F(x)))
$$

$$
z=\operatorname{LN}_2(u+\operatorname{FFN}(u))
$$

O módulo F representa a SWT, as projeções, a Geometric Product Attention e a ISWT. As conexões residuais permitem preservar informações da representação anterior, favorecendo a propagação dos gradientes e a aprendizagem de refinamentos sobre a entrada. A normalização ocorre depois das somas residuais, caracterizando uma arquitetura Post-LN.

### 8.1. Feed-Forward Network

A FFN é implementada usando 2 Conv1D com kernel de tamanho 1, equivalentes a projeções lineares compartilhadas entre as variáveis.

$$
\operatorname{FFN}(u)=W_2\operatorname{GELU}(W_1u+b_1)+b_2
$$

- Dimensão de entrada: 32.
- Dimensão intermediária: 32.
- Dimensão de saída: 32.
- Dropout: 0.1 após cada transformação (depois da GELU na primeira).
- Parâmetros treináveis: 2.112 por camada.

Diferentemente de Transformers convencionais, a configuração usada não realiza expansão da dimensão intermediária.

### 8.2. Experimento relacionado

**E5: Blocos residuais --> Blocos não residuais:** remover as duas somas residuais de cada camada do encoder, preservando a atenção, a FFN, os dropouts e as normalizações.

## 9. Função de perda e treinamento

**Localização:** `experiments/exp_long_term_forecasting.py`, `layers/SWTAttention_Family.py` e `layers/DWTAttention_Family.py`.

O treinamento usa o MSE como função de perda preditiva, juntamente com um termo de regularização L1 sobre os scores de atenção:

$$
\mathcal L=\mathcal L_{\mathrm{MSE}}+\lambda\mathcal R_{\mathrm{attn}}
$$

O termo de regularização corresponde à média dos valores absolutos dos scores de atenção antes do softmax:

$$
\mathcal R_{\mathrm{attn}}=\operatorname{mean}(|S|)
$$

O código usa exclusivamente o termo de regularização retornado pela primeira camada do encoder (`attn[0]`).

- ETTh1: lambda = 0.0005.
- Weather: lambda = 0.00005.

A regularização atua sobre os scores de atenção, e não diretamente sobre os pesos treináveis do modelo.

### 9.1. Protocolo de treinamento

- Otimizador: AdamW.
- Scheduler: OneCycleLR, atualizado a cada batch.
- pct_start: 0.2.
- Máximo de épocas: 10.
- Early stopping patience: 3.
- Seleção do checkpoint: menor MSE de validação.
- Mixed precision: desativada.

Durante a validação, apenas o MSE é usado, sem o termo de regularização. Essas configurações foram preservadas em todos os experimentos E0-E6.