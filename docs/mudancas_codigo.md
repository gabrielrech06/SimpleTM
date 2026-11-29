# Implementação dos experimentos E1-E6

A opção `--experiment` de `run.py` aceita E0 a E6, com E0 como padrão. A configuração efetiva aparece no log e os IDs de E1–E6 incluem a variante e o índice da repetição.

## Arquivos modificados

| Arquivo | Alteração |
|---|---|
| `run.py` | Seleção do experimento pela CLI, registro da configuração e identificação das execuções. |
| `model/SimpleTM.py` | Configura o encoder. E2 congela os filtros de análise e síntese do PyWavelets. E4 troca também a normalização final. E6 encaminha a família wavelet ao módulo DWT. |
| `layers/SWTAttention_Family.py` | E1 usa o produto escalar com alpha = 0. E3 troca SWT e ISWT por uma dimensão de escala única, com atenção geométrica. |
| `layers/DWTAttention_Family.py` | E6 implementa DWT/IDWT com filtros treináveis por variável inicializados pelo PyWavelets (`db1` no ETTh1 e `db4` no Weather), convoluções *depthwise* com `stride=2` na decomposição e transpostas na reconstrução, extensão periódica quando o comprimento do filtro é maior que 2 (`db4`), reutilização de uma única decomposição para Q, K e V, projeções lineares independentes por banda (Q, K, V e saída), atenção geométrica por banda e regularização L1 ponderada por $T_s^2$. |
| `layers/Transformer_Encoder.py` | E4 usa RMSNorm com `eps=1e-5`. E5 remove as 2 somas residuais de cada bloco. |
| `experiments/exp_basic.py` | Registra as contagens de parâmetros totais e treináveis. |
| `experiments/exp_long_term_forecasting.py` | Carrega o checkpoint do experimento no teste isolado. |
| `study/run_experiments.sh` | Executa E1-E5 por padrão ou variantes filtradas (incluindo E6 separadamente via `--experiment E6`), mede o wall time, pula combinações com log definitivo existente e grava em arquivo temporário `.partial` antes de publicar o log final. |
| `study/resume_resultados.py` | Consolida as duas contagens de parâmetros e lê os logs antigos do E0. |

## Execução e resultados

Na raiz do repositório, com o ambiente Conda ativo:

```bash
# uma combinação. escolha de E1 a E6, ETTh1 ou Weather e uma seed de 2025 a 2029.
bash study/run_experiments.sh --experiment E1 --dataset ETTh1 --seed 2025

# os experimentos/trocas de E1 a E5 (o padrão quando sem filtros)
bash study/run_experiments.sh

# variante E6 (DWT + IDWT), executada separadamente em ETTh1 e Weather (seeds 2025-2029)
bash study/run_experiments.sh --experiment E6

# consolidar e resumir os logs definitivos
python study/resume_resultados.py --input-dir logs --output-dir results/combined
```

O resumo dos resultados usa os logs de `logs/baseline/` e `logs/E<n>/`. Como `study/run_experiments.sh` pula combinações cujo log definitivo já existe em `logs/`, para reexecutar do zero sem sobrescrever os logs definitivos deve-se mover `logs/` (ou usar um clone separado) e direcionar `--output-dir` para outra pasta.