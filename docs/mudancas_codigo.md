# Implementação dos experimentos E1-E6

A opção `--experiment` de `run.py` aceita E0 a E6, com E0 como padrão. A configuração efetiva aparece no log e os ID`s de E1-E6 incluem a variante e o índice da repetição.

## Arquivos modificados

| Arquivo | Alteração |
|---|---|
| `run.py` | Seleção do experimento pela CLI, registro da configuração e identificação das execuções. |
| `model/SimpleTM.py` | Configura o encoder. E2 congela os filtros de análise e síntese do PyWavelets. E4 troca também a normalização final. E6 encaminha a família wavelet ao módulo DWT. |
| `layers/SWTAttention_Family.py` | E1 usa o produto escalar com alpha = 0. E3 troca SWT e ISWT por uma dimensão de escala única, com atenção geométrica. |
| `layers/DWTAttention_Family.py` | E6 usa convoluções depthwise com stride 2 para decompor e convoluções transpostas para reconstruir. Os filtros treináveis são inicializados pelo PyWavelets. |
| `layers/Transformer_Encoder.py` | E4 usa RMSNorm com `eps=1e-5`. E5 remove as 2 somas residuais de cada bloco. |
| `experiments/exp_basic.py` | Registra as contagens de parâmetros totais e treináveis. |
| `experiments/exp_long_term_forecasting.py` | Carrega o checkpoint do experimento no teste isolado. |
| `study/run_experiments.sh` | Executa as combinações selecionadas, mede o wall time e interrompe em caso de falha. |
| `study/resume_resultados.py` | Consolida as duas contagens de parâmetros e lê os logs antigos do E0. |

## Execução e resultados

Na raiz do repositório, com o ambiente Conda ativo:

```bash
# uma combinação. escolha de E1 a E6, ETTh1 ou Weather e uma seed de 2025 a 2029.
bash study/run_experiments.sh --experiment E1 --dataset ETTh1 --seed 2025

# os experimentos/trocas completos, de E1 a E5
bash study/run_experiments.sh

# consolidar e resumir os logs definitivos
python study/resume_resultados.py --input-dir logs --output-dir results/combined
```

A consolidação usa os logs de `logs/baseline/` e `logs/E<n>/`.