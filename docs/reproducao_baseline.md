# Reprodução do baseline E0 do SimpleTM

O E0 usou a implementação pública do SimpleTM em ETTh1 e Weather, com janela histórica e horizonte de previsão de 96 passos, batch size de 256 e até 10 épocas. O treinamento usou AdamW, scheduler OneCycleLR e early stopping com paciência de 3 épocas. Cada dataset teve 5 execuções independentes com as seeds 2025 a 2029. O teste final usou o checkpoint escolhido pela loss de validação. [Protocolo experimental](experimentos.md) e [script do baseline](../study/run_baseline.sh).

## Comparação com o artigo

| Dataset | Métrica | Artigo | Média E0 | Desvio padrão E0 | Diferença (%) |
|---|---|---:|---:|---:|---:|
| ETTh1 | MSE | 0,366 | 0,367 | 0,002 | +0,479 |
| ETTh1 | MAE | 0,392 | 0,393 | 0,001 | +0,387 |
| Weather | MSE | 0,162 | 0,156 | 0,001 | −3,388 |
| Weather | MAE | 0,207 | 0,202 | 0,001 | −2,238 |

## Tempos e parâmetros

| Medida | ETTh1 | Weather |
|---|---:|---:|
| Parâmetros treináveis | 12.856 | 34.880 |
| Tempo médio por época (s) | 1,4 ± 0,032 | 13,429 ± 0,537 |
| Soma dos tempos de época (s) | 13,721 ± 0,645 | 134,297 ± 5,373 |
| Wall time (s) | 21,9 ± 1,481 | 153,068 ± 6,125 |
| Melhor época | 8,8 ± 1,643 | 9,2 ± 0,836 |
| Épocas executadas | 9,8 ± 0,447 | 10 ± 0 |

## Diferenças de protocolo

- **Ambiente.** A reprodução usou Conda, Python 3.9 e PyTorch 2.8.0+cu128 com CUDA 12.8, em uma NVIDIA GeForce RTX 3050 Laptop GPU de 6 GB. O artigo relata PyTorch em uma NVIDIA A100 de 40 GB.
- **Seeds e repetições.** Para o horizonte 96, os scripts públicos dos autores executam 3 treinamentos por dataset no mesmo processo (`--itr 3`). O código inicializa os geradores aleatórios uma única vez com `--fix_seed 2025`, antes do primeiro treinamento. Cada repetição segue a partir do estado dos geradores deixado pela anterior. No E0, cada dataset teve 5 processos separados, um para cada seed de 2025 a 2029.
- **Artigo e implementação pública.** O apêndice A descreve Adam e lista uma camada e 3 escalas para Weather. O código público usa AdamW, e o E0 segue o script público de Weather com 4 camadas e 1 nível de SWT.