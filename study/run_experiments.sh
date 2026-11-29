#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Uso: bash study/run_experiments.sh [--experiment E1] [--dataset ETTh1] [--seed 2025]

Repita uma opção para selecionar vários valores.
Sem filtros, executa E1-E5 em ETTh1 e Weather com as seeds 2025-2029.
Use --experiment E6 para selecionar a variante DWT + IDWT.
EOF
}

experiments=()
datasets=()
seeds=()
while (( $# > 0 )); do
    case "$1:${2-}" in
        --help:*|-h:*) usage; exit 0 ;;
        --experiment:E[1-6]) experiments+=("$2") ;;
        --dataset:ETTh1|--dataset:Weather) datasets+=("$2") ;;
        --seed:202[5-9]) seeds+=("$2") ;;
        *)
            printf 'Filtro inválido: %s %s\n' "$1" "${2-}" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift 2
done

if (( ${#experiments[@]} == 0 )); then experiments=(E1 E2 E3 E4 E5); fi
if (( ${#datasets[@]} == 0 )); then datasets=(ETTh1 Weather); fi
if (( ${#seeds[@]} == 0 )); then seeds=(2025 2026 2027 2028 2029); fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES=0

common_args=(
    --is_training 1
    --model SimpleTM
    --features M
    --seq_len 96
    --pred_len 96
    --d_model 32
    --d_ff 32
    --batch_size 256
    --train_epochs 10
    --patience 3
    --lradj TST
    --use_norm 1
    --des Exp
    --itr 1
    --alpha 0.3
)
etth1_args=(
    --data ETTh1 --root_path ./dataset/ETT-small/ --data_path ETTh1.csv
    --e_layers 1 --learning_rate 0.02 --wv db1 --m 3
    --enc_in 7 --dec_in 7 --c_out 7 --l1_weight 0.0005
)
weather_args=(
    --data custom --root_path ./dataset/weather/ --data_path weather.csv
    --e_layers 4 --learning_rate 0.01 --wv db4 --m 1
    --enc_in 21 --dec_in 21 --c_out 21 --l1_weight 0.00005
)

for experiment in "${experiments[@]}"; do
    mkdir -p "logs/$experiment"
    for dataset in "${datasets[@]}"; do
        if [[ $dataset == ETTh1 ]]; then
            dataset_args=("${etth1_args[@]}")
        else
            dataset_args=("${weather_args[@]}")
        fi
        for seed in "${seeds[@]}"; do
            log="logs/$experiment/${experiment}_${dataset}_seed${seed}.log"
            if [[ -e $log ]]; then
                printf 'Log definitivo existente: %s\n' "$log"
                continue
            fi

            # Publica o log definitivo apenas quando o treinamento termina com sucesso.
            partial=$(mktemp "$log.partial.XXXXXX")
            printf '%s | %s | Seed %s\n' "$experiment" "$dataset" "$seed"
            if /usr/bin/time -f 'Wall time: %e seconds' \
                python -u run.py "${common_args[@]}" "${dataset_args[@]}" \
                --experiment "$experiment" --model_id "$dataset" --fix_seed "$seed" \
                2>&1 | tee "$partial"; then
                ln "$partial" "$log"
                rm "$partial"
            else
                status=$?
                printf 'Falha em %s / %s / seed %s (código %s). Consulte %s\n' \
                    "$experiment" "$dataset" "$seed" "$status" "$partial" >&2
                exit "$status"
            fi
        done
    done
done
