export CUDA_VISIBLE_DEVICES=0
seeds=(2025 2026 2027 2028 2029)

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

# dataset ETTh1
for seed in "${seeds[@]}"; do
    echo "E0 | ETTh1 | Seed $seed"

    /usr/bin/time -f "Wall time: %e seconds" \
        python -u run.py "${common_args[@]}" \
        --model_id ETTh1 \
        --data ETTh1 \
        --root_path ./dataset/ETT-small/ \
        --data_path ETTh1.csv \
        --e_layers 1 \
        --learning_rate 0.02 \
        --wv db1 \
        --m 3 \
        --enc_in 7 \
        --dec_in 7 \
        --c_out 7 \
        --l1_weight 0.0005 \
        --fix_seed "$seed" \
        2>&1 | tee "logs/baseline/E0_ETTh1_seed${seed}.log"
done

# dataset Weather
for seed in "${seeds[@]}"; do
    echo "E0 | Weather | Seed $seed"

    /usr/bin/time -f "Wall time: %e seconds" \
        python -u run.py "${common_args[@]}" \
        --model_id Weather \
        --data custom \
        --root_path ./dataset/weather/ \
        --data_path weather.csv \
        --e_layers 4 \
        --learning_rate 0.01 \
        --wv db4 \
        --m 1 \
        --enc_in 21 \
        --dec_in 21 \
        --c_out 21 \
        --l1_weight 0.00005 \
        --fix_seed "$seed" \
        2>&1 | tee "logs/baseline/E0_Weather_seed${seed}.log"
done