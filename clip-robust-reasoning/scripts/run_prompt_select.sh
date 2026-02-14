#!/bin/bash
# 运行提示筛选实验

echo "Running prompt selection experiments..."

DATASET="cifar100"
SEED=42
OUTPUT_DIR="outputs/results/prompt_selection"

mkdir -p $OUTPUT_DIR

# 生成提示
echo "Generating prompts..."
python src/prompt_gen.py \
    --dataset $DATASET \
    --mode rule \
    --num_prompts 20 \
    --output $OUTPUT_DIR/prompts_generated.json \
    --seed $SEED

# 筛选不同数量的提示
for m in 1 3 5 10; do
    echo "Selecting top-$m prompts..."
    python src/prompt_select.py \
        --dataset $DATASET \
        --prompts $OUTPUT_DIR/prompts_generated.json \
        --output $OUTPUT_DIR/prompts_selected_m${m}.json \
        --top_m $m \
        --seed $SEED

    echo "Evaluating with top-$m prompts..."
    python src/evaluate_zeroshot.py \
        --dataset $DATASET \
        --method selected_prompts \
        --prompts $OUTPUT_DIR/prompts_selected_m${m}.json \
        --output $OUTPUT_DIR/result_m${m}.json \
        --seed $SEED
done

echo "Prompt selection experiments completed!"
echo "Results saved to $OUTPUT_DIR/"
