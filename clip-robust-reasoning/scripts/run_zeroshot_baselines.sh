#!/bin/bash
# 运行零样本分类基线对比实验

echo "Running zero-shot classification baselines..."

DATASET="cifar100"
SEED=42
OUTPUT_DIR="outputs/results"

mkdir -p $OUTPUT_DIR

# 基线 1: 固定提示
echo "Baseline 1: Fixed prompts..."
python src/evaluate_zeroshot.py \
    --dataset $DATASET \
    --method baseline \
    --output $OUTPUT_DIR/baseline.json \
    --seed $SEED

# 基线 2: 生成提示（规则）
echo "Baseline 2: Generated prompts (rule-based)..."
python src/prompt_gen.py \
    --dataset $DATASET \
    --mode rule \
    --num_prompts 20 \
    --output $OUTPUT_DIR/prompts_generated.json \
    --seed $SEED

python src/evaluate_zeroshot.py \
    --dataset $DATASET \
    --method generated_prompts \
    --prompts $OUTPUT_DIR/prompts_generated.json \
    --output $OUTPUT_DIR/generated_prompts.json \
    --seed $SEED

# 基线 3: 筛选提示
echo "Baseline 3: Selected prompts..."
python src/prompt_select.py \
    --dataset $DATASET \
    --prompts $OUTPUT_DIR/prompts_generated.json \
    --output $OUTPUT_DIR/prompts_selected.json \
    --top_m 5 \
    --seed $SEED

python src/evaluate_zeroshot.py \
    --dataset $DATASET \
    --method selected_prompts \
    --prompts $OUTPUT_DIR/prompts_selected.json \
    --output $OUTPUT_DIR/selected_prompts.json \
    --seed $SEED

echo "Baselines completed! Results saved to $OUTPUT_DIR/"
