#!/bin/bash
# 快速测试脚本 - 10分钟内跑通所有模块

echo "=========================================="
echo "Quick Test - CLIP Robust Reasoning"
echo "=========================================="

# 设置参数
DATASET="cifar100"
NUM_CLASSES=10  # 只用10个类别快速测试
SEED=42
OUTPUT_DIR="outputs/quick_test"

mkdir -p $OUTPUT_DIR

echo ""
echo "Step 1: Generating prompts (rule-based)..."
python src/prompt_gen.py \
    --dataset $DATASET \
    --mode rule \
    --num_prompts 10 \
    --num_classes $NUM_CLASSES \
    --output $OUTPUT_DIR/prompts_generated.json \
    --seed $SEED

echo ""
echo "Step 2: Selecting best prompts..."
python src/prompt_select.py \
    --dataset $DATASET \
    --prompts $OUTPUT_DIR/prompts_generated.json \
    --output $OUTPUT_DIR/prompts_selected.json \
    --top_m 3 \
    --batch_size 32 \
    --seed $SEED

echo ""
echo "Step 3: Evaluating baseline..."
python src/evaluate_zeroshot.py \
    --dataset $DATASET \
    --method baseline \
    --batch_size 64 \
    --output $OUTPUT_DIR/baseline_result.json \
    --seed $SEED

echo ""
echo "Step 4: Evaluating with selected prompts..."
python src/evaluate_zeroshot.py \
    --dataset $DATASET \
    --method selected_prompts \
    --prompts $OUTPUT_DIR/prompts_selected.json \
    --batch_size 64 \
    --output $OUTPUT_DIR/selected_prompts_result.json \
    --seed $SEED

echo ""
echo "Step 5: Training layer fusion model (3 epochs for quick test)..."
python src/train_fusion.py \
    --dataset $DATASET \
    --num_classes $NUM_CLASSES \
    --num_layers 12 \
    --hidden_dim 128 \
    --epochs 3 \
    --batch_size 32 \
    --lr 0.001 \
    --freeze_clip \
    --output $OUTPUT_DIR/fusion_model.pt \
    --seed $SEED

echo ""
echo "Step 6: Evaluating layer fusion..."
python src/evaluate_zeroshot.py \
    --dataset $DATASET \
    --method layer_fusion \
    --checkpoint $OUTPUT_DIR/fusion_model.pt \
    --batch_size 64 \
    --output $OUTPUT_DIR/fusion_result.json \
    --seed $SEED

echo ""
echo "Step 7: Running RAG demo..."
python src/rag/rag_infer.py \
    --mode rule \
    --question "What are cats?" \
    --top_k 5 \
    --output $OUTPUT_DIR/rag_result.json

echo ""
echo "=========================================="
echo "Quick Test Completed!"
echo "=========================================="
echo ""
echo "Results saved to: $OUTPUT_DIR/"
echo ""
echo "Summary:"
cat $OUTPUT_DIR/baseline_result.json | grep -o '"accuracy": [0-9.]*' | head -1
cat $OUTPUT_DIR/selected_prompts_result.json | grep -o '"accuracy": [0-9.]*' | head -1
cat $OUTPUT_DIR/fusion_result.json | grep -o '"accuracy": [0-9.]*' | head -1
echo ""
echo "Check $OUTPUT_DIR/ for detailed results"
