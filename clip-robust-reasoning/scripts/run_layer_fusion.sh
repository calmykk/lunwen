#!/bin/bash
# 运行层融合实验

echo "Running layer fusion experiments..."

DATASET="cifar100"
SEED=42
OUTPUT_DIR="outputs/results/layer_fusion"

mkdir -p $OUTPUT_DIR

# 训练层融合模型
echo "Training layer fusion model..."
python src/train_fusion.py \
    --dataset $DATASET \
    --num_layers 12 \
    --hidden_dim 128 \
    --epochs 10 \
    --batch_size 32 \
    --lr 0.001 \
    --freeze_clip \
    --output $OUTPUT_DIR/fusion_model.pt \
    --seed $SEED

# 评估
echo "Evaluating layer fusion model..."
python src/evaluate_zeroshot.py \
    --dataset $DATASET \
    --method layer_fusion \
    --checkpoint $OUTPUT_DIR/fusion_model.pt \
    --output $OUTPUT_DIR/fusion_result.json \
    --seed $SEED

# 可视化层权重
echo "Visualizing layer weights..."
python -c "
import torch
import sys
sys.path.append('src')
from clip_utils import load_clip_model
from datasets import get_classnames
from layer_fusion import LanguageGatedFusion, visualize_layer_weights
import clip

# 加载模型
model, _ = load_clip_model()
checkpoint = torch.load('$OUTPUT_DIR/fusion_model.pt')

fusion_model = LanguageGatedFusion(
    feature_dim=512,
    num_layers=checkpoint['args']['num_layers'],
    hidden_dim=checkpoint['args']['hidden_dim'],
    dropout=checkpoint['args']['dropout']
)
fusion_model.load_state_dict(checkpoint['model_state_dict'])
fusion_model.eval()

# 获取类别
classnames = get_classnames('$DATASET')[:20]  # 只可视化前20个类别

# 提取文本特征
texts = [f'a photo of a {c}' for c in classnames]
text_tokens = clip.tokenize(texts).cuda()
with torch.no_grad():
    text_features = model.encode_text(text_tokens)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

# 可视化
visualize_layer_weights(fusion_model, text_features, classnames, '$OUTPUT_DIR/visualizations/')
print('Visualization completed!')
"

echo "Layer fusion experiments completed!"
echo "Results saved to $OUTPUT_DIR/"
