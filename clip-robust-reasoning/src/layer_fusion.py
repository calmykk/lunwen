"""
语言门控多层特征融合模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional
import json
import os


class LanguageGatedFusion(nn.Module):
    """语言门控多层特征融合模块"""

    def __init__(self,
                 feature_dim: int = 512,
                 num_layers: int = 12,
                 hidden_dim: int = 128,
                 dropout: float = 0.1):
        """
        Args:
            feature_dim: CLIP 特征维度
            num_layers: Transformer 层数
            hidden_dim: MLP 隐藏层维度
            dropout: Dropout 比例
        """
        super().__init__()

        self.feature_dim = feature_dim
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

        # 语言门控网络：文本特征 -> 层权重
        self.gate_network = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_layers),
            nn.Softmax(dim=-1)
        )

        # 特征投影层（可选）
        self.projector = nn.Linear(feature_dim, feature_dim)

    def forward(self,
                multi_layer_features: List[torch.Tensor],
                text_features: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            multi_layer_features: 多层特征列表，每个 [B, D]
            text_features: 文本特征 [B, D] 或 [1, D]

        Returns:
            fused_features: 融合后的特征 [B, D]
        """
        # 计算层权重
        layer_weights = self.gate_network(text_features)  # [B, num_layers] or [1, num_layers]

        # 堆叠多层特征
        stacked_features = torch.stack(multi_layer_features, dim=1)  # [B, num_layers, D]

        # 加权融合
        if layer_weights.size(0) == 1 and stacked_features.size(0) > 1:
            # 广播权重
            layer_weights = layer_weights.expand(stacked_features.size(0), -1)

        # [B, num_layers, 1] * [B, num_layers, D] -> [B, num_layers, D]
        weighted_features = layer_weights.unsqueeze(-1) * stacked_features

        # 求和
        fused_features = weighted_features.sum(dim=1)  # [B, D]

        # 投影
        fused_features = self.projector(fused_features)

        # L2 归一化
        fused_features = fused_features / fused_features.norm(dim=-1, keepdim=True)

        return fused_features

    def get_layer_weights(self, text_features: torch.Tensor) -> torch.Tensor:
        """
        获取层权重（用于可视化）

        Args:
            text_features: 文本特征 [B, D]

        Returns:
            weights: 层权重 [B, num_layers]
        """
        with torch.no_grad():
            weights = self.gate_network(text_features)
        return weights


def extract_multilayer_features(model, images: torch.Tensor, num_layers: int = 12) -> List[torch.Tensor]:
    """
    从 CLIP 视觉编码器提取多层特征

    Args:
        model: CLIP 模型
        images: 图像张量 [B, 3, 224, 224]
        num_layers: 提取的层数

    Returns:
        features_list: 多层特征列表，每个 [B, D]
    """
    features_list = []

    def hook_fn(module, input, output):
        # 提取 CLS token 特征（第一个 token）
        cls_feature = output[:, 0, :]  # [B, D]
        features_list.append(cls_feature)

    # 注册 hooks
    hooks = []
    visual_transformer = model.visual.transformer.resblocks

    # 选择要提取的层
    layer_indices = list(range(0, len(visual_transformer), len(visual_transformer) // num_layers))[:num_layers]

    for idx in layer_indices:
        hook = visual_transformer[idx].register_forward_hook(hook_fn)
        hooks.append(hook)

    # 前向传播
    with torch.no_grad():
        _ = model.encode_image(images)

    # 移除 hooks
    for hook in hooks:
        hook.remove()

    # 归一化每层特征
    normalized_features = []
    for feat in features_list:
        feat = feat / feat.norm(dim=-1, keepdim=True)
        normalized_features.append(feat)

    return normalized_features


def visualize_layer_weights(fusion_model: LanguageGatedFusion,
                            text_features: torch.Tensor,
                            classnames: List[str],
                            output_dir: str = "outputs/visualizations/"):
    """
    可视化不同类别的层权重分布

    Args:
        fusion_model: 融合模型
        text_features: 文本特征 [N, D]
        classnames: 类别名称列表
        output_dir: 输出目录
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    import pandas as pd

    os.makedirs(output_dir, exist_ok=True)

    # 获取层权重
    weights = fusion_model.get_layer_weights(text_features).cpu().numpy()  # [N, num_layers]

    # 创建 DataFrame
    df = pd.DataFrame(weights, columns=[f"Layer {i+1}" for i in range(weights.shape[1])])
    df['Class'] = classnames

    # 保存为 CSV
    csv_path = os.path.join(output_dir, "layer_weights.csv")
    df.to_csv(csv_path, index=False)
    print(f"Layer weights saved to {csv_path}")

    # 绘制热力图
    plt.figure(figsize=(12, max(8, len(classnames) * 0.3)))
    sns.heatmap(weights,
                xticklabels=[f"L{i+1}" for i in range(weights.shape[1])],
                yticklabels=classnames,
                cmap="YlOrRd",
                cbar_kws={'label': 'Weight'})
    plt.title("Layer Weights Distribution Across Classes")
    plt.xlabel("Layer")
    plt.ylabel("Class")
    plt.tight_layout()

    heatmap_path = os.path.join(output_dir, "layer_weights_heatmap.png")
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Heatmap saved to {heatmap_path}")

    # 绘制平均权重分布
    mean_weights = weights.mean(axis=0)
    std_weights = weights.std(axis=0)

    plt.figure(figsize=(10, 6))
    x = range(1, len(mean_weights) + 1)
    plt.bar(x, mean_weights, yerr=std_weights, capsize=5, alpha=0.7)
    plt.xlabel("Layer")
    plt.ylabel("Average Weight")
    plt.title("Average Layer Weights Across All Classes")
    plt.xticks(x)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    bar_path = os.path.join(output_dir, "layer_weights_average.png")
    plt.savefig(bar_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Bar chart saved to {bar_path}")

    # 保存统计信息
    stats = {
        'mean_weights': mean_weights.tolist(),
        'std_weights': std_weights.tolist(),
        'max_weight_layer': int(mean_weights.argmax() + 1),
        'min_weight_layer': int(mean_weights.argmin() + 1)
    }

    stats_path = os.path.join(output_dir, "layer_weights_stats.json")
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"Statistics saved to {stats_path}")


if __name__ == "__main__":
    # 测试代码
    print("Testing LanguageGatedFusion module...")

    # 创建模型
    fusion_model = LanguageGatedFusion(
        feature_dim=512,
        num_layers=12,
        hidden_dim=128
    )

    # 创建测试数据
    batch_size = 4
    num_layers = 12
    feature_dim = 512

    # 模拟多层特征
    multi_layer_features = [torch.randn(batch_size, feature_dim) for _ in range(num_layers)]

    # 模拟文本特征
    text_features = torch.randn(batch_size, feature_dim)

    # 前向传播
    fused_features = fusion_model(multi_layer_features, text_features)

    print(f"Input: {num_layers} layers, each with shape {multi_layer_features[0].shape}")
    print(f"Text features shape: {text_features.shape}")
    print(f"Output fused features shape: {fused_features.shape}")

    # 获取层权重
    weights = fusion_model.get_layer_weights(text_features)
    print(f"Layer weights shape: {weights.shape}")
    print(f"Layer weights sum: {weights.sum(dim=1)}")  # 应该接近 1

    print("\nModule test passed!")
