"""
提示筛选模块
实现无监督提示评分与筛选
"""

import os
import json
import argparse
import torch
import numpy as np
from typing import List, Dict, Tuple
from tqdm import tqdm

from clip_utils import load_clip_model, extract_text_features, set_seed
from datasets import get_dataset, get_classnames


class PromptSelector:
    """无监督提示筛选器"""

    def __init__(self, model, device: str = "cuda",
                 separability_weight: float = 0.6,
                 consistency_weight: float = 0.4):
        self.model = model
        self.device = device
        self.separability_weight = separability_weight
        self.consistency_weight = consistency_weight

    def compute_separability_score(self,
                                   pos_similarities: torch.Tensor,
                                   neg_similarities: torch.Tensor) -> float:
        """
        计算可分性分数

        Separability = mean(sim(pos)) - mean(sim(neg))

        Args:
            pos_similarities: 正样本相似度 [N_pos]
            neg_similarities: 负样本相似度 [N_neg]

        Returns:
            score: 可分性分数
        """
        pos_mean = pos_similarities.mean().item()
        neg_mean = neg_similarities.mean().item()

        # Margin-based separability
        margin = pos_mean - neg_mean

        return margin

    def compute_consistency_score(self, similarities: torch.Tensor) -> float:
        """
        计算一致性分数

        Consistency = 1 / (std(sim) + epsilon)

        Args:
            similarities: 相似度 [N]

        Returns:
            score: 一致性分数
        """
        std = similarities.std().item()
        epsilon = 1e-6

        # 标准差越小，一致性越高
        consistency = 1.0 / (std + epsilon)

        return consistency

    def evaluate_prompt(self,
                       prompt: str,
                       classname: str,
                       all_classnames: List[str],
                       dataset_features: torch.Tensor,
                       dataset_labels: torch.Tensor) -> Dict[str, float]:
        """
        评估单个提示的质量

        Args:
            prompt: 提示文本
            classname: 目标类别
            all_classnames: 所有类别列表
            dataset_features: 数据集图像特征 [N, D]
            dataset_labels: 数据集标签 [N]

        Returns:
            scores: 评分字典
        """
        # 获取类别索引
        class_idx = all_classnames.index(classname)

        # 提取文本特征
        text_feature = extract_text_features(self.model, [prompt], self.device)

        # 计算相似度
        similarities = (dataset_features @ text_feature.T).squeeze(-1)

        # 分离正负样本
        pos_mask = (dataset_labels == class_idx)
        neg_mask = ~pos_mask

        pos_similarities = similarities[pos_mask]
        neg_similarities = similarities[neg_mask]

        # 计算评分
        separability = self.compute_separability_score(pos_similarities, neg_similarities)
        consistency = self.compute_consistency_score(pos_similarities)

        # 综合评分
        combined_score = (self.separability_weight * separability +
                         self.consistency_weight * consistency)

        return {
            'separability': separability,
            'consistency': consistency,
            'combined': combined_score
        }

    def select_prompts(self,
                      prompts_dict: Dict[str, List[str]],
                      dataset_features: torch.Tensor,
                      dataset_labels: torch.Tensor,
                      all_classnames: List[str],
                      top_m: int = 5) -> Dict[str, List[str]]:
        """
        为每个类别筛选 top-m 提示

        Args:
            prompts_dict: {class_name: [prompt1, prompt2, ...]}
            dataset_features: 数据集图像特征
            dataset_labels: 数据集标签
            all_classnames: 所有类别列表
            top_m: 保留的提示数量

        Returns:
            selected_prompts: {class_name: [top_prompt1, ...]}
        """
        selected_prompts = {}

        for classname, prompts in tqdm(prompts_dict.items(), desc="Selecting prompts"):
            # 评估所有提示
            prompt_scores = []
            for prompt in prompts:
                scores = self.evaluate_prompt(
                    prompt, classname, all_classnames,
                    dataset_features, dataset_labels
                )
                prompt_scores.append((prompt, scores['combined']))

            # 按分数排序
            prompt_scores.sort(key=lambda x: x[1], reverse=True)

            # 选择 top-m
            selected = [prompt for prompt, score in prompt_scores[:top_m]]
            selected_prompts[classname] = selected

        return selected_prompts


def extract_dataset_features(model, dataset, device: str = "cuda", batch_size: int = 64):
    """
    提取数据集的图像特征

    Args:
        model: CLIP 模型
        dataset: 数据集对象
        device: 计算设备
        batch_size: 批量大小

    Returns:
        features: 图像特征 [N, D]
        labels: 标签 [N]
    """
    dataloader = dataset.get_dataloader(batch_size=batch_size, shuffle=False)

    all_features = []
    all_labels = []

    model.eval()
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Extracting features"):
            images = images.to(device)
            features = model.encode_image(images)
            features = features / features.norm(dim=-1, keepdim=True)

            all_features.append(features.cpu())
            all_labels.append(labels)

    all_features = torch.cat(all_features, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    return all_features, all_labels


def main():
    parser = argparse.ArgumentParser(description="Select best prompts")
    parser.add_argument("--dataset", type=str, default="cifar100", help="Dataset name")
    parser.add_argument("--prompts", type=str, default="outputs/prompts/generated.json",
                       help="Input prompts file")
    parser.add_argument("--output", type=str, default="outputs/prompts/selected.json",
                       help="Output file")
    parser.add_argument("--top_m", type=int, default=5, help="Number of prompts to select")
    parser.add_argument("--separability_weight", type=float, default=0.6,
                       help="Weight for separability score")
    parser.add_argument("--consistency_weight", type=float, default=0.4,
                       help="Weight for consistency score")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda", help="Device")

    args = parser.parse_args()

    # 设置随机种子
    set_seed(args.seed)

    # 加载 CLIP 模型
    print("Loading CLIP model...")
    model, preprocess = load_clip_model(device=args.device)

    # 加载数据集
    print(f"Loading {args.dataset} dataset...")
    dataset = get_dataset(args.dataset, split="test", transform=preprocess)
    classnames = get_classnames(args.dataset)

    # 提取数据集特征
    print("Extracting dataset features...")
    dataset_features, dataset_labels = extract_dataset_features(
        model, dataset, args.device, args.batch_size
    )

    # 加载生成的提示
    print(f"Loading prompts from {args.prompts}...")
    with open(args.prompts, 'r') as f:
        prompts_dict = json.load(f)

    # 创建筛选器
    selector = PromptSelector(
        model,
        device=args.device,
        separability_weight=args.separability_weight,
        consistency_weight=args.consistency_weight
    )

    # 筛选提示
    print(f"Selecting top-{args.top_m} prompts for each class...")
    selected_prompts = selector.select_prompts(
        prompts_dict,
        dataset_features.to(args.device),
        dataset_labels.to(args.device),
        classnames,
        top_m=args.top_m
    )

    # 保存结果
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(selected_prompts, f, indent=2)

    print(f"Selected prompts saved to {args.output}")

    # 打印示例
    print("\nExample selected prompts for first class:")
    first_class = classnames[0]
    for i, prompt in enumerate(selected_prompts[first_class], 1):
        print(f"  {i}. {prompt}")


if __name__ == "__main__":
    main()
