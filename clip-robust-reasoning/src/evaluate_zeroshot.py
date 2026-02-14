"""
零样本分类评估脚本
"""

import os
import argparse
import torch
import json
from tqdm import tqdm
import pandas as pd

from clip_utils import load_clip_model, set_seed, accuracy, zero_shot_classifier
from datasets import get_dataset, get_classnames
from layer_fusion import LanguageGatedFusion, extract_multilayer_features


def evaluate_baseline(model, test_loader, classnames, templates, device):
    """评估基线方法（固定提示）"""
    # 构建零样本分类器
    zeroshot_weights = zero_shot_classifier(model, classnames, templates, device)

    correct = 0
    total = 0

    model.eval()
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating baseline"):
            images = images.to(device)
            labels = labels.to(device)

            # 提取图像特征
            image_features = model.encode_image(images)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            # 计算相似度
            logits = 100.0 * image_features @ zeroshot_weights.T

            # 预测
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    acc = 100. * correct / total
    return acc


def evaluate_with_prompts(model, test_loader, classnames, prompts_dict, device):
    """评估使用生成/筛选的提示"""
    # 为每个类别构建文本特征
    zeroshot_weights = []

    for classname in classnames:
        if classname not in prompts_dict:
            # 如果没有该类别的提示，使用默认提示
            prompts = [f"a photo of a {classname}"]
        else:
            prompts = prompts_dict[classname]

        # 编码提示
        import clip
        text_tokens = clip.tokenize(prompts, truncate=True).to(device)
        with torch.no_grad():
            text_features = model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            # 平均
            text_feature = text_features.mean(dim=0)
            text_feature = text_feature / text_feature.norm()
        zeroshot_weights.append(text_feature)

    zeroshot_weights = torch.stack(zeroshot_weights, dim=0)

    # 评估
    correct = 0
    total = 0

    model.eval()
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating with prompts"):
            images = images.to(device)
            labels = labels.to(device)

            # 提取图像特征
            image_features = model.encode_image(images)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            # 计算相似度
            logits = 100.0 * image_features @ zeroshot_weights.T

            # 预测
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    acc = 100. * correct / total
    return acc


def evaluate_layer_fusion(model, fusion_model, test_loader, classnames, device):
    """评估层融合方法"""
    # 构建分类器权重
    with torch.no_grad():
        classifier_weights = []
        for classname in classnames:
            text = f"a photo of a {classname}"
            import clip
            text_tokens = clip.tokenize([text]).to(device)
            text_feat = model.encode_text(text_tokens)
            text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
            classifier_weights.append(text_feat)
        classifier_weights = torch.cat(classifier_weights, dim=0)

    correct = 0
    total = 0

    model.eval()
    fusion_model.eval()

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating layer fusion"):
            images = images.to(device)
            labels = labels.to(device)

            # 提取多层特征
            multi_layer_features = extract_multilayer_features(model, images)

            # 使用平均文本特征
            text_features = classifier_weights.mean(dim=0, keepdim=True)
            text_features = text_features.expand(images.size(0), -1)

            # 融合特征
            fused_features = fusion_model(multi_layer_features, text_features)

            # 计算 logits
            logits = 100.0 * fused_features @ classifier_weights.T

            # 预测
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    acc = 100. * correct / total
    return acc


def main():
    parser = argparse.ArgumentParser(description="Evaluate zero-shot classification")
    parser.add_argument("--dataset", type=str, default="cifar100", help="Dataset name")
    parser.add_argument("--method", type=str, default="baseline",
                       choices=["baseline", "generated_prompts", "selected_prompts", "layer_fusion"],
                       help="Evaluation method")
    parser.add_argument("--prompts", type=str, default=None, help="Prompts file (for prompt methods)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Fusion model checkpoint (for layer_fusion)")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--output", type=str, default="outputs/results/evaluation.json", help="Output file")

    args = parser.parse_args()

    # 设置随机种子
    set_seed(args.seed)

    # 加载 CLIP 模型
    print("Loading CLIP model...")
    model, preprocess = load_clip_model(device=args.device)

    # 加载数据集
    print(f"Loading {args.dataset} dataset...")
    test_dataset = get_dataset(args.dataset, split="test", transform=preprocess)
    classnames = get_classnames(args.dataset)

    test_loader = test_dataset.get_dataloader(batch_size=args.batch_size, shuffle=False)

    # 评估
    print(f"\nEvaluating method: {args.method}")

    if args.method == "baseline":
        # 基线方法：固定提示
        templates = [
            "a photo of a {}",
            "a picture of a {}",
            "an image of a {}"
        ]
        acc = evaluate_baseline(model, test_loader, classnames, templates, args.device)

    elif args.method in ["generated_prompts", "selected_prompts"]:
        # 使用生成/筛选的提示
        if args.prompts is None:
            raise ValueError("--prompts must be specified for prompt methods")

        print(f"Loading prompts from {args.prompts}...")
        with open(args.prompts, 'r') as f:
            prompts_dict = json.load(f)

        acc = evaluate_with_prompts(model, test_loader, classnames, prompts_dict, args.device)

    elif args.method == "layer_fusion":
        # 层融合方法
        if args.checkpoint is None:
            raise ValueError("--checkpoint must be specified for layer_fusion method")

        print(f"Loading fusion model from {args.checkpoint}...")
        checkpoint = torch.load(args.checkpoint)

        fusion_model = LanguageGatedFusion(
            feature_dim=512,
            num_layers=checkpoint['args']['num_layers'],
            hidden_dim=checkpoint['args']['hidden_dim'],
            dropout=checkpoint['args']['dropout']
        ).to(args.device)

        fusion_model.load_state_dict(checkpoint['model_state_dict'])

        acc = evaluate_layer_fusion(model, fusion_model, test_loader, classnames, args.device)

    else:
        raise ValueError(f"Unknown method: {args.method}")

    # 输出结果
    print(f"\n{'='*50}")
    print(f"Method: {args.method}")
    print(f"Dataset: {args.dataset}")
    print(f"Accuracy: {acc:.2f}%")
    print(f"{'='*50}")

    # 保存结果
    results = {
        'method': args.method,
        'dataset': args.dataset,
        'accuracy': acc,
        'args': vars(args)
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
