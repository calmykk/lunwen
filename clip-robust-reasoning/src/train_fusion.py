"""
训练语言门控多层融合模块
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import json

from clip_utils import load_clip_model, set_seed, accuracy
from datasets import get_dataset, get_classnames
from layer_fusion import LanguageGatedFusion, extract_multilayer_features


def train_fusion_model(model, fusion_model, train_loader, optimizer, criterion, device, classnames, epoch):
    """训练一个 epoch"""
    fusion_model.train()
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}")

    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)

        # 提取多层特征
        with torch.no_grad():
            multi_layer_features = extract_multilayer_features(model, images)

        # 为每个类别生成文本特征（简化：使用类别名称）
        batch_text_features = []
        for label in labels:
            classname = classnames[label.item()]
            text = f"a photo of a {classname}"
            import clip
            text_tokens = clip.tokenize([text]).to(device)
            with torch.no_grad():
                text_feat = model.encode_text(text_tokens)
                text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
            batch_text_features.append(text_feat)

        text_features = torch.cat(batch_text_features, dim=0)

        # 融合特征
        fused_features = fusion_model(multi_layer_features, text_features)

        # 构建分类器权重（所有类别的文本特征）
        with torch.no_grad():
            classifier_weights = []
            for classname in classnames:
                text = f"a photo of a {classname}"
                text_tokens = clip.tokenize([text]).to(device)
                text_feat = model.encode_text(text_tokens)
                text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
                classifier_weights.append(text_feat)
            classifier_weights = torch.cat(classifier_weights, dim=0)  # [num_classes, D]

        # 计算 logits
        logits = 100.0 * fused_features @ classifier_weights.T  # [B, num_classes]

        # 计算损失
        loss = criterion(logits, labels)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 统计
        total_loss += loss.item()
        _, predicted = logits.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        # 更新进度条
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })

    avg_loss = total_loss / len(train_loader)
    avg_acc = 100. * correct / total

    return avg_loss, avg_acc


def evaluate_fusion_model(model, fusion_model, test_loader, device, classnames):
    """评估模型"""
    fusion_model.eval()
    model.eval()

    correct = 0
    total = 0

    # 预先计算分类器权重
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

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)

            # 提取多层特征
            multi_layer_features = extract_multilayer_features(model, images)

            # 使用平均文本特征（简化）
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

    accuracy = 100. * correct / total
    return accuracy


def main():
    parser = argparse.ArgumentParser(description="Train language-gated fusion model")
    parser.add_argument("--dataset", type=str, default="cifar100", help="Dataset name")
    parser.add_argument("--num_layers", type=int, default=12, help="Number of layers to fuse")
    parser.add_argument("--hidden_dim", type=int, default=128, help="Hidden dimension")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--freeze_clip", action="store_true", default=True, help="Freeze CLIP")
    parser.add_argument("--output", type=str, default="outputs/models/fusion_best.pt", help="Output model path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--num_classes", type=int, default=None, help="Number of classes (for quick test)")

    args = parser.parse_args()

    # 设置随机种子
    set_seed(args.seed)

    # 加载 CLIP 模型
    print("Loading CLIP model...")
    model, preprocess = load_clip_model(device=args.device)

    if args.freeze_clip:
        for param in model.parameters():
            param.requires_grad = False
        print("CLIP model frozen")

    # 加载数据集
    print(f"Loading {args.dataset} dataset...")
    train_dataset = get_dataset(args.dataset, split="train", transform=preprocess)
    test_dataset = get_dataset(args.dataset, split="test", transform=preprocess)

    classnames = get_classnames(args.dataset)

    # 如果指定了类别数量，只使用前 N 个类别
    if args.num_classes is not None:
        classnames = classnames[:args.num_classes]
        print(f"Using only {args.num_classes} classes for quick test")

    train_loader = train_dataset.get_dataloader(batch_size=args.batch_size, shuffle=True)
    test_loader = test_dataset.get_dataloader(batch_size=args.batch_size, shuffle=False)

    # 创建融合模型
    print("Creating fusion model...")
    fusion_model = LanguageGatedFusion(
        feature_dim=512,  # ViT-B/32
        num_layers=args.num_layers,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout
    ).to(args.device)

    # 优化器和损失函数
    optimizer = optim.Adam(fusion_model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    # 训练
    print(f"\nTraining for {args.epochs} epochs...")
    best_acc = 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_fusion_model(
            model, fusion_model, train_loader, optimizer, criterion,
            args.device, classnames, epoch
        )

        print(f"\nEpoch {epoch}/{args.epochs}")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")

        # 评估
        test_acc = evaluate_fusion_model(model, fusion_model, test_loader, args.device, classnames)
        print(f"Test Acc: {test_acc:.2f}%")

        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            os.makedirs(os.path.dirname(args.output), exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': fusion_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_acc': test_acc,
                'args': vars(args)
            }, args.output)
            print(f"Best model saved to {args.output}")

    print(f"\nTraining completed! Best test accuracy: {best_acc:.2f}%")

    # 保存训练日志
    log_path = args.output.replace('.pt', '_log.json')
    with open(log_path, 'w') as f:
        json.dump({
            'best_test_acc': best_acc,
            'args': vars(args)
        }, f, indent=2)
    print(f"Training log saved to {log_path}")


if __name__ == "__main__":
    main()
