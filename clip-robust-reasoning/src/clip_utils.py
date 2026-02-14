"""
CLIP 模型加载与工具函数
"""

import torch
import clip
from typing import List, Tuple, Optional
import numpy as np


def load_clip_model(model_name: str = "ViT-B/32", device: str = "cuda"):
    """
    加载 CLIP 模型

    Args:
        model_name: CLIP 模型名称
        device: 计算设备

    Returns:
        model: CLIP 模型
        preprocess: 预处理函数
    """
    device = device if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load(model_name, device=device)
    model.eval()
    return model, preprocess


def extract_image_features(model, images: torch.Tensor, normalize: bool = True):
    """
    提取图像特征

    Args:
        model: CLIP 模型
        images: 图像张量 [B, 3, 224, 224]
        normalize: 是否 L2 归一化

    Returns:
        features: 图像特征 [B, D]
    """
    with torch.no_grad():
        features = model.encode_image(images)
        if normalize:
            features = features / features.norm(dim=-1, keepdim=True)
    return features


def extract_text_features(model, texts: List[str], device: str = "cuda", normalize: bool = True):
    """
    提取文本特征

    Args:
        model: CLIP 模型
        texts: 文本列表
        device: 计算设备
        normalize: 是否 L2 归一化

    Returns:
        features: 文本特征 [N, D]
    """
    text_tokens = clip.tokenize(texts, truncate=True).to(device)
    with torch.no_grad():
        features = model.encode_text(text_tokens)
        if normalize:
            features = features / features.norm(dim=-1, keepdim=True)
    return features


def compute_similarity(image_features: torch.Tensor, text_features: torch.Tensor):
    """
    计算图像-文本相似度

    Args:
        image_features: [B, D]
        text_features: [N, D]

    Returns:
        similarity: [B, N]
    """
    # CLIP 使用余弦相似度 * 100
    similarity = (100.0 * image_features @ text_features.T)
    return similarity


def zero_shot_classifier(model, classnames: List[str], templates: List[str], device: str = "cuda"):
    """
    构建零样本分类器

    Args:
        model: CLIP 模型
        classnames: 类别名称列表
        templates: 提示模板列表
        device: 计算设备

    Returns:
        classifier_weights: [num_classes, D]
    """
    with torch.no_grad():
        zeroshot_weights = []
        for classname in classnames:
            texts = [template.format(classname) for template in templates]
            texts = clip.tokenize(texts, truncate=True).to(device)
            class_embeddings = model.encode_text(texts)
            class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding = class_embedding / class_embedding.norm()
            zeroshot_weights.append(class_embedding)
        zeroshot_weights = torch.stack(zeroshot_weights, dim=0)
    return zeroshot_weights


def accuracy(output: torch.Tensor, target: torch.Tensor, topk=(1,)):
    """
    计算 top-k 准确率

    Args:
        output: 预测 logits [B, N]
        target: 真实标签 [B]
        topk: top-k 元组

    Returns:
        res: top-k 准确率列表
    """
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        res.append(correct_k.mul_(100.0 / batch_size).item())
    return res


def set_seed(seed: int = 42):
    """设置随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
