"""
检索器模块
使用 CLIP 进行图像和文本检索
"""

import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
import faiss
import pickle
import os


class CLIPRetriever:
    """基于 CLIP 的检索器"""

    def __init__(self, model, device: str = "cuda"):
        """
        Args:
            model: CLIP 模型
            device: 计算设备
        """
        self.model = model
        self.device = device
        self.evidence_features = None
        self.evidence_texts = None
        self.index = None

    def build_index(self, evidence_texts: List[str]):
        """
        构建证据库索引

        Args:
            evidence_texts: 证据文本列表
        """
        print(f"Building index for {len(evidence_texts)} evidence texts...")

        # 提取文本特征
        import clip
        all_features = []

        batch_size = 64
        for i in range(0, len(evidence_texts), batch_size):
            batch_texts = evidence_texts[i:i+batch_size]
            text_tokens = clip.tokenize(batch_texts, truncate=True).to(self.device)

            with torch.no_grad():
                features = self.model.encode_text(text_tokens)
                features = features / features.norm(dim=-1, keepdim=True)

            all_features.append(features.cpu().numpy())

        self.evidence_features = np.vstack(all_features).astype('float32')
        self.evidence_texts = evidence_texts

        # 构建 FAISS 索引
        dimension = self.evidence_features.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # 内积索引（余弦相似度）
        self.index.add(self.evidence_features)

        print(f"Index built with {self.index.ntotal} vectors")

    def retrieve_by_text(self, query_text: str, top_k: int = 5) -> List[Dict]:
        """
        使用文本查询检索证据

        Args:
            query_text: 查询文本
            top_k: 返回前 k 个结果

        Returns:
            results: 检索结果列表
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")

        # 提取查询特征
        import clip
        text_tokens = clip.tokenize([query_text], truncate=True).to(self.device)

        with torch.no_grad():
            query_feature = self.model.encode_text(text_tokens)
            query_feature = query_feature / query_feature.norm(dim=-1, keepdim=True)

        query_feature = query_feature.cpu().numpy().astype('float32')

        # 检索
        scores, indices = self.index.search(query_feature, top_k)

        # 构建结果
        results = []
        for score, idx in zip(scores[0], indices[0]):
            results.append({
                'text': self.evidence_texts[idx],
                'score': float(score),
                'index': int(idx)
            })

        return results

    def retrieve_by_image(self, image: torch.Tensor, top_k: int = 5) -> List[Dict]:
        """
        使用图像查询检索证据

        Args:
            image: 图像张量 [1, 3, 224, 224]
            top_k: 返回前 k 个结果

        Returns:
            results: 检索结果列表
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")

        # 提取图像特征
        with torch.no_grad():
            image_feature = self.model.encode_image(image.to(self.device))
            image_feature = image_feature / image_feature.norm(dim=-1, keepdim=True)

        image_feature = image_feature.cpu().numpy().astype('float32')

        # 检索
        scores, indices = self.index.search(image_feature, top_k)

        # 构建结果
        results = []
        for score, idx in zip(scores[0], indices[0]):
            results.append({
                'text': self.evidence_texts[idx],
                'score': float(score),
                'index': int(idx)
            })

        return results

    def save_index(self, save_path: str):
        """保存索引"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        # 保存 FAISS 索引
        faiss.write_index(self.index, save_path + '.faiss')

        # 保存元数据
        metadata = {
            'evidence_texts': self.evidence_texts,
            'evidence_features': self.evidence_features
        }
        with open(save_path + '.pkl', 'wb') as f:
            pickle.dump(metadata, f)

        print(f"Index saved to {save_path}")

    def load_index(self, load_path: str):
        """加载索引"""
        # 加载 FAISS 索引
        self.index = faiss.read_index(load_path + '.faiss')

        # 加载元数据
        with open(load_path + '.pkl', 'rb') as f:
            metadata = pickle.load(f)

        self.evidence_texts = metadata['evidence_texts']
        self.evidence_features = metadata['evidence_features']

        print(f"Index loaded from {load_path}")


def create_sample_evidence_db(output_dir: str = "data/evidence_db/"):
    """
    创建示例证据库

    Args:
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)

    # 创建示例证据文本
    evidence_texts = [
        # 动物相关
        "Cats are small carnivorous mammals with retractable claws and excellent night vision.",
        "Dogs are domesticated animals known for their loyalty and companionship to humans.",
        "Birds have feathers, wings, and lay eggs. Most species can fly.",
        "Fish live in water and breathe through gills. They have fins for swimming.",
        "Elephants are the largest land animals with long trunks and tusks.",

        # 交通工具相关
        "Cars are motor vehicles with four wheels used for transportation on roads.",
        "Airplanes are aircraft that fly through the air using wings and engines.",
        "Bicycles are two-wheeled vehicles powered by pedaling.",
        "Trains run on railway tracks and can carry many passengers or cargo.",
        "Ships are large vessels that travel on water for transportation or recreation.",

        # 自然场景相关
        "Beaches are sandy or rocky shores beside oceans, seas, or lakes.",
        "Mountains are large natural elevations of the earth's surface.",
        "Forests are large areas covered with trees and undergrowth.",
        "Deserts are dry, barren areas with little rainfall and sparse vegetation.",
        "Rivers are natural flowing watercourses that move towards oceans or lakes.",

        # 颜色相关
        "Red is a primary color often associated with passion, danger, or love.",
        "Blue is a cool color associated with the sky and ocean.",
        "Green is the color of grass and leaves, associated with nature.",
        "Yellow is a bright color associated with sunshine and happiness.",
        "Black is the darkest color, the absence of light.",

        # 天气相关
        "Sunny weather means clear skies with bright sunshine.",
        "Rainy weather involves precipitation falling from clouds.",
        "Snowy weather occurs when frozen precipitation falls as snowflakes.",
        "Cloudy weather means the sky is covered with clouds blocking sunlight.",
        "Windy weather involves strong air movement.",

        # 建筑相关
        "Houses are buildings where people live, typically with rooms and a roof.",
        "Skyscrapers are very tall buildings with many floors.",
        "Bridges are structures built to span physical obstacles like rivers.",
        "Churches are buildings used for Christian religious worship.",
        "Museums are buildings that display collections of artifacts and art.",

        # 食物相关
        "Pizza is an Italian dish with a flat bread base topped with cheese and toppings.",
        "Hamburgers are sandwiches consisting of a patty between two buns.",
        "Sushi is a Japanese dish of vinegared rice with raw fish or vegetables.",
        "Pasta is an Italian food made from wheat flour dough.",
        "Salad is a dish of mixed vegetables, often served with dressing.",
    ]

    # 保存为文本文件
    with open(os.path.join(output_dir, "evidence_texts.txt"), 'w') as f:
        for text in evidence_texts:
            f.write(text + '\n')

    print(f"Sample evidence database created with {len(evidence_texts)} entries")
    print(f"Saved to {output_dir}")

    return evidence_texts


if __name__ == "__main__":
    # 测试代码
    print("Testing CLIPRetriever...")

    # 创建示例证据库
    evidence_texts = create_sample_evidence_db()

    # 加载 CLIP 模型
    import sys
    sys.path.append('..')
    from clip_utils import load_clip_model

    model, preprocess = load_clip_model()

    # 创建检索器
    retriever = CLIPRetriever(model)

    # 构建索引
    retriever.build_index(evidence_texts)

    # 测试文本检索
    query = "What are cats?"
    print(f"\nQuery: {query}")
    results = retriever.retrieve_by_text(query, top_k=3)

    print("\nTop 3 retrieved evidence:")
    for i, result in enumerate(results, 1):
        print(f"{i}. Score: {result['score']:.4f}")
        print(f"   Text: {result['text']}")

    # 保存索引
    retriever.save_index("data/evidence_db/index")

    print("\nRetriever test passed!")
