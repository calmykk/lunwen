"""
证据一致性检查模块
"""

import torch
import numpy as np
from typing import List, Dict, Tuple
import clip


class EvidenceConsistencyChecker:
    """证据一致性检查器"""

    def __init__(self, model, device: str = "cuda", threshold: float = 0.7):
        """
        Args:
            model: CLIP 模型
            device: 计算设备
            threshold: 一致性阈值
        """
        self.model = model
        self.device = device
        self.threshold = threshold

    def compute_answer_evidence_consistency(self,
                                           answer: str,
                                           evidence_list: List[str]) -> float:
        """
        计算答案与证据的一致性

        Consistency = mean(sim(answer, evidence_i))

        Args:
            answer: 答案文本
            evidence_list: 证据文本列表

        Returns:
            consistency_score: 一致性分数
        """
        if not evidence_list:
            return 0.0

        # 提取答案特征
        answer_tokens = clip.tokenize([answer], truncate=True).to(self.device)
        with torch.no_grad():
            answer_feature = self.model.encode_text(answer_tokens)
            answer_feature = answer_feature / answer_feature.norm(dim=-1, keepdim=True)

        # 提取证据特征
        evidence_tokens = clip.tokenize(evidence_list, truncate=True).to(self.device)
        with torch.no_grad():
            evidence_features = self.model.encode_text(evidence_tokens)
            evidence_features = evidence_features / evidence_features.norm(dim=-1, keepdim=True)

        # 计算相似度
        similarities = (answer_feature @ evidence_features.T).squeeze(0)

        # 平均一致性
        consistency = similarities.mean().item()

        return consistency

    def compute_reverse_retrieval_consistency(self,
                                             answer: str,
                                             question: str,
                                             retriever) -> float:
        """
        计算反向检索一致性

        使用答案检索，看是否能检索回原问题相关的内容

        Args:
            answer: 答案文本
            question: 问题文本
            retriever: 检索器对象

        Returns:
            consistency_score: 反向一致性分数
        """
        # 使用答案检索
        retrieved = retriever.retrieve_by_text(answer, top_k=5)

        # 计算检索结果与问题的相似度
        question_tokens = clip.tokenize([question], truncate=True).to(self.device)
        with torch.no_grad():
            question_feature = self.model.encode_text(question_tokens)
            question_feature = question_feature / question_feature.norm(dim=-1, keepdim=True)

        # 提取检索结果特征
        retrieved_texts = [r['text'] for r in retrieved]
        retrieved_tokens = clip.tokenize(retrieved_texts, truncate=True).to(self.device)
        with torch.no_grad():
            retrieved_features = self.model.encode_text(retrieved_tokens)
            retrieved_features = retrieved_features / retrieved_features.norm(dim=-1, keepdim=True)

        # 计算相似度
        similarities = (question_feature @ retrieved_features.T).squeeze(0)

        # 最大相似度作为反向一致性
        reverse_consistency = similarities.max().item()

        return reverse_consistency

    def check_consistency(self,
                         answer: str,
                         question: str,
                         evidence_list: List[str],
                         retriever=None) -> Dict[str, float]:
        """
        综合一致性检查

        Args:
            answer: 答案文本
            question: 问题文本
            evidence_list: 证据列表
            retriever: 检索器（可选，用于反向检索）

        Returns:
            consistency_scores: 一致性分数字典
        """
        # 答案-证据一致性
        answer_evidence_consistency = self.compute_answer_evidence_consistency(
            answer, evidence_list
        )

        # 反向检索一致性（如果提供了检索器）
        reverse_consistency = 0.0
        if retriever is not None:
            reverse_consistency = self.compute_reverse_retrieval_consistency(
                answer, question, retriever
            )

        # 综合一致性
        combined_consistency = (answer_evidence_consistency + reverse_consistency) / 2.0

        return {
            'answer_evidence_consistency': answer_evidence_consistency,
            'reverse_retrieval_consistency': reverse_consistency,
            'combined_consistency': combined_consistency,
            'is_consistent': combined_consistency >= self.threshold
        }

    def suggest_correction(self,
                          answer: str,
                          evidence_list: List[str]) -> str:
        """
        基于证据建议修正答案

        Args:
            answer: 原始答案
            evidence_list: 证据列表

        Returns:
            corrected_answer: 修正后的答案（简化版本）
        """
        if not evidence_list:
            return answer

        # 简化策略：选择与证据最相关的关键词
        # 实际应用中应该使用 LLM 进行更智能的修正

        # 提取答案特征
        answer_tokens = clip.tokenize([answer], truncate=True).to(self.device)
        with torch.no_grad():
            answer_feature = self.model.encode_text(answer_tokens)
            answer_feature = answer_feature / answer_feature.norm(dim=-1, keepdim=True)

        # 找到最相关的证据
        evidence_tokens = clip.tokenize(evidence_list, truncate=True).to(self.device)
        with torch.no_grad():
            evidence_features = self.model.encode_text(evidence_tokens)
            evidence_features = evidence_features / evidence_features.norm(dim=-1, keepdim=True)

        similarities = (answer_feature @ evidence_features.T).squeeze(0)
        best_evidence_idx = similarities.argmax().item()
        best_evidence = evidence_list[best_evidence_idx]

        # 简单修正：如果一致性低，建议参考最相关证据
        if similarities[best_evidence_idx].item() < self.threshold:
            corrected = f"{answer} (Note: Based on evidence: {best_evidence[:100]}...)"
        else:
            corrected = answer

        return corrected


def test_consistency_checker():
    """测试一致性检查器"""
    print("Testing EvidenceConsistencyChecker...")

    # 加载 CLIP 模型
    import sys
    sys.path.append('..')
    from clip_utils import load_clip_model

    model, _ = load_clip_model()

    # 创建检查器
    checker = EvidenceConsistencyChecker(model, threshold=0.7)

    # 测试案例 1: 高一致性
    print("\n=== Test Case 1: High Consistency ===")
    answer = "The animal in the image is a cat."
    evidence = [
        "Cats are small carnivorous mammals with retractable claws.",
        "Cats have excellent night vision and are popular pets.",
        "Domestic cats are often kept as household pets."
    ]

    scores = checker.check_consistency(answer, "What animal is this?", evidence)
    print(f"Answer: {answer}")
    print(f"Consistency scores: {scores}")

    # 测试案例 2: 低一致性
    print("\n=== Test Case 2: Low Consistency ===")
    answer = "The animal in the image is a dog."
    evidence = [
        "Cats are small carnivorous mammals with retractable claws.",
        "Cats have excellent night vision and are popular pets.",
        "Domestic cats are often kept as household pets."
    ]

    scores = checker.check_consistency(answer, "What animal is this?", evidence)
    print(f"Answer: {answer}")
    print(f"Consistency scores: {scores}")

    # 建议修正
    corrected = checker.suggest_correction(answer, evidence)
    print(f"Suggested correction: {corrected}")

    print("\nConsistency checker test passed!")


if __name__ == "__main__":
    test_consistency_checker()
