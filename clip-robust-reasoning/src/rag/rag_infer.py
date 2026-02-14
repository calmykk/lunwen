"""
RAG 推理模块
实现检索增强的视觉问答
"""

import os
import argparse
import json
import torch
from typing import List, Dict, Optional
from PIL import Image

from retriever import CLIPRetriever, create_sample_evidence_db
from evidence_check import EvidenceConsistencyChecker


class VisualRAGSystem:
    """视觉 RAG 系统"""

    def __init__(self, model, preprocess, device: str = "cuda",
                 mode: str = "rule", consistency_threshold: float = 0.7):
        """
        Args:
            model: CLIP 模型
            preprocess: 图像预处理函数
            device: 计算设备
            mode: 推理模式 (rule | llm)
            consistency_threshold: 一致性阈值
        """
        self.model = model
        self.preprocess = preprocess
        self.device = device
        self.mode = mode
        self.consistency_threshold = consistency_threshold

        # 初始化检索器
        self.retriever = CLIPRetriever(model, device)

        # 初始化一致性检查器
        self.consistency_checker = EvidenceConsistencyChecker(
            model, device, consistency_threshold
        )

    def setup_evidence_db(self, evidence_texts: List[str]):
        """设置证据库"""
        self.retriever.build_index(evidence_texts)

    def load_evidence_db(self, db_path: str):
        """加载证据库"""
        self.retriever.load_index(db_path)

    def answer_question_rule_based(self, question: str, evidence_list: List[str]) -> str:
        """
        基于规则的问答（简化版本）

        Args:
            question: 问题
            evidence_list: 证据列表

        Returns:
            answer: 答案
        """
        # 简化策略：返回最相关的证据作为答案
        if not evidence_list:
            return "I don't have enough information to answer this question."

        # 使用第一条证据（最相关）
        answer = evidence_list[0]

        # 根据问题类型调整答案格式
        question_lower = question.lower()

        if "what" in question_lower:
            # What 问题：直接返回证据
            answer = f"Based on the evidence: {answer}"
        elif "where" in question_lower:
            # Where 问题：提取位置信息
            answer = f"The location is described as: {answer}"
        elif "why" in question_lower:
            # Why 问题：提取原因
            answer = f"The reason is: {answer}"
        elif "how" in question_lower:
            # How 问题：提取方法
            answer = f"The method is: {answer}"
        else:
            # 其他问题
            answer = f"According to the evidence: {answer}"

        return answer

    def answer_question_llm_based(self, question: str, evidence_list: List[str],
                                  api_key: Optional[str] = None) -> str:
        """
        基于 LLM 的问答

        Args:
            question: 问题
            evidence_list: 证据列表
            api_key: OpenAI API key

        Returns:
            answer: 答案
        """
        if api_key is None:
            print("Warning: No API key provided. Falling back to rule-based answering.")
            return self.answer_question_rule_based(question, evidence_list)

        try:
            import openai
            openai.api_key = api_key

            # 构建提示
            evidence_text = "\n".join([f"- {ev}" for ev in evidence_list])

            prompt = f"""Based on the following evidence, answer the question.

Evidence:
{evidence_text}

Question: {question}

Answer (be concise and factual):"""

            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=150
            )

            answer = response.choices[0].message.content.strip()
            return answer

        except Exception as e:
            print(f"LLM generation failed: {e}. Using rule-based fallback.")
            return self.answer_question_rule_based(question, evidence_list)

    def infer(self, question: str, image_path: Optional[str] = None,
             top_k: int = 5, api_key: Optional[str] = None) -> Dict:
        """
        执行 RAG 推理

        Args:
            question: 问题
            image_path: 图像路径（可选）
            top_k: 检索证据数量
            api_key: OpenAI API key（LLM 模式需要）

        Returns:
            result: 推理结果字典
        """
        # 步骤 1: 检索证据
        if image_path is not None:
            # 使用图像检索
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.preprocess(image).unsqueeze(0)
            retrieved = self.retriever.retrieve_by_image(image_tensor, top_k=top_k)
        else:
            # 使用文本检索
            retrieved = self.retriever.retrieve_by_text(question, top_k=top_k)

        evidence_list = [r['text'] for r in retrieved]

        # 步骤 2: 生成答案
        if self.mode == "rule":
            answer = self.answer_question_rule_based(question, evidence_list)
        else:
            answer = self.answer_question_llm_based(question, evidence_list, api_key)

        # 步骤 3: 一致性检查
        consistency_scores = self.consistency_checker.check_consistency(
            answer, question, evidence_list, self.retriever
        )

        # 步骤 4: 如果一致性低，尝试修正
        if not consistency_scores['is_consistent']:
            corrected_answer = self.consistency_checker.suggest_correction(
                answer, evidence_list
            )
        else:
            corrected_answer = answer

        # 构建结果
        result = {
            'question': question,
            'image_path': image_path,
            'retrieved_evidence': retrieved,
            'initial_answer': answer,
            'consistency_scores': consistency_scores,
            'final_answer': corrected_answer,
            'is_corrected': (answer != corrected_answer)
        }

        return result


def main():
    parser = argparse.ArgumentParser(description="Visual RAG inference")
    parser.add_argument("--mode", type=str, default="rule", choices=["rule", "llm"],
                       help="Inference mode")
    parser.add_argument("--question", type=str, default="What are cats?",
                       help="Question to answer")
    parser.add_argument("--image", type=str, default=None, help="Image path (optional)")
    parser.add_argument("--top_k", type=int, default=5, help="Number of evidence to retrieve")
    parser.add_argument("--consistency_threshold", type=float, default=0.7,
                       help="Consistency threshold")
    parser.add_argument("--api_key", type=str, default=None, help="OpenAI API key (for LLM mode)")
    parser.add_argument("--evidence_db", type=str, default="data/evidence_db/index",
                       help="Evidence database path")
    parser.add_argument("--output", type=str, default="outputs/results/rag_result.json",
                       help="Output file")
    parser.add_argument("--device", type=str, default="cuda", help="Device")

    args = parser.parse_args()

    # 加载 CLIP 模型
    print("Loading CLIP model...")
    import sys
    sys.path.append('..')
    from clip_utils import load_clip_model

    model, preprocess = load_clip_model(device=args.device)

    # 创建 RAG 系统
    print("Creating Visual RAG system...")
    rag_system = VisualRAGSystem(
        model, preprocess, args.device,
        mode=args.mode,
        consistency_threshold=args.consistency_threshold
    )

    # 设置证据库
    if os.path.exists(args.evidence_db + '.faiss'):
        print(f"Loading evidence database from {args.evidence_db}...")
        rag_system.load_evidence_db(args.evidence_db)
    else:
        print("Creating sample evidence database...")
        evidence_texts = create_sample_evidence_db()
        rag_system.setup_evidence_db(evidence_texts)
        rag_system.retriever.save_index(args.evidence_db)

    # 执行推理
    print(f"\nQuestion: {args.question}")
    if args.image:
        print(f"Image: {args.image}")

    result = rag_system.infer(
        args.question,
        image_path=args.image,
        top_k=args.top_k,
        api_key=args.api_key
    )

    # 打印结果
    print("\n" + "="*60)
    print("RAG Inference Result")
    print("="*60)
    print(f"\nQuestion: {result['question']}")

    print(f"\nRetrieved Evidence (Top {args.top_k}):")
    for i, ev in enumerate(result['retrieved_evidence'], 1):
        print(f"  {i}. Score: {ev['score']:.4f}")
        print(f"     {ev['text'][:100]}...")

    print(f"\nInitial Answer: {result['initial_answer']}")

    print(f"\nConsistency Scores:")
    for key, value in result['consistency_scores'].items():
        if isinstance(value, bool):
            print(f"  {key}: {value}")
        else:
            print(f"  {key}: {value:.4f}")

    if result['is_corrected']:
        print(f"\n⚠️  Answer was corrected due to low consistency")

    print(f"\nFinal Answer: {result['final_answer']}")
    print("="*60)

    # 保存结果
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"\nResult saved to {args.output}")


if __name__ == "__main__":
    main()
