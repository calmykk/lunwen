"""
提示生成模块
支持两种模式：
1. 规则模式（rule）：基于同义词和模板扩展
2. LLM 模式（llm）：使用大语言模型生成
"""

import os
import json
import argparse
from typing import List, Dict
import random


class PromptGenerator:
    """提示生成器基类"""

    def __init__(self, num_prompts: int = 20, seed: int = 42):
        self.num_prompts = num_prompts
        self.seed = seed
        random.seed(seed)

    def generate(self, classnames: List[str]) -> Dict[str, List[str]]:
        """
        生成提示

        Args:
            classnames: 类别名称列表

        Returns:
            prompts: {class_name: [prompt1, prompt2, ...]}
        """
        raise NotImplementedError


class RuleBasedPromptGenerator(PromptGenerator):
    """基于规则的提示生成器"""

    def __init__(self, num_prompts: int = 20, seed: int = 42):
        super().__init__(num_prompts, seed)

        # 定义提示模板组件
        self.determiners = ["a", "the", "one", "this"]
        self.quality_adjectives = [
            "high quality", "clear", "sharp", "detailed", "professional",
            "good", "nice", "beautiful", "excellent"
        ]
        self.view_adjectives = [
            "close-up", "full", "side", "front", "top", "aerial"
        ]
        self.contexts = [
            "in the scene", "in the image", "in the photo", "in the picture",
            "in nature", "in the wild", "in real life"
        ]
        self.photo_types = [
            "photo", "picture", "image", "photograph", "shot", "snapshot"
        ]

    def generate(self, classnames: List[str]) -> Dict[str, List[str]]:
        """生成基于规则的提示"""
        prompts_dict = {}

        for classname in classnames:
            prompts = self._generate_for_class(classname)
            prompts_dict[classname] = prompts

        return prompts_dict

    def _generate_for_class(self, classname: str) -> List[str]:
        """为单个类别生成提示"""
        prompts = []

        # 模板 1: 基础模板
        prompts.append(f"a photo of a {classname}")
        prompts.append(f"a picture of a {classname}")
        prompts.append(f"an image of a {classname}")

        # 模板 2: 带质量形容词
        for adj in random.sample(self.quality_adjectives, min(3, len(self.quality_adjectives))):
            det = random.choice(self.determiners)
            photo_type = random.choice(self.photo_types)
            prompts.append(f"{det} {adj} {photo_type} of a {classname}")

        # 模板 3: 带视角形容词
        for adj in random.sample(self.view_adjectives, min(3, len(self.view_adjectives))):
            det = random.choice(self.determiners)
            photo_type = random.choice(self.photo_types)
            prompts.append(f"{det} {adj} {photo_type} of a {classname}")

        # 模板 4: 带上下文
        for ctx in random.sample(self.contexts, min(3, len(self.contexts))):
            prompts.append(f"a {classname} {ctx}")

        # 模板 5: 组合模板
        while len(prompts) < self.num_prompts:
            det = random.choice(self.determiners)
            adj = random.choice(self.quality_adjectives + self.view_adjectives)
            photo_type = random.choice(self.photo_types)
            prompts.append(f"{det} {adj} {photo_type} of a {classname}")

        # 去重
        prompts = list(dict.fromkeys(prompts))

        # 确保数量
        prompts = prompts[:self.num_prompts]

        # 如果不够，补充基础模板
        while len(prompts) < self.num_prompts:
            prompts.append(f"a photo of a {classname}")

        return prompts[:self.num_prompts]


class LLMPromptGenerator(PromptGenerator):
    """基于 LLM 的提示生成器"""

    def __init__(self, num_prompts: int = 20, seed: int = 42,
                 model: str = "gpt-3.5-turbo", api_key: str = None):
        super().__init__(num_prompts, seed)
        self.model = model
        self.api_key = api_key

        if api_key is None:
            print("Warning: No API key provided. Falling back to rule-based generation.")
            self.fallback = RuleBasedPromptGenerator(num_prompts, seed)
        else:
            self.fallback = None

    def generate(self, classnames: List[str]) -> Dict[str, List[str]]:
        """使用 LLM 生成提示"""
        if self.fallback is not None:
            return self.fallback.generate(classnames)

        prompts_dict = {}

        for classname in classnames:
            prompts = self._generate_with_llm(classname)
            prompts_dict[classname] = prompts

        return prompts_dict

    def _generate_with_llm(self, classname: str) -> List[str]:
        """使用 LLM API 生成提示"""
        try:
            import openai
            openai.api_key = self.api_key

            prompt = f"""Generate {self.num_prompts} diverse and descriptive prompts for CLIP image classification.
The target class is: {classname}

Requirements:
1. Each prompt should be a complete sentence describing an image
2. Use varied sentence structures and descriptive words
3. Include different perspectives, qualities, and contexts
4. Format: "a photo of a {{class}}" style
5. One prompt per line

Now generate {self.num_prompts} prompts for: {classname}
"""

            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=500
            )

            generated_text = response.choices[0].message.content
            prompts = [line.strip() for line in generated_text.split('\n') if line.strip()]

            # 确保数量
            prompts = prompts[:self.num_prompts]

            # 如果不够，补充基础模板
            while len(prompts) < self.num_prompts:
                prompts.append(f"a photo of a {classname}")

            return prompts

        except Exception as e:
            print(f"LLM generation failed: {e}. Using rule-based fallback.")
            fallback = RuleBasedPromptGenerator(self.num_prompts, self.seed)
            return fallback._generate_for_class(classname)


def main():
    parser = argparse.ArgumentParser(description="Generate prompts for CLIP")
    parser.add_argument("--dataset", type=str, default="cifar100", help="Dataset name")
    parser.add_argument("--mode", type=str, default="rule", choices=["rule", "llm"], help="Generation mode")
    parser.add_argument("--num_prompts", type=int, default=20, help="Number of prompts per class")
    parser.add_argument("--api_key", type=str, default=None, help="OpenAI API key (for LLM mode)")
    parser.add_argument("--output", type=str, default="outputs/prompts/generated.json", help="Output file")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--num_classes", type=int, default=None, help="Number of classes (for quick test)")

    args = parser.parse_args()

    # 获取类别名称
    from datasets import get_classnames
    classnames = get_classnames(args.dataset)

    # 如果指定了类别数量，只使用前 N 个类别
    if args.num_classes is not None:
        classnames = classnames[:args.num_classes]

    print(f"Generating prompts for {len(classnames)} classes...")

    # 创建生成器
    if args.mode == "rule":
        generator = RuleBasedPromptGenerator(num_prompts=args.num_prompts, seed=args.seed)
    else:
        generator = LLMPromptGenerator(
            num_prompts=args.num_prompts,
            seed=args.seed,
            api_key=args.api_key
        )

    # 生成提示
    prompts_dict = generator.generate(classnames)

    # 保存结果
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(prompts_dict, f, indent=2)

    print(f"Prompts saved to {args.output}")

    # 打印示例
    print("\nExample prompts for first class:")
    first_class = classnames[0]
    for i, prompt in enumerate(prompts_dict[first_class][:5], 1):
        print(f"  {i}. {prompt}")


if __name__ == "__main__":
    main()
