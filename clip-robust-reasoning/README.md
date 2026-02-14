# CLIP 稳健零样本迁移与检索增强视觉推理

本项目实现了三项创新方法以提升 CLIP 的零样本性能和可信推理能力：

1. **无监督提示合成与筛选** (Unsupervised Prompt Synthesis & Selection)
2. **语言门控多层特征融合** (Language-Gated Multi-layer Feature Fusion)
3. **证据一致性视觉RAG** (Evidence-Consistency Visual-RAG)

## 环境要求

- Python 3.8+
- PyTorch 1.12+
- CUDA 11.3+ (推荐单卡 RTX 4090)
- 16GB+ GPU 内存

## 快速安装

```bash
# 进入项目目录
cd /root/autodl-tmp/clip-robust-reasoning

# 安装依赖
pip install -r requirements.txt

# 安装项目
pip install -e .
```

## 数据准备

### 自动下载（推荐）

```bash
bash scripts/download_data.sh
```

这将自动下载：
- CIFAR-100
- Oxford-IIIT Pets
- OK-VQA 样本数据

### 手动下载

如果自动下载失败，数据集会在首次运行时自动下载。

## 快速开始（10分钟跑通）

```bash
# 运行最小实验（使用 CIFAR-100 子集）
bash scripts/run_quick_test.sh
```

这将：
1. 生成并筛选提示词（10个类别）
2. 训练轻量级层融合模块
3. 运行 RAG 演示
4. 输出结果到 `outputs/quick_test/`

## 完整实验复现

### 实验 1: 零样本分类基线对比

```bash
# 运行所有基线方法
bash scripts/run_zeroshot_baselines.sh

# 输出: outputs/results/zeroshot_baselines.csv
```

### 实验 2: 提示合成与筛选

```bash
# 生成提示（规则模式，无需 LLM API）
python src/prompt_gen.py --dataset cifar100 --mode rule --num_prompts 20

# 筛选提示
python src/prompt_select.py --dataset cifar100 --top_m 5 --seed 42

# 评估
bash scripts/run_prompt_select.sh
```

### 实验 3: 语言门控多层融合

```bash
# 训练融合模块
python src/train_fusion.py \
    --dataset cifar100 \
    --epochs 10 \
    --lr 0.001 \
    --freeze_clip \
    --seed 42

# 评估
python src/evaluate_zeroshot.py \
    --method layer_fusion \
    --checkpoint outputs/models/fusion_best.pt
```

### 实验 4: 证据一致性 RAG

```bash
# 运行 RAG 推理（toy demo 模式）
bash scripts/run_rag_demo.sh
```

## 消融实验

```bash
# 消融 1: 提示数量 K
for K in 5 10 20 50; do
    python src/prompt_gen.py --dataset cifar100 --num_prompts $K --output outputs/prompts/K${K}.json
    python src/evaluate_zeroshot.py --dataset cifar100 --prompts outputs/prompts/K${K}.json
done

# 消融 2: 筛选数量 m
for m in 1 3 5 10; do
    python src/prompt_select.py --dataset cifar100 --top_m $m --output outputs/prompts/selected_m${m}.json
    python src/evaluate_zeroshot.py --dataset cifar100 --prompts outputs/prompts/selected_m${m}.json
done

# 消融 3: 融合层数
for L in 4 8 12; do
    python src/train_fusion.py --dataset cifar100 --num_layers $L --output outputs/models/fusion_L${L}.pt
done

# 消融 4: RAG 证据数量
for k in 1 3 5 10; do
    python src/rag/rag_infer.py --top_k $k --output outputs/results/rag_k${k}.json
done
```

## 项目结构

```
clip-robust-reasoning/
├── README.md
├── requirements.txt
├── setup.py
├── configs/
│   ├── default.yaml
│   └── datasets.yaml
├── src/
│   ├── __init__.py
│   ├── clip_utils.py          # CLIP 工具函数
│   ├── datasets.py             # 数据集加载
│   ├── prompt_gen.py           # 提示生成
│   ├── prompt_select.py        # 提示筛选
│   ├── layer_fusion.py         # 多层融合模块
│   ├── train_fusion.py         # 训练脚本
│   ├── evaluate_zeroshot.py    # 评估脚本
│   └── rag/
│       ├── __init__.py
│       ├── retriever.py        # 检索器
│       ├── evidence_check.py   # 证据一致性检查
│       └── rag_infer.py        # RAG 推理
├── scripts/
│   ├── download_data.sh
│   ├── run_quick_test.sh
│   ├── run_zeroshot_baselines.sh
│   ├── run_prompt_select.sh
│   ├── run_layer_fusion.sh
│   └── run_rag_demo.sh
├── data/                       # 数据目录
├── outputs/                    # 输出目录
│   ├── prompts/
│   ├── models/
│   ├── results/
│   └── visualizations/
└── notebooks/
    └── analysis.ipynb
```

## 随机种子

所有实验默认使用 `seed=42`，确保可复现性。

## 引用

如果使用本代码，请引用：

```bibtex
@article{yourname2024clip,
  title={Robust Zero-Shot Transfer and Evidence-Consistent Visual Reasoning for CLIP},
  author={Your Name},
  journal={arXiv preprint},
  year={2024}
}
```

## 许可证

MIT License

## 常见问题

### Q1: CUDA out of memory 怎么办？

减小 batch size：
```bash
python src/train_fusion.py --batch_size 16  # 默认是 32
```

### Q2: 数据下载失败怎么办？

数据集会在首次运行时自动下载。如果网络问题，可以手动下载后放到 `data/` 目录。

### Q3: 如何使用自己的数据集？

参考 `src/datasets.py` 中的实现，添加自定义数据集类。

### Q4: 如何使用 LLM API？

在 `src/prompt_gen.py` 中设置 API key：
```bash
python src/prompt_gen.py --mode llm --api_key YOUR_API_KEY
```
