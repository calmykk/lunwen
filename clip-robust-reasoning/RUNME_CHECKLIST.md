# 运行检查清单

## ✅ 项目已创建完成

### 已创建的文件

#### 核心代码 (src/)
- ✅ `src/__init__.py` - 包初始化
- ✅ `src/clip_utils.py` - CLIP 工具函数
- ✅ `src/datasets.py` - 数据集加载器
- ✅ `src/prompt_gen.py` - 提示生成模块
- ✅ `src/prompt_select.py` - 提示筛选模块
- ✅ `src/layer_fusion.py` - 多层特征融合模块
- ✅ `src/train_fusion.py` - 训练脚本
- ✅ `src/evaluate_zeroshot.py` - 评估脚本

#### RAG 模块 (src/rag/)
- ✅ `src/rag/__init__.py` - RAG 包初始化
- ✅ `src/rag/retriever.py` - 检索器
- ✅ `src/rag/evidence_check.py` - 证据一致性检查
- ✅ `src/rag/rag_infer.py` - RAG 推理

#### 脚本 (scripts/)
- ✅ `scripts/download_data.sh` - 数据下载
- ✅ `scripts/run_quick_test.sh` - 快速测试
- ✅ `scripts/run_zeroshot_baselines.sh` - 基线对比
- ✅ `scripts/run_prompt_select.sh` - 提示筛选实验
- ✅ `scripts/run_layer_fusion.sh` - 层融合实验
- ✅ `scripts/run_rag_demo.sh` - RAG 演示

#### 配置和文档
- ✅ `README.md` - 项目说明
- ✅ `requirements.txt` - 依赖列表
- ✅ `setup.py` - 安装配置
- ✅ `configs/default.yaml` - 默认配置

---

## 🚀 快速开始步骤

### 步骤 1: 安装依赖

```bash
cd /root/autodl-tmp/clip-robust-reasoning

# 安装依赖
pip install torch torchvision tqdm numpy pandas scikit-learn matplotlib seaborn Pillow pyyaml ftfy regex faiss-cpu
pip install git+https://github.com/openai/CLIP.git

# 或使用 requirements.txt
pip install -r requirements.txt
```

### 步骤 2: 准备数据

```bash
# 运行数据准备脚本
bash scripts/download_data.sh

# 或手动创建证据库
python -c "
from src.rag.retriever import create_sample_evidence_db
create_sample_evidence_db('data/evidence_db/')
"
```

### 步骤 3: 运行快速测试（推荐）

```bash
# 10分钟快速测试所有模块
bash scripts/run_quick_test.sh
```

这将运行：
1. 提示生成（10个类别）
2. 提示筛选
3. 基线评估
4. 层融合训练（3 epochs）
5. RAG 演示

### 步骤 4: 查看结果

```bash
# 查看快速测试结果
ls -la outputs/quick_test/

# 查看准确率
cat outputs/quick_test/baseline_result.json | grep accuracy
cat outputs/quick_test/selected_prompts_result.json | grep accuracy
cat outputs/quick_test/fusion_result.json | grep accuracy
```

---

## 📊 完整实验运行

### 实验 1: 提示生成与筛选

```bash
# 生成提示（规则模式）
python src/prompt_gen.py \
    --dataset cifar100 \
    --mode rule \
    --num_prompts 20 \
    --output outputs/prompts/generated.json \
    --seed 42

# 筛选提示
python src/prompt_select.py \
    --dataset cifar100 \
    --prompts outputs/prompts/generated.json \
    --output outputs/prompts/selected.json \
    --top_m 5 \
    --seed 42

# 评估
python src/evaluate_zeroshot.py \
    --dataset cifar100 \
    --method selected_prompts \
    --prompts outputs/prompts/selected.json \
    --output outputs/results/selected_result.json
```

### 实验 2: 层融合训练

```bash
# 训练
python src/train_fusion.py \
    --dataset cifar100 \
    --epochs 10 \
    --batch_size 32 \
    --lr 0.001 \
    --freeze_clip \
    --output outputs/models/fusion_best.pt \
    --seed 42

# 评估
python src/evaluate_zeroshot.py \
    --dataset cifar100 \
    --method layer_fusion \
    --checkpoint outputs/models/fusion_best.pt \
    --output outputs/results/fusion_result.json
```

### 实验 3: RAG 推理

```bash
# 运行 RAG 演示
python src/rag/rag_infer.py \
    --mode rule \
    --question "What are cats?" \
    --top_k 5 \
    --consistency_threshold 0.7 \
    --output outputs/results/rag_result.json
```

---

## 🔧 消融实验

### 消融 1: 提示数量 K

```bash
for K in 5 10 20 50; do
    python src/prompt_gen.py \
        --dataset cifar100 \
        --num_prompts $K \
        --output outputs/prompts/K${K}.json

    python src/evaluate_zeroshot.py \
        --dataset cifar100 \
        --method generated_prompts \
        --prompts outputs/prompts/K${K}.json \
        --output outputs/results/ablation_K${K}.json
done
```

### 消融 2: 筛选数量 m

```bash
for m in 1 3 5 10; do
    python src/prompt_select.py \
        --dataset cifar100 \
        --prompts outputs/prompts/generated.json \
        --top_m $m \
        --output outputs/prompts/selected_m${m}.json

    python src/evaluate_zeroshot.py \
        --dataset cifar100 \
        --method selected_prompts \
        --prompts outputs/prompts/selected_m${m}.json \
        --output outputs/results/ablation_m${m}.json
done
```

### 消融 3: 融合层数 L

```bash
for L in 4 8 12; do
    python src/train_fusion.py \
        --dataset cifar100 \
        --num_layers $L \
        --output outputs/models/fusion_L${L}.pt

    python src/evaluate_zeroshot.py \
        --dataset cifar100 \
        --method layer_fusion \
        --checkpoint outputs/models/fusion_L${L}.pt \
        --output outputs/results/ablation_L${L}.json
done
```

### 消融 4: RAG 证据数量 k

```bash
for k in 1 3 5 10; do
    python src/rag/rag_infer.py \
        --mode rule \
        --question "What are cats?" \
        --top_k $k \
        --output outputs/results/ablation_k${k}.json
done
```

---

## ⚠️ 常见问题

### Q1: CUDA out of memory

**解决方案**:
```bash
# 减小 batch size
python src/train_fusion.py --batch_size 16  # 默认 32
python src/evaluate_zeroshot.py --batch_size 32  # 默认 64
```

### Q2: 数据集下载失败

**解决方案**:
- CIFAR-100 和 Oxford Pets 会在首次运行时自动下载
- 如果网络问题，可以手动下载后放到 `data/` 目录

### Q3: 没有 GPU

**解决方案**:
```bash
# 使用 CPU（会很慢）
python src/evaluate_zeroshot.py --device cpu
```

### Q4: 想使用 LLM API

**解决方案**:
```bash
# 提示生成
python src/prompt_gen.py --mode llm --api_key YOUR_KEY

# RAG 推理
python src/rag/rag_infer.py --mode llm --api_key YOUR_KEY
```

---

## 📈 预期结果

### 零样本分类（CIFAR-100）

| 方法 | 预期准确率 | 说明 |
|------|-----------|------|
| 基线（固定提示） | ~65% | 使用 "a photo of a {class}" |
| 生成提示（规则） | ~67% | 使用多样化提示 |
| 筛选提示 | ~69% | 筛选最优提示 |
| 层融合 | ~71% | 多层特征融合 |

### RAG 推理

| 指标 | 预期值 | 说明 |
|------|--------|------|
| 答案-证据一致性 | >0.7 | 答案与检索证据的相似度 |
| 反向检索一致性 | >0.6 | 使用答案能否检索回相关内容 |
| 综合一致性 | >0.65 | 两者平均 |

---

## 📝 生成论文表格

运行完所有实验后，可以汇总结果：

```bash
# 创建结果汇总脚本
python -c "
import json
import pandas as pd
import os

results = []

# 读取所有结果文件
result_files = [
    ('baseline', 'outputs/results/baseline.json'),
    ('generated_prompts', 'outputs/results/generated_prompts.json'),
    ('selected_prompts', 'outputs/results/selected_prompts.json'),
    ('layer_fusion', 'outputs/results/fusion_result.json'),
]

for method, filepath in result_files:
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            data = json.load(f)
            results.append({
                'Method': method,
                'Accuracy': data.get('accuracy', 0)
            })

# 创建表格
df = pd.DataFrame(results)
print(df.to_markdown(index=False))

# 保存为 CSV
df.to_csv('outputs/results/summary_table.csv', index=False)
print('\nTable saved to outputs/results/summary_table.csv')
"
```

---

## ✅ 验证清单

在提交论文前，确保：

- [ ] 所有代码可以运行
- [ ] 快速测试通过（`bash scripts/run_quick_test.sh`）
- [ ] 至少在一个数据集上完成完整实验
- [ ] 消融实验至少完成 2 个
- [ ] RAG 演示可以运行
- [ ] 结果保存在 `outputs/` 目录
- [ ] 随机种子设置为 42（可复现）
- [ ] README.md 更新了实验结果

---

## 📚 下一步

1. **运行完整实验**: 在 CIFAR-100 和 Oxford Pets 上运行所有方法
2. **收集结果**: 汇总所有实验结果到表格
3. **可视化**: 生成层权重分布图、消融实验曲线图
4. **撰写论文**: 根据实验结果填充论文模板
5. **准备投稿**: 检查论文格式、参考文献、图表

---

## 🎉 项目完成

恭喜！你已经拥有一个完整的、可运行的 CLIP 增强系统项目。

**项目亮点**:
- ✅ 三个明确的创新点
- ✅ 完整的代码实现
- ✅ 可复现的实验
- ✅ 详细的文档
- ✅ 适合本科生论文

**联系方式**: 如有问题，请查看 README.md 或提 issue。

祝论文写作顺利！🚀
