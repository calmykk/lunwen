#!/bin/bash
# 下载数据集脚本

echo "Downloading datasets..."

# 创建数据目录
mkdir -p data

# CIFAR-100 和 Oxford Pets 会在首次运行时自动下载
echo "CIFAR-100 and Oxford-IIIT Pets will be downloaded automatically on first run."

# 创建 OK-VQA 示例数据
echo "Creating OK-VQA sample data..."
python -c "
from src.datasets import OKVQADataset
dataset = OKVQADataset(root='data/okvqa', split='val')
print(f'Created {len(dataset)} sample VQA entries')
"

# 创建证据库
echo "Creating evidence database..."
python -c "
from src.rag.retriever import create_sample_evidence_db
evidence_texts = create_sample_evidence_db('data/evidence_db/')
print(f'Created evidence database with {len(evidence_texts)} entries')
"

echo "Data preparation completed!"
