#!/bin/bash
# 运行 RAG 演示

echo "Running RAG demo..."

OUTPUT_DIR="outputs/results/rag"
mkdir -p $OUTPUT_DIR

# 创建证据库
echo "Creating evidence database..."
python -c "
from src.rag.retriever import create_sample_evidence_db, CLIPRetriever
from src.clip_utils import load_clip_model

# 创建证据
evidence_texts = create_sample_evidence_db('data/evidence_db/')

# 构建索引
model, _ = load_clip_model()
retriever = CLIPRetriever(model)
retriever.build_index(evidence_texts)
retriever.save_index('data/evidence_db/index')
print('Evidence database created!')
"

# 测试不同的问题
questions=(
    "What are cats?"
    "What color is red?"
    "What are cars?"
    "Where are beaches located?"
    "What is sunny weather?"
)

echo ""
echo "Running RAG inference on sample questions..."

for i in "${!questions[@]}"; do
    question="${questions[$i]}"
    echo ""
    echo "Question $((i+1)): $question"

    python src/rag/rag_infer.py \
        --mode rule \
        --question "$question" \
        --top_k 5 \
        --consistency_threshold 0.7 \
        --evidence_db data/evidence_db/index \
        --output $OUTPUT_DIR/result_q${i}.json
done

echo ""
echo "RAG demo completed!"
echo "Results saved to $OUTPUT_DIR/"
