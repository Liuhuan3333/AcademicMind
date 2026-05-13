"""
增量更新模块

向已有知识图谱中增量添加新论文，无需重建整个索引。
这是 LightRAG 相比 GraphRAG 的核心优势。
"""

import asyncio
import os
import time
import json

from lightrag import LightRAG
from lightrag.llm.ollama import ollama_model_complete, ollama_embed
from lightrag.utils import EmbeddingFunc

from academic_mind.ingest.parser import parse_pdf
from academic_mind.ingest.cleaner import clean_text
from academic_mind.config import config


async def add_paper(pdf_path: str) -> dict:
    """
    增量添加一篇新论文到知识图谱

    参数:
        pdf_path: 新论文PDF路径
    返回:
        dict: 更新结果
    """
    start_time = time.time()

    # 解析和清洗
    print(f"解析: {pdf_path}")
    raw_text = parse_pdf(pdf_path)
    cleaned_text = clean_text(raw_text)
    print(f"  原始: {len(raw_text)} 字符 → 清洗后: {len(cleaned_text)} 字符")

    # 保存清洗文本
    os.makedirs(config.processed_dir, exist_ok=True)
    txt_filename = os.path.splitext(os.path.basename(pdf_path))[0] + ".txt"
    txt_path = os.path.join(config.processed_dir, txt_filename)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(cleaned_text)

    # 记录更新前图谱大小
    graph_file = os.path.join(config.working_dir, "graph_chunk_entity_relation.graphml")
    size_before = os.path.getsize(graph_file) if os.path.exists(graph_file) else 0

    # 增量插入
    rag = LightRAG(
        working_dir=config.working_dir,
        llm_model_func=ollama_model_complete,
        llm_model_name=config.llm_model,
        chunk_token_size=config.lightrag.chunk_token_size,
        chunk_overlap_token_size=config.lightrag.chunk_overlap_token_size,
        embedding_func=EmbeddingFunc(
            embedding_dim=config.embedding_dim,
            max_token_size=8192,
            func=lambda texts: ollama_embed(texts, model=config.embedding_model),
        ),
    )
    await rag.initialize_storages()

    print("增量插入中...")
    await rag.ainsert(cleaned_text)
    print("完成！")

    size_after = os.path.getsize(graph_file) if os.path.exists(graph_file) else 0
    elapsed = round(time.time() - start_time, 2)

    result = {
        "pdf_file": os.path.basename(pdf_path),
        "raw_chars": len(raw_text),
        "cleaned_chars": len(cleaned_text),
        "graph_size_before": size_before,
        "graph_size_after": size_after,
        "graph_size_increase": size_after - size_before,
        "elapsed_time": elapsed,
    }

    print(f"图谱: {size_before} → {size_after} 字节 (+{size_after - size_before})")
    print(f"耗时: {elapsed}s")
    return result
