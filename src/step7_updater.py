"""
增量更新功能
功能：向已有的知识图谱中增量添加新论文，无需重建整个索引

这是LightRAG相比GraphRAG的核心优势：
- GraphRAG：添加新文档需要重建整个图谱
- LightRAG：只需插入新内容，自动和已有图谱合并
"""

import asyncio
import os
import time
import json
from lightrag import LightRAG
from lightrag.llm.ollama import ollama_model_complete, ollama_embed
from lightrag.utils import EmbeddingFunc

# 导入PDF解析和清洗函数
from src.step1_ingest import parse_pdf, clean_text
from src.config import config

WORKING_DIR = config.working_dir
LLM_MODEL = config.llm_model
EMBEDDING_MODEL = config.embedding_model
EMBEDDING_DIM = config.embedding_dim
PROCESSED_DIR = config.processed_dir


def create_lightrag_instance():
    """
    创建LightRAG实例（配置必须和建图时一致）

    返回:
        LightRAG: 配置好的LightRAG对象
    """
    rag = LightRAG(
        working_dir=WORKING_DIR,
        llm_model_func=ollama_model_complete,
        llm_model_name=LLM_MODEL,
        chunk_token_size=600,
        chunk_overlap_token_size=100,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMBEDDING_DIM,
            max_token_size=8192,
            func=lambda texts: ollama_embed(texts, model=EMBEDDING_MODEL),
        ),
    )
    return rag


async def add_paper(pdf_path):
    """
    增量添加一篇新论文到已有的知识图谱

    完整流程：
    1. 解析PDF → 清洗文本
    2. 保存清洗后的文本
    3. 将文本插入已有的LightRAG图谱
    4. 验证图谱更新成功

    参数:
        pdf_path (str): 新论文的PDF路径
    返回:
        dict: 更新结果
    """
    start_time = time.time()

    # 第1步：解析和清洗
    print(f"正在解析论文: {pdf_path}")
    raw_text = parse_pdf(pdf_path)
    cleaned_text = clean_text(raw_text)
    print(f"  原始: {len(raw_text)} 字符 → 清洗后: {len(cleaned_text)} 字符")

    # 第2步：保存清洗后的文本
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    filename = os.path.basename(pdf_path)
    txt_filename = os.path.splitext(filename)[0] + ".txt"
    txt_path = os.path.join(PROCESSED_DIR, txt_filename)

    with open(txt_path, "w", encoding="utf-8") as file:
        file.write(cleaned_text)
    print(f"  清洗文本已保存: {txt_path}")

    # 第3步：记录更新前的图谱状态
    rag = create_lightrag_instance()
    await rag.initialize_storages()

    graph_file = os.path.join(WORKING_DIR, "graph_chunk_entity_relation.graphml")
    size_before = os.path.getsize(graph_file) if os.path.exists(graph_file) else 0

    # 第4步：增量插入（核心！不需要重建，直接插入）
    print("正在增量插入知识图谱...")
    await rag.ainsert(cleaned_text)
    print("增量插入完成！")

    # 第5步：记录更新后的图谱状态
    size_after = os.path.getsize(graph_file)

    elapsed = round(time.time() - start_time, 2)

    result = {
        "pdf_file": filename,
        "raw_chars": len(raw_text),
        "cleaned_chars": len(cleaned_text),
        "graph_size_before": size_before,
        "graph_size_after": size_after,
        "graph_size_increase": size_after - size_before,
        "elapsed_time": elapsed,
    }

    print(f"\n更新结果：")
    print(f"  图谱大小: {size_before} → {size_after} 字节 (+{size_after - size_before})")
    print(f"  总耗时: {elapsed} 秒")

    return result


async def main():
    """测试函数：演示增量更新流程"""
    print("=" * 50)
    print("LightRAG 增量更新演示")
    print("=" * 50)

    # 列出当前已有的论文
    print("\n当前已有的论文：")
    processed_files = sorted(
        [f for f in os.listdir(PROCESSED_DIR) if f.endswith(".txt")]
    )
    for f in processed_files:
        print(f"  - {f}")

    # 列出还可以添加的论文（PDF目录中还没有被处理的）
    papers_dir = "data/papers"
    pdf_files = sorted(
        [f for f in os.listdir(papers_dir) if f.endswith(".pdf")]
    )
    existing_txt = set(
        os.path.splitext(f)[0] + ".pdf" for f in processed_files
    )
    new_papers = [f for f in pdf_files if f not in existing_txt]

    print(f"\n可添加的新论文：")
    if new_papers:
        for f in new_papers:
            print(f"  - {f}")
    else:
        print("  （没有新论文，所有PDF都已处理）")
        print("\n提示：将新的PDF论文放入 data/papers/ 目录后重新运行即可")
        return

    # 逐篇增量添加
    results = []
    for pdf_file in new_papers:
        pdf_path = os.path.join(papers_dir, pdf_file)
        print(f"\n{'=' * 50}")
        result = await add_paper(pdf_path)
        results.append(result)

    # 保存更新记录
    record_path = os.path.join(WORKING_DIR, "incremental_update_record.json")
    with open(record_path, "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)
    print(f"\n更新记录已保存到: {record_path}")

    print("\n" + "=" * 50)
    print("增量更新演示完成！")
    print("=" * 50)
    print("关键结论：新增论文无需重建整个知识图谱，")
    print("只需将新内容插入即可，已有关系自动保留和合并。")


if __name__ == "__main__":
    asyncio.run(main())