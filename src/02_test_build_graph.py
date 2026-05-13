"""
测试用一篇论文构建知识图谱
验证完整的 Pipeline：PDF解析 → 文本提取 → LightRAG建图
"""

import asyncio
import fitz  # PyMuPDF
from lightrag import LightRAG
from lightrag.llm.ollama import ollama_model_complete, ollama_embed
from lightrag.utils import EmbeddingFunc
import os

WORKING_DIR = "./working_dir"


def parse_pdf(pdf_path):
    """
    解析单个PDF文件，提取全部文本

    参数:
        pdf_path: PDF文件的路径
    返回:
        提取的纯文本内容（字符串）
    """
    doc = fitz.open(pdf_path)
    full_text = ""
    for page_num in range(doc.page_count):
        page = doc[page_num]
        full_text += page.get_text()
    doc.close()
    return full_text


async def main():
    # 1. 初始化LightRAG
    print("正在初始化LightRAG...")
    rag = LightRAG(
        working_dir=WORKING_DIR,
        llm_model_func=ollama_model_complete,
        llm_model_name="modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest",
        embedding_func=EmbeddingFunc(
            embedding_dim=1024,  # bge-m3 输出1024维向量
            max_token_size=8192,
            func=lambda texts: ollama_embed(texts, model="bge-m3"),
        ),
    )

    # 新版LightRAG必须先初始化存储
    await rag.initialize_storages()
    print("LightRAG初始化成功！")

    # 2. 解析论文PDF
    pdf_path = "data/papers/attention is all you need.pdf"
    print(f"正在解析论文: {pdf_path}")
    text = parse_pdf(pdf_path)
    print(f"提取文本长度: {len(text)} 字符")

    # 3. 将文本送入LightRAG构建知识图谱
    print("正在构建知识图谱（这会需要几分钟，请耐心等待）...")
    await rag.ainsert(text)
    print("知识图谱构建完成！")

    # 4. 验证知识图谱是否生成
    graph_file = os.path.join(WORKING_DIR, "graph_chunk_entity_relation.graphml")
    if os.path.exists(graph_file):
        file_size = os.path.getsize(graph_file)
        print(f"知识图谱文件已生成: {graph_file} ({file_size} 字节)")
    else:
        print("警告：知识图谱文件未生成！")


if __name__ == "__main__":
    asyncio.run(main())