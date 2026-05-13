"""
测试LightRAG与Ollama的联调
验证LLM和Embedding模型能被正确调用
"""

from lightrag import LightRAG
from lightrag.llm.ollama import ollama_model_complete, ollama_embed
from lightrag.utils import EmbeddingFunc
import os

# 创建工作目录（LightRAG会把知识图谱存到这里）
WORKING_DIR = "./working_dir"
if not os.path.exists(WORKING_DIR):
    os.mkdir(WORKING_DIR)

print("正在初始化LightRAG...")

# 初始化LightRAG实例
rag = LightRAG(
    working_dir=WORKING_DIR,
    llm_model_func=ollama_model_complete,
    llm_model_name="modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest",
    embedding_func=EmbeddingFunc(
        embedding_dim=768,
        max_token_size=8192,
        func=lambda texts: ollama_embed(texts, model="nomic-embed-text"),
    ),
)

print("LightRAG初始化成功！")