"""
测试LightRAG的查询功能
用三种检索模式回答问题，验证知识图谱可用
"""

import asyncio
from lightrag import LightRAG
from lightrag.llm.ollama import ollama_model_complete, ollama_embed
from lightrag.utils import EmbeddingFunc
from lightrag import QueryParam   # 新版：查询参数类

WORKING_DIR = "./working_dir"


async def main():
    # 1. 初始化LightRAG（配置必须和建图时一致！）
    print("正在初始化LightRAG...")
    rag = LightRAG(
        working_dir=WORKING_DIR,
        llm_model_func=ollama_model_complete,
        llm_model_name="modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest",
        embedding_func=EmbeddingFunc(
            embedding_dim=1024,
            max_token_size=8192,
            func=lambda texts: ollama_embed(texts, model="bge-m3"),
        ),
    )
    await rag.initialize_storages()
    print("LightRAG初始化成功！\n")

    # 2. 定义测试问题
    question = "What is the Transformer architecture?"

    # 3. 用三种模式查询
    print(f"问题: {question}\n")

    print("=" * 50)
    print("【Local模式】针对具体实体的精确检索")
    print("=" * 50)
    local_result = await rag.aquery(
        question,
        param=QueryParam(mode="local")   # 新版写法
    )
    print(local_result[:300])
    print("...\n")

    print("=" * 50)
    print("【Global模式】针对宏观主题的综合检索")
    print("=" * 50)
    global_result = await rag.aquery(
        question,
        param=QueryParam(mode="global")  # 新版写法
    )
    print(global_result[:300])
    print("...\n")

    print("=" * 50)
    print("【Hybrid模式】融合Local和Global的混合检索")
    print("=" * 50)
    hybrid_result = await rag.aquery(
        question,
        param=QueryParam(mode="mix")     # 新版中 mix 就是之前的 hybrid
    )
    print(hybrid_result[:300])
    print("...\n")

    print("三种模式查询全部完成！")


if __name__ == "__main__":
    asyncio.run(main())