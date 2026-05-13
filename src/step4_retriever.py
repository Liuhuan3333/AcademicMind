"""
双路检索引擎 - LightRAG 部分
功能：封装LightRAG的三种检索模式，提供统一的查询接口
支持模式：Local（局部实体检索）、Global（全局主题检索）、Mix（混合检索）

v2 改进：配置驱动，所有参数从 config.yaml 读取
"""

import asyncio
import time
from lightrag import LightRAG, QueryParam
from lightrag.llm.ollama import ollama_model_complete, ollama_embed
from lightrag.utils import EmbeddingFunc
from src.config import config

VALID_MODES = ["local", "global", "mix"]


class LightRAGRetriever:
    """
    LightRAG检索器

    封装了LightRAG的三种检索模式，提供统一的查询接口
    并记录每次查询的耗时

    用法:
        retriever = LightRAGRetriever()
        result = retriever.query("What is BERT?", mode="local")
    """

    def __init__(self):
        """初始化LightRAG实例（配置来自 config.yaml）"""
        self.rag = LightRAG(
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
        self._initialized = False

    async def ensure_initialized(self):
        """
        确保LightRAG存储已初始化

        只会在第一次调用时执行初始化，之后直接跳过
        这样多次查询时不用重复初始化
        """
        if not self._initialized:
            await self.rag.initialize_storages()
            self._initialized = True

    async def aquery(self, question, mode="mix"):
        """
        异步查询方法

        参数:
            question (str): 查询问题
            mode (str): 检索模式，可选 "local" / "global" / "mix"

        返回:
            dict: 包含回答和元信息的结果字典
                - answer (str): 回答内容
                - mode (str): 使用的检索模式
                - question (str): 原始问题
                - response_time (float): 响应时间（秒）
        """
        # 检查模式是否合法
        if mode not in VALID_MODES:
            raise ValueError(f"非法模式 '{mode}'，可选模式: {VALID_MODES}")

        # 确保已初始化
        await self.ensure_initialized()

        # 记录开始时间
        start_time = time.time()

        # 调用LightRAG查询
        answer = await self.rag.aquery(
            question,
            param=QueryParam(mode=mode),
        )

        # 计算响应时间
        response_time = time.time() - start_time

        return {
            "answer": answer,
            "mode": mode,
            "question": question,
            "response_time": round(response_time, 2),
        }

    def query(self, question, mode="mix"):
        """
        同步查询方法（内部调用异步方法）

        参数:
            question (str): 查询问题
            mode (str): 检索模式，可选 "local" / "global" / "mix"

        返回:
            dict: 包含回答和元信息的结果字典
        """
        return asyncio.run(self.aquery(question, mode))


async def main():
    """测试函数：用三种模式查询同一个问题"""
    print("正在初始化检索器...")
    retriever = LightRAGRetriever()
    await retriever.ensure_initialized()
    print("检索器初始化成功！\n")

    question = "What is the Transformer architecture?"

    for mode in VALID_MODES:
        print(f"【{mode.upper()}模式】查询: {question}")
        result = await retriever.aquery(question, mode=mode)
        print(f"  回答: {result['answer'][:150]}...")
        print(f"  耗时: {result['response_time']}秒")
        print("-" * 50)


if __name__ == "__main__":
    asyncio.run(main())