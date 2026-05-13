"""
LightRAG 知识图谱检索器

封装 LightRAG 三种检索模式：Local / Global / Mix
"""

import asyncio
import time
from lightrag import LightRAG, QueryParam
from lightrag.llm.ollama import ollama_model_complete, ollama_embed
from lightrag.utils import EmbeddingFunc
from academic_mind.config import config

VALID_MODES = ["local", "global", "mix"]


class LightRAGRetriever:
    """
    LightRAG 检索器

    用法:
        retriever = LightRAGRetriever()
        await retriever.ensure_initialized()
        result = await retriever.aquery("What is BERT?", mode="local")
    """

    def __init__(self):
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
        """确保存储已初始化（首次调用时执行）"""
        if not self._initialized:
            await self.rag.initialize_storages()
            self._initialized = True

    async def aquery(self, question: str, mode: str = "mix") -> dict:
        """
        异步查询

        参数:
            question: 查询问题
            mode: 检索模式 (local/global/mix)
        返回:
            dict: {answer, mode, question, response_time}
        """
        if mode not in VALID_MODES:
            raise ValueError(f"非法模式 '{mode}'，可选: {VALID_MODES}")

        await self.ensure_initialized()

        start = time.time()
        answer = await self.rag.aquery(question, param=QueryParam(mode=mode))
        elapsed = time.time() - start

        return {
            "answer": answer,
            "mode": mode,
            "question": question,
            "response_time": round(elapsed, 2),
        }

    def query(self, question: str, mode: str = "mix") -> dict:
        """同步查询（内部调用异步）"""
        return asyncio.run(self.aquery(question, mode))
