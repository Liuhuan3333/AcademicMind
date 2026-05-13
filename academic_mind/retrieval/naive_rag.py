"""
NaiveRAG 向量检索器（基线）

纯向量检索，无知识图谱，作为 LightRAG 的对比基准。
"""

import asyncio
import os
import time
import numpy as np
import ollama
from academic_mind.config import config


class NaiveRAGRetriever:
    """
    NaiveRAG 检索器（基线）

    用法:
        retriever = NaiveRAGRetriever()
        await retriever.build_index()
        result = await retriever.aquery("What is BERT?")
    """

    def __init__(self):
        self.chunks = []
        self.embeddings = None
        self._initialized = False

    def _split_text(self, text: str, source_file: str = "") -> list:
        """滑动窗口分块"""
        chunks = []
        start = 0
        text_len = len(text)
        chunk_size = config.naive_rag.chunk_size
        chunk_overlap = config.naive_rag.chunk_overlap

        while start < text_len:
            end = start + chunk_size
            chunks.append({
                "text": text[start:end],
                "source": source_file,
                "chunk_id": len(chunks),
            })
            start += chunk_size - chunk_overlap

        return chunks

    async def build_index(self):
        """构建向量索引"""
        if self._initialized:
            print("索引已构建，跳过")
            return

        print("读取文档...")
        all_chunks = []
        txt_files = sorted(
            f for f in os.listdir(config.processed_dir) if f.endswith(".txt")
        )

        for txt_file in txt_files:
            path = os.path.join(config.processed_dir, txt_file)
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            chunks = self._split_text(text, source_file=txt_file)
            all_chunks.extend(chunks)
            print(f"  {txt_file}: {len(chunks)} 块")

        self.chunks = all_chunks
        print(f"共 {len(self.chunks)} 块")

        # 批量向量化
        print("向量化中...")
        batch_size = config.naive_rag.embedding_batch_size
        all_embeddings = []
        client = ollama.AsyncClient()

        for i in range(0, len(self.chunks), batch_size):
            batch = self.chunks[i:i + batch_size]
            texts = [c["text"] for c in batch]
            resp = await client.embed(model=config.embedding_model, input=texts)
            all_embeddings.append(np.array(resp["embeddings"]))
            done = min(i + batch_size, len(self.chunks))
            print(f"  已向量化 {done}/{len(self.chunks)}")

        self.embeddings = np.vstack(all_embeddings)
        print(f"完成！向量矩阵: {self.embeddings.shape}")
        self._initialized = True

    def _cosine_similarity(self, query_emb, chunk_embs):
        """余弦相似度"""
        dot = np.dot(chunk_embs, query_emb)
        norm_q = np.linalg.norm(query_emb)
        norm_c = np.linalg.norm(chunk_embs, axis=1)
        return dot / (norm_c * norm_q + 1e-8)

    async def aquery(self, question: str) -> dict:
        """异步查询"""
        if not self._initialized:
            raise RuntimeError("请先调用 build_index()")

        start = time.time()
        client = ollama.AsyncClient()

        # 问题向量化
        resp = await client.embed(model=config.embedding_model, input=[question])
        query_emb = np.array(resp["embeddings"][0])

        # 检索 Top-K
        similarities = self._cosine_similarity(query_emb, self.embeddings)
        top_k = config.naive_rag.top_k
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        retrieved = []
        for idx in top_indices:
            retrieved.append({
                "text": self.chunks[idx]["text"],
                "source": self.chunks[idx]["source"],
                "score": float(similarities[idx]),
            })

        # 构造上下文
        context = "\n\n---\n\n".join(c["text"] for c in retrieved)
        prompt = (
            "Based on the following context, answer the question. "
            "If you cannot find the answer, say so.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\nAnswer:"
        )

        # LLM 生成
        resp = await client.chat(
            model=config.llm_model,
            messages=[{"role": "user", "content": prompt}],
        )
        answer = resp["message"]["content"]
        elapsed = time.time() - start

        return {
            "answer": answer,
            "mode": "naive",
            "question": question,
            "response_time": round(elapsed, 2),
            "retrieved_chunks": retrieved,
        }
