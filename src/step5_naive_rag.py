"""
NaiveRAG基线 - v2
功能：实现纯向量检索的RAG（无知识图谱），作为LightRAG的对比基准

v2 改进：配置驱动，所有参数从 config.yaml 读取
"""

import asyncio
import os
import time
import numpy as np
import ollama
from src.config import config


class NaiveRAGRetriever:
    """
    NaiveRAG检索器

    最简单的RAG实现：纯向量检索，没有知识图谱
    用法和LightRAGRetriever一致，方便评估代码统一调用

    用法:
        retriever = NaiveRAGRetriever()
        await retriever.build_index()
        result = await retriever.aquery("What is BERT?")
    """

    def __init__(self):
        self.chunks = []           # 存储所有文本块
        self.embeddings = None     # 存储所有文本块的向量（numpy矩阵）
        self._initialized = False  # 标记索引是否已构建

    def _split_text(self, text, source_file=""):
        """
        将文本按固定字符数切分成块
        采用滑动窗口方式，相邻块之间有重叠
        """
        chunks = []
        start = 0
        text_length = len(text)
        chunk_size = config.naive_rag.chunk_size
        chunk_overlap = config.naive_rag.chunk_overlap

        while start < text_length:
            end = start + chunk_size
            chunk_text = text[start:end]

            chunks.append({
                "text": chunk_text,
                "source": source_file,
                "chunk_id": len(chunks),
            })
            start += chunk_size - chunk_overlap

        return chunks

    async def build_index(self):
        """
        构建索引：读取所有文档 → 分块 → 向量化

        这个过程只在首次使用时执行一次
        后续查询直接使用已有的向量矩阵
        """
        if self._initialized:
            print("索引已构建，跳过")
            return

        # 第1步：读取所有处理后的文本文件
        print("正在读取文档...")
        all_chunks = []
        txt_files = sorted(
            [f for f in os.listdir(config.processed_dir) if f.endswith(".txt")]
        )

        for txt_file in txt_files:
            file_path = os.path.join(config.processed_dir, txt_file)
            with open(file_path, "r", encoding="utf-8") as file:
                text = file.read()
            chunks = self._split_text(text, source_file=txt_file)
            all_chunks.extend(chunks)
            print(f"  {txt_file}: {len(chunks)} 个块")

        self.chunks = all_chunks
        print(f"总共 {len(self.chunks)} 个文本块")

        # 第2步：批量向量化
        print("正在向量化文本块（这需要几分钟）...")
        batch_size = config.naive_rag.embedding_batch_size
        all_embeddings = []
        client = ollama.AsyncClient()

        for i in range(0, len(self.chunks), batch_size):
            batch = self.chunks[i : i + batch_size]
            texts = [chunk["text"] for chunk in batch]

            response = await client.embed(model=config.embedding_model, input=texts)
            all_embeddings.append(np.array(response["embeddings"]))

            done_count = min(i + batch_size, len(self.chunks))
            print(f"  已向量化 {done_count}/{len(self.chunks)} 个块")

        # 把所有批次的结果拼成一个大矩阵
        # 形状：(块数, 向量维度) 例如 (150, 1024)
        self.embeddings = np.vstack(all_embeddings)
        print(f"向量化完成！向量矩阵形状: {self.embeddings.shape}")

        self._initialized = True

    def _cosine_similarity(self, query_embedding, chunk_embeddings):
        """
        计算余弦相似度

        余弦相似度衡量两个向量的方向是否一致，值域 [-1, 1]
        值越大 → 方向越一致 → 语义越相似

        公式：cos(A, B) = (A·B) / (|A| × |B|)

        参数:
            query_embedding (np.ndarray): 查询向量，形状 (dim,)
            chunk_embeddings (np.ndarray): 所有文本块向量，形状 (n, dim)
        返回:
            np.ndarray: 相似度分数，形状 (n,)
        """
        # 点积：每个块向量和查询向量的内积
        dot_product = np.dot(chunk_embeddings, query_embedding)
        # 查询向量的模长
        norm_query = np.linalg.norm(query_embedding)
        # 所有块向量的模长
        norm_chunks = np.linalg.norm(chunk_embeddings, axis=1)
        # 余弦相似度（加1e-8防止除以0）
        similarity = dot_product / (norm_chunks * norm_query + 1e-8)
        return similarity

    async def aquery(self, question):
        """
        异步查询方法

        完整流程：
        1. 把问题变成向量
        2. 在所有文本块中找最相似的Top-K个
        3. 把检索到的块拼成上下文
        4. 让LLM基于上下文生成回答

        参数:
            question (str): 查询问题
        返回:
            dict: 包含回答和元信息的结果字典
        """
        if not self._initialized:
            raise RuntimeError("请先调用 build_index() 构建索引")

        start_time = time.time()
        client = ollama.AsyncClient()

        # 第1步：把问题变成向量
        query_response = await client.embed(
            model=config.embedding_model, input=[question]
        )
        query_embedding = np.array(query_response["embeddings"][0])

        # 第2步：计算余弦相似度
        similarities = self._cosine_similarity(query_embedding, self.embeddings)

        # 第3步：取Top-K
        top_k = config.naive_rag.top_k
        top_k_indices = np.argsort(similarities)[-top_k:][::-1]

        retrieved_chunks = []
        for idx in top_k_indices:
            retrieved_chunks.append({
                "text": self.chunks[idx]["text"],
                "source": self.chunks[idx]["source"],
                "score": float(similarities[idx]),
            })

        # 第4步：把检索到的块拼成上下文
        context = "\n\n---\n\n".join(
            [chunk["text"] for chunk in retrieved_chunks]
        )

        # 第5步：构造提示词，让LLM基于上下文回答
        prompt = (
            "Based on the following context, answer the question. "
            "If you cannot find the answer in the context, "
            "say \"I don't have enough information to answer this question.\"\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )

        # 第6步：调用LLM生成回答
        response = await client.chat(
            model=config.llm_model,
            messages=[{"role": "user", "content": prompt}],
        )
        answer = response["message"]["content"]

        response_time = time.time() - start_time

        return {
            "answer": answer,
            "mode": "naive",
            "question": question,
            "response_time": round(response_time, 2),
            "retrieved_chunks": retrieved_chunks,
        }


async def main():
    """测试函数"""
    print("=" * 50)
    print("NaiveRAG基线测试")
    print("=" * 50)

    retriever = NaiveRAGRetriever()

    # 构建索引
    await retriever.build_index()

    # 测试3个问题（和LightRAG用同样的问题，方便对比）
    test_questions = [
        "What is the Transformer architecture?",
        "What is masked language modeling?",
        "What is the relationship between ReAct and Chain-of-Thought?",
    ]

    for question in test_questions:
        print(f"\n查询: {question}")
        result = await retriever.aquery(question)
        print(f"回答: {result['answer'][:200]}...")
        print(f"耗时: {result['response_time']}秒")
        print("-" * 50)


if __name__ == "__main__":
    asyncio.run(main())