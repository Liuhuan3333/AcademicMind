"""
RAGAS 评估集成模块

集成 RAGAS (Retrieval Augmented Generation Assessment) 框架，
提供业界标准的 RAG 评估指标。

RAGAS 指标说明:
- Faithfulness: 回答是否忠于上下文（无幻觉）
- Answer Relevancy: 回答与问题的相关程度
- Context Precision: 检索到的文档是否精准（需要上下文）
- Context Recall: 是否检索到了所有相关文档（需要参考答案）

注意:
- RAGAS 需要额外安装: pip install ragas
- 评估需要调用 LLM，共享环境建议用 7B 模型
- LightRAG 不返回原始 chunks，因此 Context 相关指标仅限 NaiveRAG

用法:
    from academic_mind.evaluation.ragas_eval import RAGASEvaluator
    evaluator = RAGASEvaluator()
    scores = await evaluator.evaluate(question, answer, contexts)
"""

import asyncio
from dataclasses import dataclass, field
from typing import Optional

from academic_mind.config import config


@dataclass
class RAGASScores:
    """RAGAS 评估分数"""
    faithfulness: float = 0.0       # 忠实度 (0-1)
    answer_relevancy: float = 0.0   # 回答相关性 (0-1)
    context_precision: float = 0.0  # 上下文精确度 (0-1)
    context_recall: float = 0.0     # 上下文召回率 (0-1)
    overall: float = 0.0            # 综合分
    errors: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "faithfulness": round(self.faithfulness, 4),
            "answer_relevancy": round(self.answer_relevancy, 4),
            "context_precision": round(self.context_precision, 4),
            "context_recall": round(self.context_recall, 4),
            "overall": round(self.overall, 4),
        }


class RAGASEvaluator:
    """
    RAGAS 评估器

    对 RAG 回答进行标准化评估，支持有/无上下文两种模式。
    """

    def __init__(self, model: str = None):
        """
        初始化 RAGAS 评估器

        参数:
            model: 用于评估的 LLM 模型名（默认用 config 中的 judge 模型）
        """
        self.model = model or config.evaluation.llm_judge_model
        self._available = False
        self._check_availability()

    def _check_availability(self):
        """检查 RAGAS 是否已安装"""
        try:
            import ragas  # noqa: F401
            self._available = True
        except ImportError:
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    async def evaluate(
        self,
        question: str,
        answer: str,
        contexts: list = None,
        ground_truth: str = None,
    ) -> RAGASScores:
        """
        使用 RAGAS 评估单个回答

        参数:
            question:     用户问题
            answer:       RAG 生成的回答
            contexts:     检索到的上下文列表（NaiveRAG 可提供）
            ground_truth: 参考答案（可选，用于 Context Recall）
        返回:
            RAGASScores: 评估分数
        """
        if not self._available:
            return RAGASScores(
                errors=["RAGAS 未安装，请运行: pip install ragas"]
            )

        scores = RAGASScores()

        try:
            from ragas import evaluate as ragas_evaluate
            from ragas.metrics import (
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            )
            from ragas.llms import LangchainLLMWrapper
            from langchain_ollama import OllamaLLM
            from ragas.embeddings import LangchainEmbeddingsWrapper
            from langchain_ollama import OllamaEmbeddings
            from datasets import Dataset

            # 配置 LLM
            eval_llm = LangchainLLMWrapper(OllamaLLM(
                model=self.model,
                temperature=0.1,
            ))
            eval_embeddings = LangchainEmbeddingsWrapper(OllamaEmbeddings(
                model=config.embedding_model,
            ))

            # 构建评估数据集
            dataset_dict = {
                "question": [question],
                "answer": [answer],
            }

            # 选择指标
            metrics = []

            # Faithfulness + Answer Relevancy 总是可用
            metrics.append(faithfulness)
            metrics.append(answer_relevancy)

            # Context 相关指标需要上下文
            if contexts:
                dataset_dict["contexts"] = [contexts]
                metrics.append(context_precision)
                if ground_truth:
                    dataset_dict["ground_truth"] = [ground_truth]
                    metrics.append(context_recall)

            dataset = Dataset.from_dict(dataset_dict)

            # 运行评估
            result = ragas_evaluate(
                dataset=dataset,
                metrics=metrics,
                llm=eval_llm,
                embeddings=eval_embeddings,
            )

            # 提取分数
            result_dict = result.to_pandas().to_dict("records")[0]
            scores.faithfulness = float(result_dict.get("faithfulness", 0) or 0)
            scores.answer_relevancy = float(result_dict.get("answer_relevancy", 0) or 0)
            scores.context_precision = float(result_dict.get("context_precision", 0) or 0)
            scores.context_recall = float(result_dict.get("context_recall", 0) or 0)

            # 计算综合分
            valid_scores = [s for s in [
                scores.faithfulness, scores.answer_relevancy,
                scores.context_precision, scores.context_recall,
            ] if s > 0]
            if valid_scores:
                scores.overall = sum(valid_scores) / len(valid_scores)

        except Exception as e:
            scores.errors.append(f"RAGAS 评估失败: {str(e)[:200]}")

        return scores

    def evaluate_sync(
        self,
        question: str,
        answer: str,
        contexts: list = None,
        ground_truth: str = None,
    ) -> RAGASScores:
        """同步版本"""
        return asyncio.run(self.evaluate(question, answer, contexts, ground_truth))


# ── 便捷函数 ──────────────────────────────────────────────────

def check_ragas_installed() -> bool:
    """检查 RAGAS 是否可用"""
    try:
        import ragas  # noqa: F401
        return True
    except ImportError:
        return False


def get_install_hint() -> str:
    """获取 RAGAS 安装提示"""
    return (
        "RAGAS 需要额外安装:\n"
        "  pip install ragas langchain-ollama datasets\n"
        "注意: RAGAS 会额外调用 LLM 进行评估，共享环境谨慎使用"
    )
