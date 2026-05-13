"""
LLM-as-Judge 评估模块

使用 LLM 对 RAG 回答进行多维度评分，比规则化指标更有说服力。

评分维度：
- Faithfulness (忠实度): 回答是否忠于检索内容，没有幻觉
- Relevance (相关性): 回答是否与问题直接相关
- Completeness (完整性): 回答是否覆盖了问题的所有方面

用法:
    judge = LLMJudge()
    scores = await judge.evaluate(question, answer, context=None)
"""

import asyncio
import ollama
from academic_mind.config import config


# LLM-as-Judge 的评分提示词模板
JUDGE_PROMPT = """You are an expert evaluator for a RAG (Retrieval-Augmented Generation) system.
Your task is to evaluate the quality of an answer generated for a given question.

## Evaluation Criteria

Please score the answer on the following three dimensions (each 1-5):

1. **Faithfulness (忠实度)** - Does the answer ONLY contain information supported by the context?
   - 5: All claims are directly supported by the context
   - 3: Some claims are unsupported or hallucinated
   - 1: Most claims are hallucinated or contradict the context

2. **Relevance (相关性)** - Does the answer directly address the question?
   - 5: Perfectly addresses all aspects of the question
   - 3: Partially relevant but misses key aspects or includes off-topic content
   - 1: Completely irrelevant or evasive

3. **Completeness (完整性)** - Does the answer cover all important aspects of the question?
   - 5: Comprehensive, covers all key points
   - 3: Covers some points but misses important ones
   - 1: Very incomplete, barely scratches the surface

## Input

Question:
{question}

Context (retrieved documents):
{context}

Answer:
{answer}

## Output Format

Respond with ONLY a JSON object, no other text:
```json
{{
  "faithfulness": <1-5 integer>,
  "relevance": <1-5 integer>,
  "completeness": <1-5 integer>,
  "brief_reason": "<one sentence explaining the scores>"
}}
```"""

# 无上下文时的简化提示词（用于 LightRAG，它不直接返回检索块）
JUDGE_PROMPT_NO_CONTEXT = """You are an expert evaluator for a Knowledge Graph-enhanced QA system.
Your task is to evaluate the quality of an answer generated for a given question.

## Evaluation Criteria

Please score the answer on the following three dimensions (each 1-5):

1. **Faithfulness (忠实度)** - Is the answer factually grounded, with specific details?
   - 5: Rich specific details (numbers, names, dates) suggesting strong grounding
   - 3: Some specific details but mostly generic statements
   - 1: Vague, generic, or clearly made-up content

2. **Relevance (相关性)** - Does the answer directly address the question?
   - 5: Perfectly addresses all aspects of the question
   - 3: Partially relevant but misses key aspects
   - 1: Completely irrelevant or evasive

3. **Completeness (完整性)** - Does the answer cover all important aspects?
   - 5: Comprehensive, covers all key points
   - 3: Covers some points but misses important ones
   - 1: Very incomplete

## Input

Question:
{question}

Answer:
{answer}

## Output Format

Respond with ONLY a JSON object, no other text:
```json
{{
  "faithfulness": <1-5 integer>,
  "relevance": <1-5 integer>,
  "completeness": <1-5 integer>,
  "brief_reason": "<one sentence explaining the scores>"
}}
```"""


class LLMJudge:
    """
    LLM-as-Judge 评估器

    使用独立的 LLM 调用对 RAG 回答进行多维度评分。
    共享环境建议用 7B 模型做 Judge，避免额外 GPU 负载。
    """

    def __init__(self, model: str = None):
        self.model = model or config.evaluation.llm_judge_model

    async def _call_llm(self, prompt: str) -> str:
        """调用 LLM 并返回响应文本"""
        client = ollama.AsyncClient()
        resp = await client.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.1},  # 低温度保证评分稳定
        )
        return resp["message"]["content"]

    @staticmethod
    def _parse_scores(response: str) -> dict:
        """从 LLM 响应中解析 JSON 评分"""
        import json
        import re

        # 尝试提取 JSON 块
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            # 尝试直接匹配花括号
            json_match = re.search(r'\{.*"faithfulness".*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
            else:
                return {
                    "faithfulness": 3, "relevance": 3, "completeness": 3,
                    "brief_reason": "Failed to parse LLM judge response",
                    "raw_response": response[:500],
                }

        try:
            data = json.loads(json_str)
            return {
                "faithfulness": int(data.get("faithfulness", 3)),
                "relevance": int(data.get("relevance", 3)),
                "completeness": int(data.get("completeness", 3)),
                "brief_reason": data.get("brief_reason", ""),
            }
        except (json.JSONDecodeError, ValueError):
            return {
                "faithfulness": 3, "relevance": 3, "completeness": 3,
                "brief_reason": "JSON parse error",
                "raw_response": response[:500],
            }

    async def evaluate(
        self,
        question: str,
        answer: str,
        context: str = None,
    ) -> dict:
        """
        使用 LLM 评估单个回答

        参数:
            question: 原始问题
            answer: 模型回答
            context: 检索上下文（NaiveRAG 可提供，LightRAG 为 None）
        返回:
            dict: {faithfulness, relevance, completeness, brief_reason, raw_scores}
        """
        if context:
            prompt = JUDGE_PROMPT.format(
                question=question, context=context[:4000], answer=answer[:2000]
            )
        else:
            prompt = JUDGE_PROMPT_NO_CONTEXT.format(
                question=question, answer=answer[:2000]
            )

        try:
            response = await self._call_llm(prompt)
        except Exception as e:
            return {
                "faithfulness": 3, "relevance": 3, "completeness": 3,
                "brief_reason": f"LLM call failed: {e}",
            }

        scores = self._parse_scores(response)
        # 归一化到 0-1
        scores["faithfulness_norm"] = scores["faithfulness"] / 5.0
        scores["relevance_norm"] = scores["relevance"] / 5.0
        scores["completeness_norm"] = scores["completeness"] / 5.0
        # 综合分
        scores["overall"] = round(
            (scores["faithfulness_norm"] + scores["relevance_norm"] + scores["completeness_norm"]) / 3, 4
        )
        return scores

    def evaluate_sync(self, question: str, answer: str, context: str = None) -> dict:
        """同步版本"""
        return asyncio.run(self.evaluate(question, answer, context))
