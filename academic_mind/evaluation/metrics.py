"""
基础评估指标

提供规则化的评估指标计算：
- keyword_recall: 关键词命中率
- relevance: 相关性（基于规则）
- faithfulness: 忠实度（词重叠/多维度估算）
"""

import re


def compute_keyword_recall(answer: str, expected_keywords: list) -> float:
    """计算关键词命中率"""
    if not expected_keywords:
        return 0.0
    answer_lower = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
    return hits / len(expected_keywords)


def compute_relevance(question: str, answer: str) -> float:
    """基于规则的相关性评估"""
    if not answer or len(answer.strip()) < 10:
        return 0.0

    score = 0.5
    if len(answer.strip()) > 50:
        score += 0.2

    refusal = [
        "i don't have enough information",
        "i cannot answer", "i don't know",
        "no information", "无法回答", "不知道",
    ]
    if not any(p in answer.lower() for p in refusal):
        score += 0.3

    return min(score, 1.0)


def compute_faithfulness_with_context(answer: str, context: str) -> float:
    """有上下文时的忠实度（用于 NaiveRAG）"""
    if not answer or not context:
        return 0.5
    answer_words = set(re.findall(r"\b[a-zA-Z]{4,}\b", answer.lower()))
    context_words = set(re.findall(r"\b[a-zA-Z]{4,}\b", context.lower()))
    if not answer_words:
        return 0.5
    return len(answer_words & context_words) / len(answer_words)


def compute_faithfulness_heuristic(
    answer: str, question: str, expected_keywords: list
) -> float:
    """
    无上下文时的忠实度估算（用于 LightRAG）

    三个维度：
    1. 关键词覆盖率 (40%)
    2. 回答长度合理性 (30%)
    3. 技术细节丰富度 (30%)
    """
    if not answer or len(answer.strip()) < 10:
        return 0.0

    score = 0.0

    # 维度1: 关键词覆盖率
    if expected_keywords:
        score += compute_keyword_recall(answer, expected_keywords) * 0.4
    else:
        score += 0.2

    # 维度2: 长度合理性
    ans_len = len(answer.strip())
    if ans_len >= 200:
        score += 0.3
    elif ans_len >= 100:
        score += 0.2
    elif ans_len >= 50:
        score += 0.1

    # 维度3: 技术细节
    tech_patterns = [
        r"\d+\.?\d*%",
        r"\b(equation|formula|theorem|algorithm|layer|dimension)\b",
        r"\b[A-Z]{2,}\b",
    ]
    detail_hits = sum(
        1 for p in tech_patterns if re.search(p, answer, re.IGNORECASE)
    )
    score += min(detail_hits / 2, 1.0) * 0.3

    return round(min(score, 1.0), 4)
