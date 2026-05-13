"""
评估体系
功能：对NaiveRAG和LightRAG进行系统性评估，量化对比两者效果

评估指标：
- Faithfulness（忠实度）：回答是否忠于检索内容，没有瞎编
- Relevance（相关性）：回答是否与问题相关，没有答偏
- Recall@K（召回率）：检索是否找到了相关信息
- Response Time（响应时间）：查询耗时

修复内容：
- 修复LightRAG忠实度固定为0.5的bug
- 改用基于回答自洽性的忠实度估算方法
"""

import asyncio
import json
import os
import time
import re
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from src.step4_retriever import LightRAGRetriever
from src.step5_naive_rag import NaiveRAGRetriever
from src.config import config

QUESTIONS_FILE  = config.paths.questions_file
RESULTS_DIR     = config.paths.results_dir
LIGHT_RAG_MODES = [m for m in config.evaluation.modes if m != "naive"]


def compute_keyword_recall(answer, expected_keywords):
    """
    计算关键词命中率（Recall@K的简化版）

    参数:
        answer (str): 模型的回答
        expected_keywords (list[str]): 期望出现的关键词列表
    返回:
        float: 命中率（0到1之间）
    """
    if not expected_keywords:
        return 0.0

    answer_lower = answer.lower()
    hit_count = sum(
        1 for kw in expected_keywords
        if kw.lower() in answer_lower
    )
    return hit_count / len(expected_keywords)


def compute_relevance(question, answer):
    """
    简化版相关性评估

    规则：
    - 回答不为空 → 基础分0.5
    - 回答长度 > 50字符 → +0.2
    - 回答不包含拒答表述 → +0.3

    参数:
        question (str): 问题
        answer (str): 回答
    返回:
        float: 相关性分数（0到1之间）
    """
    if not answer or len(answer.strip()) < 10:
        return 0.0

    score = 0.5

    if len(answer.strip()) > 50:
        score += 0.2

    refusal_patterns = [
        "i don't have enough information",
        "i cannot answer",
        "i don't know",
        "no information",
        "无法回答", "不知道",
    ]
    if not any(p in answer.lower() for p in refusal_patterns):
        score += 0.3

    return min(score, 1.0)


def compute_faithfulness_with_context(answer, context):
    """
    有上下文时的忠实度计算（用于NaiveRAG）。
    计算回答中的词有多少在上下文中也出现了。

    参数:
        answer (str):  回答
        context (str): 检索到的上下文文本
    返回:
        float: 忠实度分数（0到1之间）
    """
    if not answer or not context:
        return 0.5

    answer_words = set(re.findall(r"\b[a-zA-Z]{4,}\b", answer.lower()))
    context_words = set(re.findall(r"\b[a-zA-Z]{4,}\b", context.lower()))

    if not answer_words:
        return 0.5

    overlap = answer_words & context_words
    return len(overlap) / len(answer_words)


def compute_faithfulness_without_context(answer, question, expected_keywords):
    """
    无上下文时的忠实度估算（用于LightRAG）。

    LightRAG不直接返回检索的原始chunks，无法做词重叠计算。
    改用以下三个维度综合估算：

    维度1：回答包含期望关键词的比例（说明内容来自文档而非瞎编）
    维度2：回答长度是否合理（太短说明没有实质内容）
    维度3：回答是否包含具体的技术细节（数字、公式、专有名词）

    参数:
        answer (str):              回答
        question (str):            问题
        expected_keywords (list):  期望关键词
    返回:
        float: 忠实度估算分数（0到1之间）
    """
    if not answer or len(answer.strip()) < 10:
        return 0.0

    score = 0.0

    # ── 维度1：关键词覆盖率（权重40%）────────────────────────
    # 回答中包含的期望关键词越多，说明内容越来自文档
    if expected_keywords:
        keyword_coverage = compute_keyword_recall(answer, expected_keywords)
        score += keyword_coverage * 0.4
    else:
        score += 0.2   # 没有关键词时给基础分

    # ── 维度2：回答长度合理性（权重30%）──────────────────────
    # 太短（<50字）说明内容不足，太长不扣分
    answer_len = len(answer.strip())
    if answer_len >= 200:
        score += 0.3   # 内容充实
    elif answer_len >= 100:
        score += 0.2   # 内容一般
    elif answer_len >= 50:
        score += 0.1   # 内容较少
    else:
        score += 0.0   # 内容不足

    # ── 维度3：技术细节丰富度（权重30%）──────────────────────
    # 包含数字、百分比、专有名词等技术细节，说明回答有实质依据
    technical_patterns = [
        r"\d+\.?\d*%",                   # 百分比，如98.2%
        r"\d+\.?\d*\s*(billion|million|thousand|k\b)",  # 大数字
        r"\b(equation|formula|theorem|algorithm|layer|dimension)\b",
        r"\b(table|figure|section|appendix)\s+\d+",     # 文献引用
        r"\b[A-Z]{2,}\b",               # 大写缩写，如BERT、GPT、RNN
    ]
    detail_hits = sum(
        1 for pattern in technical_patterns
        if re.search(pattern, answer, re.IGNORECASE)
    )
    # 命中2个以上技术特征就给满分
    score += min(detail_hits / 2, 1.0) * 0.3

    return round(min(score, 1.0), 4)


async def evaluate_single(retriever, question_data, mode="naive"):
    """
    评估单个问题

    参数:
        retriever:          检索器实例
        question_data (dict): 问题数据
        mode (str):         检索模式
    返回:
        dict: 评估结果
    """
    question          = question_data["question"]
    expected_keywords = question_data.get("expected_keywords", [])

    # 执行查询
    if mode == "naive":
        result  = await retriever.aquery(question)
        context = "\n".join(
            chunk["text"]
            for chunk in result.get("retrieved_chunks", [])
        )
        # NaiveRAG有原始chunks，用词重叠方法
        faithfulness = compute_faithfulness_with_context(result["answer"], context)

    else:
        result = await retriever.aquery(question, mode=mode)
        # LightRAG无原始chunks，用多维度估算方法
        # ↑ 这里是修复的关键，不再写死0.5
        faithfulness = compute_faithfulness_without_context(
            result["answer"], question, expected_keywords
        )

    answer        = result["answer"]
    response_time = result["response_time"]

    keyword_recall = compute_keyword_recall(answer, expected_keywords)
    relevance      = compute_relevance(question, answer)

    return {
        "question_id":    question_data["id"],
        "question":       question,
        "category":       question_data["category"],
        "mode":           mode,
        "answer":         answer,
        "keyword_recall": round(keyword_recall, 4),
        "relevance":      round(relevance, 2),
        "faithfulness":   round(faithfulness, 4),
        "response_time":  response_time,
    }


async def run_full_evaluation():
    """
    运行完整评估流程
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("正在加载测试问题...")
    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        questions = json.load(f)
    print(f"共 {len(questions)} 个问题")

    print("\n正在初始化检索器...")
    naive_retriever = NaiveRAGRetriever()
    await naive_retriever.build_index()
    print("NaiveRAG 索引构建完成")

    lightrag_retriever = LightRAGRetriever()
    await lightrag_retriever.ensure_initialized()
    print("LightRAG 初始化完成")

    all_results   = []
    total_queries = len(questions) * (1 + len(LIGHT_RAG_MODES))
    current_query = 0

    for question_data in questions:
        q_id   = question_data["id"]
        q_text = question_data["question"]
        print(f"\n[{q_id}/30] {q_text[:60]}...")

        # NaiveRAG
        current_query += 1
        print(f"  ({current_query}/{total_queries}) NaiveRAG 查询中...")
        try:
            result = await evaluate_single(naive_retriever, question_data, mode="naive")
            all_results.append(result)
        except Exception as e:
            print(f"  ❌ NaiveRAG查询失败: {e}")

        # LightRAG 三种模式
        for mode in LIGHT_RAG_MODES:
            current_query += 1
            print(f"  ({current_query}/{total_queries}) LightRAG [{mode}] 查询中...")
            try:
                result = await evaluate_single(lightrag_retriever, question_data, mode=mode)
                all_results.append(result)
            except Exception as e:
                print(f"  ❌ LightRAG [{mode}] 查询失败: {e}")

    # 保存原始结果
    results_path = os.path.join(RESULTS_DIR, "raw_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n原始结果已保存到: {results_path}")

    generate_summary(all_results)


def generate_summary(results):
    """
    生成汇总表格和对比图表
    """
    df = pd.DataFrame(results)

    print("\n" + "=" * 70)
    print("评估结果汇总")
    print("=" * 70)

    summary = df.groupby("mode").agg({
        "keyword_recall": "mean",
        "relevance":      "mean",
        "faithfulness":   "mean",
        "response_time":  "mean",
    }).round(4)

    summary.columns = ["关键词召回率", "相关性", "忠实度", "响应时间(秒)"]
    print(summary.to_string())

    print("\n" + "=" * 70)
    print("按问题类别分解")
    print("=" * 70)

    category_map = {
        "factual":       "Factual",
        "relational":    "Relational",
        "comprehensive": "Comprehensive",
    }
    for cat_key, cat_name in category_map.items():
        cat_df = df[df["category"] == cat_key]
        cat_summary = cat_df.groupby("mode").agg({
            "keyword_recall": "mean",
            "relevance":      "mean",
            "faithfulness":   "mean",
            "response_time":  "mean",
        }).round(4)
        cat_summary.columns = ["Keyword Recall", "Relevance", "Faithfulness", "Response Time(s)"]
        print(f"\n[{cat_name}]")
        print(cat_summary.to_string())

    summary_path = os.path.join(RESULTS_DIR, "summary.csv")
    summary.to_csv(summary_path, encoding="utf-8-sig")
    print(f"\n汇总表已保存到: {summary_path}")

    plot_comparison_charts(df)


def plot_comparison_charts(df):
    """
    生成对比图表（2x2布局）
    """
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        "AcademicMind: NaiveRAG vs LightRAG 对比评估",
        fontsize=18, fontweight="bold", y=1.02
    )

    metrics = [
        ("keyword_recall", "Keyword Recall", axes[0, 0]),
        ("relevance",      "Relevance",      axes[0, 1]),
        ("faithfulness",   "Faithfulness",   axes[1, 0]),
        ("response_time",  "Response Time(s)", axes[1, 1]),
    ]

    categories      = ["factual", "relational", "comprehensive"]
    category_labels = ["Factual", "Relational", "Comprehensive"]
    modes           = ["naive", "local", "global", "mix"]
    mode_labels     = ["NaiveRAG", "LightRAG-Local", "LightRAG-Global", "LightRAG-Mix"]
    colors          = ["#95a5a6", "#3498db", "#e74c3c", "#2ecc71"]

    for metric_name, metric_title, ax in metrics:
        data = []
        for mode in modes:
            mode_values = [
                df.loc[
                    (df["mode"] == mode) & (df["category"] == cat),
                    metric_name
                ].mean()
                for cat in categories
            ]
            data.append(mode_values)

        x     = np.arange(len(categories))
        width = 0.18

        for i, (mode_data, label, color) in enumerate(
            zip(data, mode_labels, colors)
        ):
            bars = ax.bar(
                x + i * width, mode_data, width,
                label=label, color=color, alpha=0.85,
            )
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0, h,
                        f"{h:.2f}",
                        ha="center", va="bottom", fontsize=7,
                    )

        ax.set_title(metric_title, fontsize=13, fontweight="bold")
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(category_labels)
        ax.legend(fontsize=8, loc="upper right")
        ax.set_ylim(bottom=0)

    plt.tight_layout()

    chart_path = os.path.join(RESULTS_DIR, "comparison_charts.png")
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"对比图表已保存到: {chart_path}")


async def main():
    print("=" * 70)
    print("AcademicMind 评估系统")
    print("=" * 70)
    await run_full_evaluation()
    print("\n评估完成！")


if __name__ == "__main__":
    asyncio.run(main())