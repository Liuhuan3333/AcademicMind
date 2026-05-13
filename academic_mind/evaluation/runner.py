"""
评估运行器

完整评估流程：加载问题 → 多模式查询 → 规则指标 + LLM-as-Judge → 汇总图表
"""

import asyncio
import json
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from academic_mind.retrieval.lightrag_retriever import LightRAGRetriever
from academic_mind.retrieval.naive_rag import NaiveRAGRetriever
from academic_mind.evaluation.metrics import (
    compute_keyword_recall,
    compute_relevance,
    compute_faithfulness_with_context,
    compute_faithfulness_heuristic,
)
from academic_mind.evaluation.llm_judge import LLMJudge
from academic_mind.config import config


async def evaluate_single(
    retriever,
    question_data: dict,
    mode: str = "naive",
    llm_judge: LLMJudge = None,
) -> dict:
    """评估单个问题"""
    question = question_data["question"]
    expected_keywords = question_data.get("expected_keywords", [])

    # 执行查询
    if mode == "naive":
        result = await retriever.aquery(question)
        context = "\n".join(
            c["text"] for c in result.get("retrieved_chunks", [])
        )
        faithfulness = compute_faithfulness_with_context(result["answer"], context)
    else:
        result = await retriever.aquery(question, mode=mode)
        context = None
        faithfulness = compute_faithfulness_heuristic(
            result["answer"], question, expected_keywords
        )

    answer = result["answer"]
    response_time = result["response_time"]

    # 规则指标
    keyword_recall = compute_keyword_recall(answer, expected_keywords)
    relevance = compute_relevance(question, answer)

    eval_result = {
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

    # LLM-as-Judge（可选）
    if llm_judge and config.evaluation.llm_judge_enabled:
        print(f"    🤖 LLM-as-Judge 评估中...")
        try:
            judge_scores = await llm_judge.evaluate(
                question, answer, context
            )
            eval_result["llm_judge"] = judge_scores
            eval_result["llm_faithfulness"] = judge_scores.get("faithfulness_norm", 0)
            eval_result["llm_relevance"] = judge_scores.get("relevance_norm", 0)
            eval_result["llm_completeness"] = judge_scores.get("completeness_norm", 0)
            eval_result["llm_overall"] = judge_scores.get("overall", 0)
        except Exception as e:
            print(f"    ⚠️ LLM-as-Judge 失败: {e}")

    return eval_result


async def run_evaluation(
    questions_file: str = None,
    results_dir: str = None,
) -> list:
    """
    运行完整评估

    参数:
        questions_file: 评估问题 JSON 文件
        results_dir:    结果保存目录
    返回:
        list: 所有评估结果
    """
    if questions_file is None:
        questions_file = config.paths.questions_file
    if results_dir is None:
        results_dir = config.paths.results_dir

    os.makedirs(results_dir, exist_ok=True)

    # 加载问题
    print("加载测试问题...")
    with open(questions_file, "r", encoding="utf-8") as f:
        questions = json.load(f)
    print(f"共 {len(questions)} 个问题")

    # 初始化检索器
    print("\n初始化检索器...")
    naive_retriever = NaiveRAGRetriever()
    await naive_retriever.build_index()
    print("NaiveRAG 就绪")

    lightrag_retriever = LightRAGRetriever()
    await lightrag_retriever.ensure_initialized()
    print("LightRAG 就绪")

    # LLM-as-Judge
    llm_judge = None
    if config.evaluation.llm_judge_enabled:
        print(f"LLM-as-Judge 已启用 (模型: {config.evaluation.llm_judge_model})")
        llm_judge = LLMJudge()

    # 运行评估
    modes = config.evaluation.modes
    total_queries = len(questions) * len(modes)
    all_results = []
    current = 0

    for q_data in questions:
        q_id = q_data["id"]
        q_text = q_data["question"]
        print(f"\n[{q_id}/{len(questions)}] {q_text[:60]}...")

        for mode in modes:
            current += 1
            print(f"  ({current}/{total_queries}) [{mode}] 查询中...")

            try:
                if mode == "naive":
                    result = await evaluate_single(
                        naive_retriever, q_data, mode, llm_judge
                    )
                else:
                    result = await evaluate_single(
                        lightrag_retriever, q_data, mode, llm_judge
                    )
                all_results.append(result)
            except Exception as e:
                print(f"  ❌ [{mode}] 失败: {e}")

    # 保存结果
    results_path = os.path.join(results_dir, "raw_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {results_path}")

    # 生成汇总
    generate_summary(all_results, results_dir)

    return all_results


def generate_summary(results: list, results_dir: str):
    """生成汇总表格和对比图表"""
    df = pd.DataFrame(results)

    print("\n" + "=" * 70)
    print("Evaluation Results Summary")
    print("=" * 70)

    agg_cols = ["keyword_recall", "relevance", "faithfulness", "response_time"]
    # 如果有 LLM-as-Judge 结果，加入
    if "llm_overall" in df.columns:
        agg_cols += ["llm_faithfulness", "llm_relevance", "llm_completeness", "llm_overall"]

    summary = df.groupby("mode")[agg_cols].mean().round(4)
    print(summary.to_string())

    # 按类别分解
    print("\n" + "=" * 70)
    print("Breakdown by Category")
    print("=" * 70)

    category_map = {
        "factual": "Factual", "relational": "Relational", "comprehensive": "Comprehensive"
    }
    for cat_key, cat_name in category_map.items():
        cat_df = df[df["category"] == cat_key]
        if len(cat_df) > 0:
            cat_summary = cat_df.groupby("mode")[agg_cols].mean().round(4)
            print(f"\n[{cat_name}]")
            print(cat_summary.to_string())

    # 保存 CSV
    summary.to_csv(os.path.join(results_dir, "summary.csv"), encoding="utf-8-sig")
    plot_comparison(df, results_dir)


def plot_comparison(df: pd.DataFrame, results_dir: str):
    """生成对比图表"""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("AcademicMind: NaiveRAG vs LightRAG", fontsize=18, fontweight="bold")

    metrics = [
        ("keyword_recall", "Keyword Recall", axes[0, 0]),
        ("relevance",      "Relevance",      axes[0, 1]),
        ("faithfulness",   "Faithfulness",   axes[1, 0]),
        ("response_time",  "Response Time(s)", axes[1, 1]),
    ]

    categories = ["factual", "relational", "comprehensive"]
    cat_labels = ["Factual", "Relational", "Comprehensive"]
    modes = ["naive", "local", "global", "mix"]
    mode_labels = ["NaiveRAG", "LightRAG-Local", "LightRAG-Global", "LightRAG-Mix"]
    colors = ["#95a5a6", "#3498db", "#e74c3c", "#2ecc71"]

    for metric_name, metric_title, ax in metrics:
        data = []
        for mode in modes:
            values = [
                df.loc[(df["mode"] == mode) & (df["category"] == cat), metric_name].mean()
                for cat in categories
            ]
            data.append(values)

        x = np.arange(len(categories))
        width = 0.18

        for i, (mode_data, label, color) in enumerate(zip(data, mode_labels, colors)):
            bars = ax.bar(x + i * width, mode_data, width, label=label,
                          color=color, alpha=0.85)
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax.text(bar.get_x() + bar.get_width()/2, h, f"{h:.2f}",
                            ha="center", va="bottom", fontsize=7)

        ax.set_title(metric_title, fontsize=13, fontweight="bold")
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(cat_labels)
        ax.legend(fontsize=8, loc="upper right")
        ax.set_ylim(bottom=0)

    plt.tight_layout()
    chart_path = os.path.join(results_dir, "comparison_charts.png")
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"图表已保存: {chart_path}")
