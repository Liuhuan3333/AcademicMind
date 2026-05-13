"""
Web 交互界面 - Gradio 增强版

功能增强（相比 v1）：
- 显示检索来源论文
- 响应时间统计
- LLM-as-Judge 实时评分（可选）
- 更现代的 UI 布局
"""

import asyncio
import gradio as gr

from academic_mind.retrieval.lightrag_retriever import LightRAGRetriever
from academic_mind.retrieval.naive_rag import NaiveRAGRetriever
from academic_mind.evaluation.llm_judge import LLMJudge
from academic_mind.config import config

# 全局检索器
_lightrag = None
_naive = None
_judge = None


async def init_retrievers():
    """启动时初始化所有检索器"""
    global _lightrag, _naive, _judge

    print("正在初始化检索器...")

    _lightrag = LightRAGRetriever()
    await _lightrag.ensure_initialized()
    print("  LightRAG 就绪")

    _naive = NaiveRAGRetriever()
    await _naive.build_index()
    print("  NaiveRAG 就绪")

    if config.evaluation.llm_judge_enabled:
        _judge = LLMJudge()
        print(f"  LLM-as-Judge 就绪 ({config.evaluation.llm_judge_model})")

    print("所有检索器初始化完成！")


def query(question: str, mode: str, enable_judge: bool = False):
    """查询入口"""
    if not question or not question.strip():
        return "请输入问题。", "", "", ""

    # 执行查询
    if mode == "NaiveRAG":
        result = _naive.query(question)
    else:
        mode_map = {
            "LightRAG-Local": "local",
            "LightRAG-Global": "global",
            "LightRAG-Mix": "mix",
        }
        result = _lightrag.query(question, mode=mode_map[mode])

    answer = result["answer"]
    response_time = result["response_time"]
    mode_used = result["mode"]

    info = f"**模式**: {mode_used} | **响应时间**: {response_time}s"

    # 检索来源（仅 NaiveRAG 有）
    sources = ""
    if "retrieved_chunks" in result:
        chunks = result["retrieved_chunks"]
        source_lines = []
        for i, chunk in enumerate(chunks[:3], 1):
            source = chunk.get("source", "unknown").replace(".txt", "")
            score = chunk.get("score", 0)
            source_lines.append(f"{i}. **{source}** (相似度: {score:.3f})")
        if source_lines:
            sources = "### 📄 检索来源\n" + "\n".join(source_lines)

    # LLM-as-Judge（可选）
    judge_result = ""
    if enable_judge and _judge:
        try:
            context = None
            if "retrieved_chunks" in result:
                context = "\n".join(c["text"] for c in result["retrieved_chunks"][:5])
            scores = _judge.evaluate_sync(question, answer, context)
            judge_result = (
                f"### 🤖 LLM-as-Judge 评分\n"
                f"| 维度 | 分数 |\n"
                f"|------|------|\n"
                f"| 忠实度 | {scores.get('faithfulness', '?')}/5 |\n"
                f"| 相关性 | {scores.get('relevance', '?')}/5 |\n"
                f"| 完整性 | {scores.get('completeness', '?')}/5 |\n"
                f"| **综合** | **{scores.get('overall', '?')}** |\n\n"
                f"*{scores.get('brief_reason', '')}*"
            )
        except Exception as e:
            judge_result = f"LLM-as-Judge 评估失败: {e}"

    return answer, info, sources, judge_result


# ── Gradio 界面 ─────────────────────────────────────────────

TITLE = "AcademicMind"
DESCRIPTION = """
## Knowledge Graph-Enhanced Academic Paper QA System

基于 **LightRAG** 的学术论文知识图谱问答系统，覆盖 22 篇 NLP/ML 经典论文。

---

### 🔍 检索模式

| 模式 | 说明 |
|------|------|
| **LightRAG-Mix** | 混合检索（推荐），融合局部实体和全局主题 |
| **LightRAG-Local** | 局部实体检索，精确匹配论文中的具体概念 |
| **LightRAG-Global** | 全局主题检索，宏观理解跨论文的关系 |
| **NaiveRAG** | 纯向量检索基线（无知识图谱） |
"""


def create_ui():
    with gr.Blocks(title=TITLE, theme=gr.themes.Soft()) as demo:
        gr.Markdown(f"# 🧠 {TITLE}")
        gr.Markdown(DESCRIPTION)

        with gr.Row():
            with gr.Column(scale=2):
                question_input = gr.Textbox(
                    label="📝 问题",
                    placeholder="例如: What is the Transformer architecture?",
                    lines=3,
                )
                with gr.Row():
                    mode_dropdown = gr.Dropdown(
                        choices=[
                            "LightRAG-Mix", "LightRAG-Local",
                            "LightRAG-Global", "NaiveRAG",
                        ],
                        value="LightRAG-Mix",
                        label="检索模式",
                        scale=2,
                    )
                    judge_checkbox = gr.Checkbox(
                        label="LLM-as-Judge 评分",
                        value=False,
                        scale=1,
                        info="启用后每次查询额外调用 LLM 评分",
                    )
                submit_btn = gr.Button("🔍 查询", variant="primary", size="lg")

        with gr.Row():
            with gr.Column(scale=2):
                answer_output = gr.Textbox(
                    label="📋 回答",
                    lines=12,
                )
            with gr.Column(scale=1):
                info_output = gr.Markdown("")
                sources_output = gr.Markdown("")
                judge_output = gr.Markdown("")

        submit_btn.click(
            fn=query,
            inputs=[question_input, mode_dropdown, judge_checkbox],
            outputs=[answer_output, info_output, sources_output, judge_output],
        )

        gr.Examples(
            examples=[
                ["What is the Transformer architecture?", "LightRAG-Mix", False],
                ["How does multi-head attention work?", "LightRAG-Local", False],
                ["What is the relationship between ReAct and Chain-of-Thought?", "LightRAG-Mix", False],
                ["Compare BERT with previous language representation models.", "LightRAG-Global", False],
                ["What year was the BERT model published?", "LightRAG-Local", False],
                ["What is masked language modeling?", "NaiveRAG", False],
            ],
            inputs=[question_input, mode_dropdown, judge_checkbox],
        )

    return demo


def main():
    print("\n" + "=" * 55)
    print("  AcademicMind Web Interface v2")
    print("=" * 55)
    config.print_summary()
    print()

    asyncio.run(init_retrievers())

    demo = create_ui()
    demo.launch(
        server_name=config.web.host,
        server_port=config.web.port,
        share=config.web.share,
    )


if __name__ == "__main__":
    main()
