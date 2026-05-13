"""
Web交互界面
功能：使用Gradio实现AcademicMind的问答界面

支持：
- 输入问题
- 选择检索模式（NaiveRAG / LightRAG-Local / LightRAG-Global / LightRAG-Mix）
- 显示回答和响应时间
"""

import asyncio
import gradio as gr
from src.step4_retriever import LightRAGRetriever
from src.step5_naive_rag import NaiveRAGRetriever
from src.config import config

# ===== 全局变量：检索器实例 =====
# 在Web应用启动时初始化一次，后续所有查询共享
# 这样不用每次查询都重新加载模型和索引
lightrag_retriever = None
naive_retriever = None


async def init_retrievers():
    """
    初始化所有检索器（只在应用启动时执行一次）

    为什么用全局变量？
    - LightRAG加载图谱需要时间
    - NaiveRAG构建索引需要时间
    - 如果每次查询都重新加载，用户体验会极差
    - 所以在启动时加载一次，后续复用
    """
    global lightrag_retriever, naive_retriever

    print("正在初始化检索器（只需一次）...")

    # 初始化LightRAG
    lightrag_retriever = LightRAGRetriever()
    await lightrag_retriever.ensure_initialized()
    print("LightRAG 初始化完成")

    # 初始化NaiveRAG
    naive_retriever = NaiveRAGRetriever()
    await naive_retriever.build_index()
    print("NaiveRAG 索引构建完成")


def query(question, mode):
    """
    查询函数（Gradio调用的入口）

    参数:
        question (str): 用户输入的问题
        mode (str): 选择的检索模式
    返回:
        tuple: (回答文本, 耗时信息)
    """
    # 检查输入
    if not question or not question.strip():
        return "Please enter a question.", ""

    # 根据模式选择检索器
    if mode == "NaiveRAG":
        result = naive_retriever.query(question)
    else:
        # LightRAG的模式：Local / Global / Mix
        # 把界面上的显示名转换成代码中的模式名
        mode_map = {
            "LightRAG-Local": "local",
            "LightRAG-Global": "global",
            "LightRAG-Mix": "mix",
        }
        lightrag_mode = mode_map[mode]
        result = lightrag_retriever.query(question, mode=lightrag_mode)

    # 格式化输出
    answer = result["answer"]
    response_time = result["response_time"]
    mode_used = result["mode"]

    info = f"Mode: {mode_used} | Response Time: {response_time}s"

    return answer, info


# ===== Gradio界面定义 =====

# 界面标题和描述
TITLE = "AcademicMind"
DESCRIPTION = """
Knowledge Graph-Enhanced Academic Paper QA System

Based on LightRAG framework, supporting 3 retrieval modes:
- **LightRAG-Local**: Precise entity-based retrieval
- **LightRAG-Global**: Macro topic-based retrieval
- **LightRAG-Mix**: Hybrid retrieval (recommended)

Compared with NaiveRAG (pure vector retrieval) as baseline.
"""

# 创建界面
with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# {TITLE}")
    gr.Markdown(DESCRIPTION)

    with gr.Row():
        # 左侧：输入区
        with gr.Column(scale=1):
            question_input = gr.Textbox(
                label="Question",
                placeholder="e.g. What is the Transformer architecture?",
                lines=3,
            )
            mode_dropdown = gr.Dropdown(
                choices=[
                    "LightRAG-Mix",
                    "LightRAG-Local",
                    "LightRAG-Global",
                    "NaiveRAG",
                ],
                value="LightRAG-Mix",
                label="Retrieval Mode",
            )
            submit_btn = gr.Button("Query", variant="primary")

        # 右侧：输出区
        with gr.Column(scale=1):
            answer_output = gr.Textbox(
                label="Answer",
                lines=10,
            )
            info_output = gr.Textbox(
                label="Info",
                lines=1,
            )

    # 绑定按钮点击事件
    submit_btn.click(
        fn=query,
        inputs=[question_input, mode_dropdown],
        outputs=[answer_output, info_output],
    )

    # 示例问题（用户点击即可填入）
    gr.Examples(
        examples=[
            ["What is the Transformer architecture?", "LightRAG-Mix"],
            ["What year was the BERT model published?", "LightRAG-Local"],
            ["What is the relationship between ReAct and Chain-of-Thought?", "LightRAG-Mix"],
            ["How does multi-head attention work?", "LightRAG-Local"],
            ["Compare BERT with previous language representation models.", "LightRAG-Global"],
            ["What is masked language modeling?", "NaiveRAG"],
        ],
        inputs=[question_input, mode_dropdown],
    )


if __name__ == "__main__":
    # 启动前先初始化检索器
    print("AcademicMind Web Interface Starting...")
    asyncio.run(init_retrievers())

    # 启动Gradio界面
    demo.launch(
        server_name=config.web.host,
        server_port=config.web.port,
        share=config.web.share,
    )