# AcademicMind

> **Knowledge Graph-Enhanced Academic Paper QA System**
>
> 基于 LightRAG 的学术论文知识图谱问答系统，支持 NaiveRAG 与 Knowledge Graph RAG 的 A/B 对比评估。

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Framework](https://img.shields.io/badge/Framework-LightRAG-orange)
![GPU](https://img.shields.io/badge/GPU-NVIDIA_A800-red)

---

## 📖 项目简介

AcademicMind 是一个面向 NLP/ML 学术论文的智能问答系统。它通过 **知识图谱（Knowledge Graph）** 增强传统 RAG 的检索能力，并使用统一的评估框架对两种方案进行量化对比。

### 核心特性

| 特性 | 说明 |
|------|------|
| **PDF 解析与清洗** | 基于 PyMuPDF 的 PDF 文本提取，含断行合并、参考文献去除等清洗策略 |
| **知识图谱构建** | 使用 LightRAG 从论文中自动抽取实体和关系，构建 GraphML 格式知识图谱 |
| **双路检索引擎** | NaiveRAG（纯向量检索）vs LightRAG（知识图谱增强），方便 A/B 对比 |
| **多模式检索** | Local（局部实体检索）、Global（全局主题检索）、Mix（混合检索）三种模式 |
| **评估体系** | 关键词召回率 + 相关性 + 忠实度三维评估，按问题类别分解分析 |
| **Web 交互界面** | 基于 Gradio 的交互式问答界面，支持实时切换检索模式 |
| **增量更新** | 新论文可直接加入知识图谱，无需重建（LightRAG 核心优势） |

### 架构概览

```
┌──────────────┐    ┌──────────────┐    ┌──────────────────┐
│  PDF Papers  │───▶│ PDF Parse &  │───▶│ LightRAG Graph   │
│  (22 papers) │    │ Text Clean   │    │ Construction     │
└──────────────┘    └──────────────┘    └────────┬─────────┘
                                                  │
                    ┌──────────────────────────────┤
                    │                              │
             ┌──────▼──────┐               ┌──────▼──────┐
             │  NaiveRAG   │               │  LightRAG   │
             │  (Vector)   │               │  (KG-Based) │
             └──────┬──────┘               └──────┬──────┘
                    │                              │
                    └──────────┬───────────────────┘
                               │
                      ┌────────▼────────┐
                      │   Evaluation    │
                      │   Framework     │
                      └────────┬────────┘
                               │
                      ┌────────▼────────┐
                      │  Gradio Web UI  │
                      └─────────────────┘
```

### 论文列表

项目包含 22 篇 NLP/ML 领域经典论文：

| 类别 | 论文 |
|------|------|
| 基础架构 | Transformer, BERT, GPT-2, T5, ELMo |
| 训练优化 | Adam, Dropout, Layer Normalization |
| 微调与推理 | LoRA, Flash Attention, Knowledge Distillation |
| 检索增强 | RAG, Self-RAG, DPR |
| 对齐与推理 | RLHF, Chain-of-Thought, ReAct |
| 表示学习 | Word2Vec, Sentence-BERT, SimCSE |
| 其他 | MoE, Toolformer |

---

## 🚀 快速开始

### 环境要求

- Python 3.10+
- [Ollama](https://ollama.com) (本地 LLM 服务)
- NVIDIA GPU (推荐 A800/A100/H100)
- 至少 20GB 可用显存（推荐 14B 模型）或 10GB（7B 模型）

### 1. 安装依赖

```bash
# 克隆项目
git clone <repo-url>
cd AcademicMind

# 安装 Python 依赖
pip install -r requirements.txt

# 安装并启动 Ollama
curl -fsSL https://ollama.com/install.sh | sh
```

### 2. 下载模型

```bash
# 项目使用服务器已有模型，无需额外下载：

# 对话模型（已安装，二选一策略）
ollama list | grep qwen
#   qwen2.5:32b                         19 GB  ← GPU空闲时主力
#   modelscope.cn/...Qwen2.5-7B-GGUF    4.7 GB ← GPU繁忙时自动降级

# 嵌入模型（已安装）
ollama list | grep bge
#   bge-m3:latest                       1.2 GB ← 固定使用
```

### 3. 配置项目

编辑 `config.yaml`，根据 GPU 占用情况选择：

```yaml
# GPU空闲时（显存 < 50%）—— 高质量模式
models:
  llm: "qwen2.5:32b"           # 19G显存，质量最好
  embedding: "bge-m3"

# GPU繁忙时（显存 > 50%）—— 安全模式
models:
  llm: "modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest"  # 4.7G，不影响他人
  embedding: "bge-m3"
```

### 4. 运行流程

```bash
# Step 1: 解析 & 清洗所有论文 PDF
python scripts/run_ingest.py

# Step 2: 构建知识图谱（最耗时，建议用 gpu_guard 保护共享环境）
python scripts/gpu_guard.py run -- python scripts/run_build.py

# Step 3: 可视化知识图谱
python scripts/run_visualize.py

# Step 4: 运行评估（含 LLM-as-Judge 可选）
python scripts/run_evaluate.py

# Step 5: 启动 Web 问答界面
python scripts/run_app.py
# 浏览器访问: http://localhost:7860
```

---

## 📊 评估体系

AcademicMind 提供双层评估：

### 规则化指标（快速）
- **关键词召回率**: 回答中期望关键词的命中率
- **相关性**: 基于规则的回答-问题相关性判断
- **忠实度**: NaiveRAG 用词重叠计算，LightRAG 用多维度估算

### LLM-as-Judge（深度）★ v2 新增
- **忠实度**: LLM 判断回答是否忠于检索内容
- **相关性**: LLM 判断回答是否切题
- **完整性**: LLM 判断回答是否覆盖全面
- 启用方式: 在 `config.yaml` 中设置 `evaluation.llm_judge_enabled: true`

### 知识图谱规模对比（Qwen-3B vs Qwen-32B）

| 指标 | Qwen2.5-3B | Qwen2.5-32B | 差异 |
|------|-----------|------------|------|
| 实体数 | 6,936 | 4,370 | -37% |
| 关系数 | 5,536 | 4,930 | -11% |
| UNKNOWN 实体 | 1,484 (21%) | 485 (11%) | 更精准 |
| concept 实体 | 1,160 | 1,201 | 持平 |

> 💡 32B 实体数更少但更精准——UNKNOWN 从 21% 降至 11%，大模型实体类型判断显著更准确。

### 检索评估对比（30 题 × 4 模式，3B vs 32B 图谱）

| 模式 | 3B 召回率 | 32B 召回率 | 提升 |
|------|----------|-----------|------|
| NaiveRAG | 36.8% | 36.1% | —（持平） |
| LightRAG-Local | 52.8% | **66.8%** | **+26.5%** |
| LightRAG-Global | 50.4% | **67.2%** | **+33.3%** |
| LightRAG-Mix | 54.4% | **67.2%** | **+23.5%** |

| 指标 | 3B | 32B | 提升 |
|------|-----|-----|------|
| 忠实度 | 0.71 | **0.77** | **+8.5%** |
| 事实性问题（Local）| 56% | **78%** | **+39%** |
| 关系性问题（Mix）| 60% | **67%** | **+12%** |

> 💡 32B 知识图谱在所有 LightRAG 模式下碾压 3B，召回率提升 23-33%，忠实度提升 8.5%。NaiveRAG 不受影响（不依赖图谱）。证明大模型对知识图谱质量有决定性影响。

---

## 📁 项目结构

```
AcademicMind/
├── config.yaml                     # 统一配置中心
├── requirements.txt                # Python 依赖
├── README.md                       # 项目文档
│
├── academic_mind/                  # 核心 Python 包
│   ├── __init__.py
│   ├── config.py                   # 配置加载模块
│   ├── ingest/                     # 文档摄入
│   │   ├── parser.py               #   PDF 解析
│   │   ├── cleaner.py              #   文本清洗
│   │   └── pipeline.py             #   批量处理
│   ├── graph/                      # 知识图谱
│   │   ├── builder.py              #   图谱构建
│   │   ├── visualizer.py           #   图谱可视化
│   │   └── updater.py              #   增量更新
│   ├── retrieval/                  # 检索引擎
│   │   ├── lightrag_retriever.py   #   LightRAG 检索
│   │   └── naive_rag.py            #   NaiveRAG 基线
│   ├── evaluation/                 # 评估体系
│   │   ├── metrics.py              #   规则化指标
│   │   ├── llm_judge.py            #   LLM-as-Judge ★新
│   │   └── runner.py               #   评估运行器
│   └── ui/                         # Web 界面
│       └── app.py                  #   Gradio 增强版 ★新
│
├── scripts/                        # 入口脚本
│   ├── run_ingest.py               # Step 1: 文档处理
│   ├── run_build.py                # Step 2: 图谱构建
│   ├── run_visualize.py            # Step 3: 图谱可视化
│   ├── run_evaluate.py             # Step 4: 评估
│   ├── run_app.py                  # Step 5: Web 界面
│   └── gpu_guard.py                # GPU 资源管理
│
├── src/                            # 旧版代码（保留兼容）
├── data/
│   ├── papers/                     # PDF 论文（不入 git）
│   └── processed/                  # 清洗后文本
├── eval/
│   ├── questions.json              # 评估问题集
│   └── results/                    # 评估结果
└── working_dir/                    # LightRAG 存储
```

---

## 🔧 资源配置建议

### 共享服务器环境（多人使用 A800 80G）

```bash
# 先检查GPU状态
python scripts/gpu_guard.py check

# GPU空闲（<50%）→ 用32B高质量模式运行
python scripts/gpu_guard.py run -- python src/step2_build_graph.py

# GPU繁忙（>50%）→ 先改config.yaml中llm为7B，再运行
# 或直接用降级模型：
python scripts/gpu_guard.py run --threshold 50 -- python src/step2_build_graph.py
```

```yaml
# config.yaml — 共享环境推荐
models:
  llm: "qwen2.5:32b"                                          # 19G
  llm_fallback: "modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest"  # 4.7G
ollama:
  num_parallel: 1
build:
  max_chunk_chars: 4000
  chunk_sleep: 4
  doc_sleep: 10
```

### 独占服务器环境

```yaml
models:
  llm: "qwen2.5:32b"      # 32B ~20G，质量更高
ollama:
  num_parallel: 2
build:
  max_chunk_chars: 5000
  chunk_sleep: 2
```

---

## 🛠 技术栈

| 组件 | 技术选型 | 用途 |
|------|---------|------|
| PDF 解析 | PyMuPDF (fitz) | 论文文本提取 |
| 文本清洗 | 正则表达式 + 规则引擎 | 去噪、断行合并、参考文献移除 |
| 知识图谱 | LightRAG + NetworkX | 实体关系抽取与存储 |
| 向量检索 | NumPy 余弦相似度 | NaiveRAG 基线 |
| 嵌入模型 | BGE-M3 | 文本向量化 |
| 对话模型 | Qwen2.5 (7B/32B) | 实体抽取 + 问答生成 |
| 模型服务 | Ollama | 本地 LLM 推理服务 |
| Web 界面 | Gradio | 交互式问答 UI |
| 评估分析 | Pandas + Matplotlib + RAGAS | 数据统计与可视化 |

## 🐳 Docker 部署

支持一键 Docker 部署，无需手动配置环境：

```bash
# 1. 构建并启动（首次运行会自动下载模型）
docker-compose up -d

# 2. 下载模型（首次需要）
docker-compose --profile setup run model-puller

# 3. 构建知识图谱
docker-compose --profile build run builder

# 4. 访问 Web 界面
# http://localhost:7860

# 查看日志
docker-compose logs -f app

# 停止
docker-compose down
```

## 🔄 CI/CD

项目配置了 GitHub Actions 自动化流水线：

| 任务 | 触发条件 | 说明 |
|------|---------|------|
| Lint | Push/PR | Ruff 代码风格检查 |
| Import Check | Push/PR | 验证核心模块可导入 |
| Config Validate | Push/PR | 验证 config.yaml 结构完整性 |
| Docker Build | Push/PR | 验证 Docker 镜像可构建 |

---

## 📝 License

MIT License

---

## 🙏 致谢

- [LightRAG](https://github.com/HKUDS/LightRAG) - 轻量级知识图谱 RAG 框架
- [Ollama](https://ollama.com) - 本地 LLM 运行平台
- [BGE-M3](https://huggingface.co/BAAI/bge-m3) - 多语言嵌入模型
- [Qwen2.5](https://huggingface.co/Qwen) - 开源对话模型
