"""
批量构建知识图谱 - v3 优化版

核心改进：
1. 配置驱动：所有参数从 config.yaml 读取，不再硬编码
2. GPU 监控：启动前检查显存使用率，保护共享环境
3. 指数退避：重试间隔递增（10s→20s→40s），给 Ollama 充分恢复
4. 连接验活：每篇论文开始前验证 Ollama 是否可达
5. 日志增强：带时间戳的结构化日志，方便排查
6. 模型降级：如果 14B 连续失败，自动降级到 7B 重试
"""

import asyncio
import os
import json
import gc
import time
import subprocess
from datetime import datetime
from lightrag import LightRAG
from lightrag.llm.ollama import ollama_model_complete, ollama_embed
from lightrag.utils import EmbeddingFunc

# 从统一配置加载所有参数
from src.config import config

# ===== 从配置读取（不再硬编码） =====
WORKING_DIR      = config.working_dir
INPUT_DIR        = config.processed_dir
LLM_MODEL        = config.llm_model
LLM_FALLBACK     = config.models.llm_fallback
EMBEDDING_MODEL  = config.embedding_model
EMBEDDING_DIM    = config.embedding_dim

MAX_RETRIES      = config.build.max_retries
TIMEOUT_SECONDS  = config.build.timeout_seconds
MAX_CHUNK_CHARS  = config.build.max_chunk_chars
CHUNK_SLEEP      = config.build.chunk_sleep
DOC_SLEEP        = config.build.doc_sleep
RETRY_DELAY      = config.build.retry_delay

PROGRESS_FILE    = "build_progress.json"
FAILED_FILE      = "build_failed.json"
BUILD_LOG        = "build_log.txt"
# ====================

# 全局状态：记录当前使用的模型（支持降级）
_current_llm_model = LLM_MODEL


# ══════════════════════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════════════════════

def log(msg: str, level: str = "INFO"):
    """带时间戳的结构化日志"""
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{level}] {msg}", flush=True)


def check_gpu_memory() -> tuple:
    """
    检查GPU显存使用情况。
    在共享服务器上，如果GPU已被他人占用超过80%，给出警告。

    返回:
        tuple(bool, str): (是否可以继续, 状态信息)
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode != 0:
            return True, "无法检测GPU状态（继续运行）"

        parts = result.stdout.strip().split(",")
        if len(parts) >= 2:
            mem_used = float(parts[0].strip())
            mem_total = float(parts[1].strip())
            mem_pct = (mem_used / mem_total) * 100

            log(f"GPU 显存: {mem_used:.0f}/{mem_total:.0f} MB ({mem_pct:.1f}%)")

            if mem_pct > 90:
                return False, f"GPU显存使用率 {mem_pct:.1f}% > 90%，拒绝启动以保护他人进程"
            elif mem_pct > 70:
                log(f"⚠️  GPU显存使用率 {mem_pct:.1f}%，可能影响他人，建议稍后运行", "WARN")

            return True, f"GPU显存使用率 {mem_pct:.1f}%"
        return True, "GPU状态正常"
    except FileNotFoundError:
        return True, "未找到 nvidia-smi（跳过GPU检测）"
    except Exception as e:
        return True, f"GPU检测失败: {e}（继续运行）"


def check_ollama_health() -> bool:
    """
    验证 Ollama 服务是否可达。

    返回:
        bool: Ollama 是否正常响应
    """
    import urllib.request
    try:
        url = f"{config.ollama.host}/api/tags"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status == 200:
                log("Ollama 服务连接正常")
                return True
    except Exception as e:
        log(f"❌ Ollama 服务不可达 ({config.ollama.host}): {e}", "ERROR")
        return False
    return False


def check_model_available(model_name: str) -> bool:
    """检查指定模型是否已下载到 Ollama"""
    import urllib.request
    import json as _json
    try:
        url = f"{config.ollama.host}/api/tags"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = _json.loads(resp.read())
            models = [m["name"] for m in data.get("models", [])]
            # 模糊匹配（可能带 :latest 后缀）
            for m in models:
                if model_name in m or m in model_name:
                    return True
            log(f"模型 '{model_name}' 未找到，可用模型: {models}", "WARN")
            return False
    except Exception:
        return True  # 无法检查时默认认为可用


# ══════════════════════════════════════════════════════════════
# LightRAG 实例管理
# ══════════════════════════════════════════════════════════════

async def create_fresh_rag(model_name=None):
    """
    创建一个全新的LightRAG实例并初始化。
    每篇论文用独立实例，避免上一篇的错误状态污染下一篇。

    参数:
        model_name (str): 可选，指定使用的LLM模型（用于模型降级）
    返回:
        LightRAG: 初始化完成的LightRAG实例
    """
    if model_name is None:
        model_name = _current_llm_model

    rag = LightRAG(
        working_dir=WORKING_DIR,
        llm_model_func=ollama_model_complete,
        llm_model_name=model_name,
        chunk_token_size=config.lightrag.chunk_token_size,
        chunk_overlap_token_size=config.lightrag.chunk_overlap_token_size,
        entity_extract_max_tokens=config.lightrag.entity_extract_max_tokens,
        llm_model_max_async=config.lightrag.llm_model_max_async,
        embedding_batch_num=config.lightrag.embedding_batch_num,
        embedding_func_max_async=config.lightrag.embedding_func_max_async,
        default_llm_timeout=config.build.timeout_seconds,  # ★ 关键：阻止LightRAG内部360s超时
        embedding_func=EmbeddingFunc(
            embedding_dim=EMBEDDING_DIM,
            max_token_size=8192,
            func=lambda texts: ollama_embed(texts, model=EMBEDDING_MODEL),
        ),
    )
    await rag.initialize_storages()
    return rag


def load_processed_texts(input_dir):
    """
    加载所有清洗后的文本文件

    参数:
        input_dir (str): 文本目录
    返回:
        list[dict]: 文档列表
    """
    txt_files = sorted([
        f for f in os.listdir(input_dir)
        if f.endswith(".txt")
    ])

    if not txt_files:
        print(f"警告：{input_dir} 中没有txt文件")
        return []

    documents = []
    for txt_file in txt_files:
        path = os.path.join(input_dir, txt_file)
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        documents.append({
            "filename":   txt_file,
            "content":    content,
            "char_count": len(content),
        })
    return documents


def split_document(content, max_chars):
    """
    按段落拆分超长文档。
    优先在空行处断开，保证每块语义完整。

    参数:
        content (str):   文档全文
        max_chars (int): 每块最大字符数
    返回:
        list[str]: 拆分后的文本块列表
    """
    if len(content) <= max_chars:
        return [content]

    paragraphs = content.split("\n\n")
    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:
        if len(current_chunk) + len(paragraph) > max_chars and current_chunk:
            chunks.append(current_chunk.strip())
            current_chunk = paragraph
        else:
            current_chunk += "\n\n" + paragraph

    if current_chunk.strip():
        # ★ 修复：最后一块如果还是太大，强制按字符切断
        if len(current_chunk) > max_chars * 1.5:
            for i in range(0, len(current_chunk), max_chars):
                chunks.append(current_chunk[i:i + max_chars].strip())
        else:
            chunks.append(current_chunk.strip())

    return chunks


def load_progress():
    """
    加载断点续传记录

    返回:
        dict: 已处理文档记录
    """
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            progress = json.load(f)
        success_count = sum(1 for v in progress.values() if v["status"] == "success")
        print(f"发现断点记录：共 {len(progress)} 条，其中成功 {success_count} 篇")
        return progress
    return {}


def save_progress(results):
    """每次处理完一篇立即保存进度"""
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def save_failed(failed_list):
    """单独保存失败列表，方便后续手动补跑"""
    with open(FAILED_FILE, "w", encoding="utf-8") as f:
        json.dump(failed_list, f, ensure_ascii=False, indent=2)


async def insert_chunk_with_retry(rag, chunk_text, label):
    """
    单块插入，带超时、指数退避重试、模型降级。

    重试策略:
    - 第1次失败: 等 10s, 重建连接
    - 第2次失败: 等 20s, 重建连接
    - 第3次失败: 等 40s, 降级到 7B 模型再试
    - 第4次失败: 放弃

    参数:
        rag (LightRAG):    当前LightRAG实例
        chunk_text (str):  块内容
        label (str):       日志标识
    返回:
        tuple(bool, LightRAG, str): (成功, rag实例, 当前使用模型)
    """
    global _current_llm_model
    current_model = _current_llm_model

    for attempt in range(1, MAX_RETRIES + 2):  # +1 给降级重试
        try:
            log(f"  插入 {label} (第{attempt}次, 模型={current_model}, "
                f"超时{TIMEOUT_SECONDS}s)")

            await asyncio.wait_for(
                rag.ainsert(chunk_text),
                timeout=TIMEOUT_SECONDS
            )
            return True, rag, current_model

        except asyncio.TimeoutError:
            log(f"  ⏰ {label} 超时 (>{TIMEOUT_SECONDS}s)", "WARN")

        except Exception as e:
            err_msg = str(e)[:200]
            log(f"  ⚠️  {label} 出错: {err_msg}", "WARN")

        # 是否还有重试机会？
        if attempt >= MAX_RETRIES + 1:
            log(f"  ❌ {label} 已达最大重试次数（含降级）", "ERROR")
            break

        # ── 指数退避等待：10s → 20s → 40s ──────────────
        wait_time = RETRY_DELAY * (2 ** (attempt - 1))
        log(f"  等待 {wait_time}s 后重试...")
        await asyncio.sleep(wait_time)

        # ── 重建连接 ─────────────────────────────────────
        try:
            del rag
            gc.collect()
            await asyncio.sleep(3)

            # 第3次失败（attempt==3）时尝试降级模型
            if attempt == MAX_RETRIES and current_model != LLM_FALLBACK:
                log(f"  🔄 尝试降级模型: {current_model} → {LLM_FALLBACK}", "WARN")
                current_model = LLM_FALLBACK
                _current_llm_model = LLM_FALLBACK

            rag = await create_fresh_rag(model_name=current_model)
            log(f"  连接已重置 (模型={current_model})")
        except Exception as rebuild_err:
            log(f"  重建实例失败: {rebuild_err}", "ERROR")
    else:
        log(f"  ❌ {label} 已达最大重试次数", "ERROR")

    return False, rag, current_model


async def process_one_document(doc):
    """
    处理单篇论文的完整流程：
    创建独立RAG实例 → 分块 → 逐块插入 → 释放实例

    每篇论文用独立实例的好处：
    上一篇无论成功失败，都不会影响这篇的LLM连接状态

    参数:
        doc (dict): 文档信息
    返回:
        dict: 处理结果
    """
    global _current_llm_model
    filename = doc["filename"]
    content  = doc["content"]
    start_time = time.time()

    # 分块
    chunks = split_document(content, MAX_CHUNK_CHARS)
    total  = len(chunks)
    if total > 1:
        log(f"  → 文档较长，拆分为 {total} 块（每块≤{MAX_CHUNK_CHARS}字符）")

    # 验证 Ollama 是否健康
    if not check_ollama_health():
        return {
            "status": "error",
            "error":  "Ollama 服务不可达",
            "chunks":  total,
        }

    # 为这篇论文创建独立的RAG实例
    log(f"  → 初始化RAG实例 (模型={_current_llm_model})...")
    try:
        rag = await create_fresh_rag()
    except Exception as e:
        return {
            "status": "error",
            "error":  f"RAG实例创建失败: {str(e)[:150]}",
            "chunks": total,
        }

    # 逐块插入
    success_count = 0
    fail_count = 0
    for i, chunk in enumerate(chunks, start=1):
        label = f"{filename}[{i}/{total}]" if total > 1 else filename
        ok, rag, used_model = await insert_chunk_with_retry(rag, chunk, label)

        if ok:
            success_count += 1
        else:
            fail_count += 1
            log(f"  ❌ 块{i}/{total}失败，中止本文档（已成功{success_count}块）", "ERROR")
            break

        # 块间休息，给GPU降温
        if i < total:
            await asyncio.sleep(CHUNK_SLEEP)

    # 释放这篇论文的RAG实例
    try:
        del rag
        gc.collect()
        await asyncio.sleep(1)
    except Exception:
        pass

    elapsed = time.time() - start_time

    if fail_count == 0:
        log(f"  ✅ {filename} 完成 ({success_count}/{total}块, {elapsed:.0f}s)")
        return {
            "status":      "success",
            "char_count":  doc["char_count"],
            "chunks":      total,
            "elapsed_sec": round(elapsed, 1),
            "model_used":  _current_llm_model,
        }
    else:
        log(f"  ❌ {filename} 失败 ({success_count}/{total}块成功)", "ERROR")
        return {
            "status":      "error",
            "error":       f"{success_count}/{total}块成功，{fail_count}块失败",
            "chunks":      total,
            "elapsed_sec": round(elapsed, 1),
            "model_used":  _current_llm_model,
        }


async def build_all(documents):
    """
    批量构建知识图谱主流程

    参数:
        documents (list[dict]): 所有文档
    返回:
        dict: 全部处理结果
    """
    results = load_progress()

    # 过滤掉已成功的文档
    pending = [
        doc for doc in documents
        if results.get(doc["filename"], {}).get("status") != "success"
    ]

    if not pending:
        log("✅ 所有文档已处理完毕，无需重新构建！")
        return results

    already_done = len(documents) - len(pending)
    log(f"待处理: {len(pending)} 篇"
        + (f"（已跳过 {already_done} 篇）" if already_done else ""))

    for idx, doc in enumerate(pending, start=1):
        log(f"{'─'*50}")
        log(f"[{idx}/{len(pending)}] {doc['filename']} "
            f"({doc['char_count']:,} 字符)")

        result = await process_one_document(doc)
        results[doc["filename"]] = result
        save_progress(results)

        # 论文间休息
        if idx < len(pending):
            log(f"论文处理完毕，休息 {DOC_SLEEP}s...")
            await asyncio.sleep(DOC_SLEEP)

    return results


async def main():
    os.makedirs(WORKING_DIR, exist_ok=True)

    print()
    print("=" * 55)
    print("  AcademicMind · 知识图谱批量构建 v3")
    print("=" * 55)
    config.print_summary()
    print()

    # ── 启动前检查 ────────────────────────────────────────
    log("执行启动前检查...")

    # 1. GPU 显存检查
    can_proceed, gpu_msg = check_gpu_memory()
    log(f"GPU 状态: {gpu_msg}")
    if not can_proceed:
        log("❌ GPU 资源不足，退出。请稍后在服务器空闲时运行。", "ERROR")
        return

    # 2. Ollama 连接检查
    if not check_ollama_health():
        log("❌ 请先启动 Ollama: ollama serve", "ERROR")
        return

    # 3. 模型可用性检查
    for model in [LLM_MODEL, LLM_FALLBACK, EMBEDDING_MODEL]:
        if not check_model_available(model):
            log(f"请先下载模型: ollama pull {model}", "WARN")
    print()

    # ── 加载文档 ──────────────────────────────────────────
    documents = load_processed_texts(INPUT_DIR)
    if not documents:
        log("没有找到文本文件，请先运行 step1_ingest.py", "ERROR")
        return

    log(f"共 {len(documents)} 篇文档待处理：")
    for doc in documents:
        chunks_hint = f"→ 约{len(split_document(doc['content'], MAX_CHUNK_CHARS))}块" \
                      if doc["char_count"] > MAX_CHUNK_CHARS else "→ 1块"
        log(f"  {doc['filename']}: {doc['char_count']:,} 字符 {chunks_hint}")
    print()

    # ── 构建图谱 ──────────────────────────────────────────
    results = await build_all(documents)

    # ── 汇总 ──────────────────────────────────────────────
    print()
    print("=" * 55)
    print("  构建完成！汇总：")
    print("=" * 55)

    success_list = [k for k, v in results.items() if v["status"] == "success"]
    error_list   = [k for k, v in results.items() if v["status"] == "error"]

    log(f"✅ 成功: {len(success_list)} 篇")
    log(f"❌ 失败: {len(error_list)} 篇")

    if error_list:
        print("\n失败列表（重新运行脚本可自动续传）：")
        for fname in error_list:
            err = results[fname].get("error", "未知错误")
            log(f"  ❌ {fname}: {err}")
        save_failed(error_list)

    # 图谱文件统计
    graph_file = os.path.join(WORKING_DIR, "graph_chunk_entity_relation.graphml")
    if os.path.exists(graph_file):
        size_kb = os.path.getsize(graph_file) / 1024
        log(f"知识图谱文件: {size_kb:.1f} KB")

    # 最终记录
    with open("build_record.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    log("最终记录已保存到: build_record.json")

    if error_list:
        print(f"\n💡 提示: 有 {len(error_list)} 篇失败，直接重新运行此脚本即可从断点续传")
    else:
        print("\n🎉 所有论文处理完成！可以运行 step3_visualize_graph.py 进行可视化")


if __name__ == "__main__":
    asyncio.run(main())