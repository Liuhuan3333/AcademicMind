"""
知识图谱构建器

核心功能：将清洗后的论文文本送入 LightRAG，自动抽取实体和关系构建知识图谱。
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

from academic_mind.config import config

_current_llm_model = config.llm_model


def _log(msg: str, level: str = "INFO"):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{level}] {msg}", flush=True)


def check_gpu_memory() -> tuple:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode != 0:
            return True, "无法检测GPU状态"
        parts = result.stdout.strip().split(",")
        if len(parts) >= 2:
            mem_used = float(parts[0].strip())
            mem_total = float(parts[1].strip())
            mem_pct = (mem_used / mem_total) * 100
            _log(f"GPU 显存: {mem_used:.0f}/{mem_total:.0f} MB ({mem_pct:.1f}%)")
            if mem_pct > 90:
                return False, f"GPU显存 {mem_pct:.1f}% > 90%"
            elif mem_pct > 50:
                _log(f"⚠️ GPU显存 {mem_pct:.1f}%", "WARN")
            return True, f"GPU显存 {mem_pct:.1f}%"
        return True, "GPU状态正常"
    except FileNotFoundError:
        return True, "未找到 nvidia-smi"
    except Exception as e:
        return True, f"GPU检测失败: {e}"


def check_ollama_health() -> bool:
    import urllib.request
    try:
        url = f"{config.ollama.host}/api/tags"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status == 200:
                _log("Ollama 服务连接正常")
                return True
    except Exception as e:
        _log(f"❌ Ollama 不可达: {e}", "ERROR")
    return False


async def _create_rag(model_name=None):
    if model_name is None:
        model_name = _current_llm_model
    rag = LightRAG(
        working_dir=config.working_dir,
        llm_model_func=ollama_model_complete,
        llm_model_name=model_name,
        chunk_token_size=config.lightrag.chunk_token_size,
        chunk_overlap_token_size=config.lightrag.chunk_overlap_token_size,
        llm_model_max_async=config.lightrag.llm_model_max_async,
        embedding_batch_num=config.lightrag.embedding_batch_num,
        embedding_func_max_async=config.lightrag.embedding_func_max_async,
        default_llm_timeout=config.build.timeout_seconds,  # ★ 关键：阻止内部360s超时
        embedding_func=EmbeddingFunc(
            embedding_dim=config.embedding_dim,
            max_token_size=8192,
            func=lambda texts: ollama_embed(texts, model=config.embedding_model),
        ),
    )
    await rag.initialize_storages()
    return rag


def load_documents(input_dir: str) -> list:
    txt_files = sorted(f for f in os.listdir(input_dir) if f.endswith(".txt"))
    documents = []
    for txt_file in txt_files:
        path = os.path.join(input_dir, txt_file)
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        documents.append({
            "filename": txt_file, "content": content,
            "char_count": len(content),
        })
    return documents


def split_document(content: str, max_chars: int) -> list:
    """
    按段落优先拆分超长文档。
    如果某个段落/累积块超过阈值，强制按字符切分。
    """
    if len(content) <= max_chars:
        return [content]

    paragraphs = content.split("\n\n")
    chunks = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # 单个段落就超过阈值 → 强制切它
        if len(para) > max_chars * 1.5:
            if current:
                chunks.append(current.strip())
                current = ""
            for i in range(0, len(para), max_chars):
                chunks.append(para[i:i + max_chars].strip())
            continue

        # 累积超阈值 → 保存当前，开新块
        if current and len(current) + len(para) > max_chars:
            chunks.append(current.strip())
            current = para
        else:
            if current:
                current += "\n\n" + para
            else:
                current = para

    if current.strip():
        if len(current) > max_chars * 1.5:
            for i in range(0, len(current), max_chars):
                chunks.append(current[i:i + max_chars].strip())
        else:
            chunks.append(current.strip())

    return chunks


async def _insert_chunk(rag, chunk_text: str, label: str) -> tuple:
    global _current_llm_model
    current_model = _current_llm_model
    max_retries = config.build.max_retries
    timeout = config.build.timeout_seconds

    for attempt in range(1, max_retries + 2):
        try:
            _log(f"  插入 {label} (第{attempt}次, 模型={current_model}, 超时{timeout}s)")
            await asyncio.wait_for(rag.ainsert(chunk_text), timeout=timeout)
            return True, rag, current_model
        except asyncio.TimeoutError:
            _log(f"  ⏰ {label} 超时", "WARN")
        except Exception as e:
            _log(f"  ⚠️ {label}: {str(e)[:200]}", "WARN")

        if attempt >= max_retries + 1:
            break

        wait = config.build.retry_delay * (2 ** (attempt - 1))
        _log(f"  等待 {wait}s 重试...")
        await asyncio.sleep(wait)

        try:
            del rag; gc.collect(); await asyncio.sleep(3)
            if attempt == max_retries and current_model != config.models.llm_fallback:
                _log(f"  🔄 降级: {current_model} → {config.models.llm_fallback}", "WARN")
                current_model = config.models.llm_fallback
                _current_llm_model = config.models.llm_fallback
            rag = await _create_rag(model_name=current_model)
        except Exception as e:
            _log(f"  重建失败: {e}", "ERROR")

    return False, rag, current_model


async def process_one_document(doc: dict) -> dict:
    global _current_llm_model
    filename = doc["filename"]
    content = doc["content"]
    start_time = time.time()

    chunks = split_document(content, config.build.max_chunk_chars)
    total = len(chunks)
    if total > 1:
        _log(f"  → 拆分为 {total} 块")

    if not check_ollama_health():
        return {"status": "error", "error": "Ollama 不可达", "chunks": total}

    _log(f"  → 初始化 RAG (模型={_current_llm_model})")
    try:
        rag = await _create_rag()
    except Exception as e:
        return {"status": "error", "error": f"RAG创建失败: {str(e)[:150]}", "chunks": total}

    success_count = 0
    for i, chunk in enumerate(chunks, start=1):
        label = f"{filename}[{i}/{total}]" if total > 1 else filename
        ok, rag, _ = await _insert_chunk(rag, chunk, label)
        if ok:
            success_count += 1
        else:
            _log(f"  ❌ 块{i}失败，中止", "ERROR")
            break
        if i < total:
            await asyncio.sleep(config.build.chunk_sleep)

    try:
        del rag; gc.collect()
    except Exception:
        pass

    elapsed = time.time() - start_time
    if success_count == total:
        _log(f"  ✅ {filename} 完成 ({success_count}/{total}块, {elapsed:.0f}s)")
        return {"status": "success", "char_count": doc["char_count"],
                "chunks": total, "elapsed_sec": round(elapsed, 1)}
    else:
        return {"status": "error", "error": f"{success_count}/{total}块成功",
                "chunks": total, "elapsed_sec": round(elapsed, 1)}


async def build_knowledge_graph(
    documents=None, input_dir=None,
    progress_file="build_progress.json",
    record_file="build_record.json",
    failed_file="build_failed.json",
) -> dict:
    if input_dir is None:
        input_dir = config.processed_dir
    os.makedirs(config.working_dir, exist_ok=True)

    print(); print("=" * 55)
    print("  AcademicMind · 知识图谱批量构建")
    print("=" * 55)
    config.print_summary(); print()

    can_proceed, gpu_msg = check_gpu_memory()
    _log(f"GPU: {gpu_msg}")
    if not can_proceed:
        _log("❌ GPU资源不足", "ERROR"); return {}

    if not check_ollama_health():
        _log("❌ 请先启动 Ollama", "ERROR"); return {}

    if documents is None:
        documents = load_documents(input_dir)
    if not documents:
        _log("没有找到文档", "ERROR"); return {}
    _log(f"共 {len(documents)} 篇文档待处理")

    results = {}
    if os.path.exists(progress_file):
        with open(progress_file, "r", encoding="utf-8") as f:
            results = json.load(f)
        done = sum(1 for v in results.values() if v["status"] == "success")
        _log(f"断点记录: {len(results)}条, 已成功 {done} 篇")

    pending = [d for d in documents
               if results.get(d["filename"], {}).get("status") != "success"]
    if not pending:
        _log("✅ 全部完成！"); return results
    _log(f"待处理: {len(pending)} 篇")

    for idx, doc in enumerate(pending, start=1):
        _log(f"{'─'*50}")
        _log(f"[{idx}/{len(pending)}] {doc['filename']} ({doc['char_count']:,}字符)")
        result = await process_one_document(doc)
        results[doc["filename"]] = result
        with open(progress_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        if idx < len(pending):
            _log(f"休息 {config.build.doc_sleep}s...")
            await asyncio.sleep(config.build.doc_sleep)

    success_list = [k for k, v in results.items() if v["status"] == "success"]
    error_list = [k for k, v in results.items() if v["status"] == "error"]
    print(f"\n{'='*55}")
    print(f"  构建完成: ✅{len(success_list)} 篇  ❌{len(error_list)} 篇")
    print(f"{'='*55}")
    if error_list:
        with open(failed_file, "w", encoding="utf-8") as f:
            json.dump(error_list, f, ensure_ascii=False, indent=2)
        print("失败列表已保存，重新运行即可断点续传")
    with open(record_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    return results
