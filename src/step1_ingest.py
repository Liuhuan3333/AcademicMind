"""
文档处理Pipeline
功能：批量解析PDF论文，清洗文本，保存处理结果

改进内容：
1. 添加中文兼容判断，避免误杀中文行
2. 添加断行合并逻辑，解决PDF提取后句子被截断的问题
3. 添加参考文献去除功能，减少无效token
4. 修正processing_record.json的保存路径
"""

import fitz  # PyMuPDF，用来解析PDF
import os
import re
import json


def parse_pdf(pdf_path):
    """
    解析单个PDF文件，提取全部文本

    参数:
        pdf_path (str): PDF文件的路径
    返回:
        str: 提取的纯文本内容
    """
    doc = fitz.open(pdf_path)
    full_text = ""

    for page_num in range(doc.page_count):
        page = doc[page_num]
        full_text += page.get_text()

    doc.close()
    return full_text


def remove_references(text):
    """
    去除论文末尾的参考文献部分。
    参考文献对问答没有价值，且会产生大量无效实体，影响LightRAG建图质量。

    参数:
        text (str): 原始文本
    返回:
        str: 去除参考文献后的文本
    """
    ref_patterns = [
        r"\nReferences\n",
        r"\nBIBLIOGRAPHY\n",
        r"\nREFERENCES\n",
        r"\n参考文献\n",
    ]
    for pattern in ref_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            text = text[:match.start()]
            print(f"  已去除参考文献部分（节省 {len(text) - match.start()} 字符）")
            break
    return text


def merge_broken_lines(text):
    """
    合并PDF中被错误断开的行。
    PDF提取时一个完整句子经常被拆成多行，
    例如："This paper proposes\na novel approach" 应该合并为一行。

    判断逻辑：如果上一行末尾不是句子结束符（.?!:），
    说明句子还没结束，和下一行合并。

    参数:
        text (str): 清洗后的文本
    返回:
        str: 合并断行后的文本
    """
    lines = text.split("\n")
    merged = []
    buffer = ""

    for line in lines:
        stripped = line.strip()

        # 遇到空行：把buffer存入结果，重置buffer
        if not stripped:
            if buffer:
                merged.append(buffer)
                buffer = ""
            merged.append("")
            continue

        if buffer:
            # 判断buffer末尾是否是完整句子的结束符
            last_char = buffer.rstrip()[-1]
            if last_char in ".?!:\"'":
                # 句子已结束，把buffer存入，当前行作为新buffer
                merged.append(buffer)
                buffer = stripped
            else:
                # 句子未结束，合并当前行到buffer
                buffer = buffer.rstrip() + " " + stripped
        else:
            buffer = stripped

    # 把最后剩余的buffer存入
    if buffer:
        merged.append(buffer)

    return "\n".join(merged)


def clean_text(text):
    """
    清洗PDF提取的文本，去除噪音。

    清洗步骤：
    1. 替换PDF连字符（ﬁ→fi 等）
    2. 逐行过滤：页码、页眉页脚、控制字符、乱码符号、全大写乱码行、超短行
    3. 去除参考文献部分
    4. 合并断行
    5. 压缩多余空行

    参数:
        text (str): 原始PDF提取文本
    返回:
        str: 清洗后的干净文本
    """
    # ── 第1步：替换常见PDF连字符 ──────────────────────────────
    ligatures = {
        "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff",
        "ﬃ": "ffi", "ﬄ": "ffl",
    }
    for old, new in ligatures.items():
        text = text.replace(old, new)

    # ── 第2步：逐行过滤噪音 ───────────────────────────────────
    lines = text.split("\n")
    cleaned_lines = []

    for line in lines:
        stripped = line.strip()

        # 保留空行，后面统一处理多余空行
        if not stripped:
            cleaned_lines.append("")
            continue

        # 【过滤规则1】跳过孤立页码（整行只有1-4个数字）
        if re.match(r"^\d{1,4}$", stripped):
            continue

        # 【过滤规则2】跳过常见的页眉页脚模式
        if re.match(r"^arXiv:\d+\.\d+", stripped):
            continue

        # 【过滤规则3】跳过包含控制字符的行
        control_chars = sum(
            1 for char in stripped
            if 0 < ord(char) < 32 and char not in ("\t", "\n")
        )
        if control_chars > 0:
            continue

        # 【过滤规则4】跳过包含乱码符号的行
        garbled_markers = ["ª", "«", "»", "€", "Ÿ", "œ"]
        if any(marker in stripped for marker in garbled_markers):
            continue

        # 【过滤规则5】跳过全大写乱码行
        # 只对英文内容超过50%的行做此判断，避免误杀中文行
        english_chars = sum(1 for c in stripped if c.isascii())
        if len(stripped) > 0 and english_chars / len(stripped) > 0.5:
            words = re.findall(r"[a-zA-Z]{2,}", stripped)
            if len(words) > 3:
                upper_only_words = sum(1 for word in words if word.isupper())
                if upper_only_words / len(words) > 0.6:
                    continue

        # 【过滤规则6】跳过无意义的超短行（少于3个字符）
        if len(stripped) < 3:
            continue

        cleaned_lines.append(stripped)

    # ── 第3步：去除参考文献 ───────────────────────────────────
    text = "\n".join(cleaned_lines)
    text = remove_references(text)

    # ── 第4步：合并断行 ───────────────────────────────────────
    text = merge_broken_lines(text)

    # ── 第5步：压缩多余空行（连续3个以上空行压缩为2个）────────
    text = re.sub(r"\n{3,}", "\n\n", text)

    # ── 第6步：去掉首尾空白 ──────────────────────────────────
    text = text.strip()

    return text


def process_papers(input_dir, output_dir):
    """
    批量处理PDF论文：解析 → 清洗 → 保存

    参数:
        input_dir (str):  PDF文件所在目录
        output_dir (str): 清洗后文本的保存目录
    返回:
        dict: 处理结果统计，包含每篇论文的处理信息
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 获取所有PDF文件并排序
    pdf_files = [f for f in os.listdir(input_dir) if f.endswith(".pdf")]
    pdf_files.sort()

    if not pdf_files:
        print(f"警告：在 {input_dir} 中没有找到PDF文件！")
        return {}

    print(f"找到 {len(pdf_files)} 篇PDF论文，开始处理...\n")

    results = {}

    for index, pdf_file in enumerate(pdf_files, start=1):
        pdf_path = os.path.join(input_dir, pdf_file)
        print(f"[{index}/{len(pdf_files)}] 正在处理: {pdf_file}")

        try:
            # 1. 解析PDF
            raw_text = parse_pdf(pdf_path)

            # 2. 清洗文本
            cleaned_text = clean_text(raw_text)

            # 3. 保存清洗后的文本（.pdf → .txt）
            txt_filename = os.path.splitext(pdf_file)[0] + ".txt"
            txt_path = os.path.join(output_dir, txt_filename)
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(cleaned_text)

            # 4. 记录统计信息
            reduction = (1 - len(cleaned_text) / len(raw_text)) * 100
            results[pdf_file] = {
                "raw_chars":     len(raw_text),
                "cleaned_chars": len(cleaned_text),
                "reduction_pct": round(reduction, 1),
                "output_file":   txt_filename,
                "status":        "success",
            }
            print(f"  ✅ 原始: {len(raw_text):,} 字符 → "
                  f"清洗后: {len(cleaned_text):,} 字符 "
                  f"（压缩了 {reduction:.1f}%）\n")

        except Exception as error:
            print(f"  ❌ 处理 {pdf_file} 时出错: {error}\n")
            results[pdf_file] = {
                "status": "error",
                "error":  str(error),
            }

    return results


if __name__ == "__main__":
    from src.config import config
    INPUT_DIR  = config.papers_dir
    OUTPUT_DIR = config.processed_dir

    print("=" * 55)
    print("AcademicMind · 文档处理Pipeline")
    print("=" * 55)

    results = process_papers(INPUT_DIR, OUTPUT_DIR)

    # ── 汇总统计 ──────────────────────────────────────────────
    print("=" * 55)
    print("处理完成！汇总统计：")
    print("=" * 55)

    success_list = [v for v in results.values() if v["status"] == "success"]
    error_list   = [v for v in results.values() if v["status"] == "error"]

    print(f"成功: {len(success_list)} 篇")
    print(f"失败: {len(error_list)} 篇")

    if success_list:
        avg_reduction = sum(v["reduction_pct"] for v in success_list) / len(success_list)
        total_raw     = sum(v["raw_chars"]     for v in success_list)
        total_cleaned = sum(v["cleaned_chars"] for v in success_list)
        print(f"平均压缩率: {avg_reduction:.1f}%")
        print(f"总字符数: {total_raw:,} → {total_cleaned:,}")

    # 打印失败列表
    if error_list:
        print("\n失败详情：")
        for pdf_file, info in results.items():
            if info["status"] == "error":
                print(f"  ❌ {pdf_file}: {info['error']}")

    # ── 保存处理记录（保存在项目根目录，不放在output_dir里）──
    record_path = "processing_record.json"
    with open(record_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n处理记录已保存到: {record_path}")