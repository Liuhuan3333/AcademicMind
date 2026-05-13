"""
批量文档处理Pipeline

功能：批量解析PDF论文 → 清洗文本 → 保存结果
"""

import os
import json
from academic_mind.ingest.parser import parse_pdf
from academic_mind.ingest.cleaner import clean_text
from academic_mind.config import config


def process_papers(input_dir: str = None, output_dir: str = None) -> dict:
    """
    批量处理PDF论文：解析 → 清洗 → 保存

    参数:
        input_dir:  PDF文件所在目录（默认从config读取）
        output_dir: 清洗后文本的保存目录（默认从config读取）
    返回:
        dict: 处理结果统计
    """
    if input_dir is None:
        input_dir = config.papers_dir
    if output_dir is None:
        output_dir = config.processed_dir

    os.makedirs(output_dir, exist_ok=True)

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
            raw_text = parse_pdf(pdf_path)
            cleaned_text = clean_text(raw_text)

            txt_filename = os.path.splitext(pdf_file)[0] + ".txt"
            txt_path = os.path.join(output_dir, txt_filename)
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(cleaned_text)

            reduction = (1 - len(cleaned_text) / len(raw_text)) * 100 if raw_text else 0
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


def print_summary(results: dict):
    """打印处理汇总"""
    success_list = [v for v in results.values() if v["status"] == "success"]
    error_list   = [v for v in results.values() if v["status"] == "error"]

    print("=" * 55)
    print("处理完成！汇总统计：")
    print("=" * 55)
    print(f"成功: {len(success_list)} 篇")
    print(f"失败: {len(error_list)} 篇")

    if success_list:
        avg_reduction = sum(v["reduction_pct"] for v in success_list) / len(success_list)
        total_raw     = sum(v["raw_chars"]     for v in success_list)
        total_cleaned = sum(v["cleaned_chars"] for v in success_list)
        print(f"平均压缩率: {avg_reduction:.1f}%")
        print(f"总字符数: {total_raw:,} → {total_cleaned:,}")

    if error_list:
        print("\n失败详情：")
        for pdf_file, info in results.items():
            if info["status"] == "error":
                print(f"  ❌ {pdf_file}: {info['error']}")
