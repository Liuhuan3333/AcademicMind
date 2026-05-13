#!/usr/bin/env python3
"""
Step 1: PDF 解析 & 文本清洗

用法: python scripts/run_ingest.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from academic_mind.ingest.pipeline import process_papers, print_summary
from academic_mind.config import config


def main():
    print("=" * 55)
    print("  AcademicMind · 文档处理 Pipeline")
    print("=" * 55)

    results = process_papers()
    print_summary(results)

    # 保存记录
    import json
    record_path = "processing_record.json"
    with open(record_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n处理记录已保存: {record_path}")


if __name__ == "__main__":
    main()
