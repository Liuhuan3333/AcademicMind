#!/usr/bin/env python3
"""
Step 4: 运行评估

用法: python scripts/run_evaluate.py
"""

import sys
import os
import asyncio
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from academic_mind.evaluation.runner import run_evaluation


def main():
    print("=" * 70)
    print("  AcademicMind 评估系统")
    print("=" * 70)
    asyncio.run(run_evaluation())
    print("\n评估完成！")


if __name__ == "__main__":
    main()
