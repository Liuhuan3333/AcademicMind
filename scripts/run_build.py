#!/usr/bin/env python3
"""
Step 2: 知识图谱批量构建

用法: python scripts/run_build.py
"""

import sys
import os
import asyncio
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from academic_mind.graph.builder import build_knowledge_graph


def main():
    asyncio.run(build_knowledge_graph())


if __name__ == "__main__":
    main()
