#!/usr/bin/env python3
"""
Step 3: 知识图谱可视化

用法: python scripts/run_visualize.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from academic_mind.graph.visualizer import visualize


def main():
    print("=" * 55)
    print("  AcademicMind · 知识图谱可视化")
    print("=" * 55)
    visualize()


if __name__ == "__main__":
    main()
