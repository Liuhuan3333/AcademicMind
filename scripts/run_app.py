#!/usr/bin/env python3
"""
Step 5: 启动 Web 问答界面

用法: python scripts/run_app.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from academic_mind.ui.app import main

if __name__ == "__main__":
    main()
