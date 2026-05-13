#!/usr/bin/env python3
"""
GPU 资源管理工具 - 共享服务器专用

功能：
1. 启动前检查 GPU 显存使用率，超过阈值拒绝运行
2. 运行时监控 GPU 使用情况
3. 限制 Ollama 并发数
4. 设置 CUDA 可见设备

用法：
    # 检查 GPU 状态
    python scripts/gpu_guard.py check

    # 安全运行构建脚本（GPU使用率>70%时拒绝）
    python scripts/gpu_guard.py run -- python src/step2_build_graph.py

    # 强制运行（忽略GPU检查）
    python scripts/gpu_guard.py run --force -- python src/step2_build_graph.py

    # 监控模式：每5秒打印GPU状态
    python scripts/gpu_guard.py monitor
"""

import subprocess
import sys
import os
import time
import argparse
from datetime import datetime


def get_gpu_info():
    """
    获取GPU信息

    返回:
        list[dict]: 每个GPU的详细信息，获取失败返回None
    """
    try:
        result = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,name,memory.used,memory.total,memory.free,"
             "utilization.gpu,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode != 0:
            return None

        gpus = []
        for line in result.stdout.strip().split("\n"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 8:
                gpus.append({
                    "index":        int(parts[0]),
                    "name":         parts[1],
                    "mem_used_mb":  float(parts[2]),
                    "mem_total_mb": float(parts[3]),
                    "mem_free_mb":  float(parts[4]),
                    "gpu_util_pct": float(parts[5]) if parts[5] != "[Not Supported]" else 0,
                    "temp_c":       float(parts[6]) if parts[6] != "[Not Supported]" else 0,
                    "power_w":      parts[7] if parts[7] != "[Not Supported]" else "N/A",
                })
        return gpus
    except FileNotFoundError:
        print("❌ 未找到 nvidia-smi，请确认 NVIDIA 驱动已安装")
        return None
    except Exception as e:
        print(f"❌ GPU 检测失败: {e}")
        return None


def print_gpu_status(gpus):
    """格式化打印 GPU 状态"""
    if not gpus:
        print("无法获取 GPU 信息")
        return

    print(f"\n{'='*70}")
    print(f"  GPU 状态 @ {datetime.now().strftime('%H:%M:%S')}")
    print(f"{'='*70}")
    print(f"{'GPU':<4} {'型号':<20} {'显存使用':<15} {'GPU使用率':<10} {'温度':<8}")
    print(f"{'-'*70}")

    for gpu in gpus:
        mem_str = f"{gpu['mem_used_mb']:.0f}/{gpu['mem_total_mb']:.0f} MB"
        mem_pct = (gpu['mem_used_mb'] / gpu['mem_total_mb']) * 100
        util_str = f"{gpu['gpu_util_pct']:.1f}%"
        temp_str = f"{gpu['temp_c']:.0f}°C"

        # 颜色提示
        if mem_pct < 35:
            flag = "✅"
        elif mem_pct < 50:
            flag = "💡"
        else:
            flag = "🔴"
        print(f"  {flag} GPU{gpu['index']:<2} {gpu['name']:<20} {mem_str:<15} "
              f"{util_str:<10} {temp_str:<8}")

    print(f"{'='*70}\n")


def get_max_memory_pct(gpus):
    """获取所有 GPU 中最大的显存使用率"""
    if not gpus:
        return 100  # 无法检测时保守拒绝
    max_pct = 0
    for gpu in gpus:
        pct = (gpu["mem_used_mb"] / gpu["mem_total_mb"]) * 100
        max_pct = max(max_pct, pct)
    return max_pct


def estimate_model_memory(model_name: str) -> float:
    """
    估算模型需要的显存（MB）
    基于实际 ollama list 中的模型大小
    """
    estimates = {
        "qwen2.5:32b":   19000,
        "qwen2.5:72b":   47000,
        "qwen2.5:7b":    4700,
        "qwen2.5:3b":    1900,
        "qwen2.5:1.5b":  986,
        "qwen3:32b":     20000,
        "deepseek-r1:32b": 19000,
        "deepseek-r1:70b": 42000,
        "deepseek-r1:8b":  5200,
        "deepseek-r1:7b":  4700,
        "qwen3-coder":   18000,
        "bge-m3":        1200,
        "nomic-embed-text": 274,
    }
    model_lower = model_name.lower()
    for key, mem in estimates.items():
        if key in model_lower:
            return mem
    # 模糊匹配：从名称中提取数字
    import re
    match = re.search(r'(\d+\.?\d*)b', model_lower)
    if match:
        size_b = float(match.group(1))
        return size_b * 650  # 粗略估算：每B参数约650MB（含量化）
    return 8000  # 默认 8G


def cmd_check():
    """check 子命令：显示 GPU 状态"""
    gpus = get_gpu_info()
    if gpus:
        print_gpu_status(gpus)
        max_pct = get_max_memory_pct(gpus)
        if max_pct > 70:
            print("🔴 GPU 显存使用率 > 70%，不建议运行任何新任务")
        elif max_pct > 50:
            print(f"⚠️  GPU 显存使用率 {max_pct:.0f}% > 50%，建议使用7B降级模式")
            print(f"   方式: 修改 config.yaml 中 models.llm 为 modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest")
        elif max_pct > 35:
            print("💡 GPU 显存使用率中等，32B模型可用但需注意")
        else:
            print("✅ GPU 空闲充足，放心使用32B模型")
    else:
        print("无法获取GPU信息，但继续运行（非GPU环境？）")


def cmd_run(args):
    """run 子命令：安全检查后运行命令"""
    threshold = args.threshold

    gpus = get_gpu_info()
    if gpus:
        print_gpu_status(gpus)
        max_pct = get_max_memory_pct(gpus)

        if not args.force and max_pct > threshold:
            print(f"🔴 GPU 显存使用率 {max_pct:.1f}% > {threshold}% 阈值，拒绝运行")
            print(f"   提示：使用 --force 强制运行，或等待 GPU 空闲")
            print(f"   提示：使用 --threshold 60 提高阈值")
            print(f"   建议：修改 config.yaml 中 llm 为 7B 模型以降低显存需求")
            sys.exit(1)

        if max_pct > 35:
            print(f"💡 GPU 显存使用率 {max_pct:.0f}%，"
                  f"运行中请注意监控")

    # 设置环境变量
    os.environ.setdefault("OLLAMA_NUM_PARALLEL", "1")

    # 运行命令
    cmd = " ".join(args.command)
    print(f"\n执行: {cmd}")
    print(f"{'─'*50}")

    start = time.time()
    result = subprocess.run(args.command)
    elapsed = time.time() - start

    print(f"{'─'*50}")
    print(f"命令完成，耗时: {elapsed:.0f}s，退出码: {result.returncode}")
    sys.exit(result.returncode)


def cmd_monitor(args):
    """monitor 子命令：持续监控 GPU 状态"""
    interval = args.interval
    print(f"GPU 监控模式（每 {interval}s 刷新，Ctrl+C 退出）")
    try:
        while True:
            # 清屏
            print("\033[2J\033[H", end="")
            gpus = get_gpu_info()
            if gpus:
                print_gpu_status(gpus)
            else:
                print("无法获取 GPU 信息")
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\n监控已停止")


def main():
    parser = argparse.ArgumentParser(
        description="AcademicMind GPU 资源管理工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s check                     查看GPU状态
  %(prog)s run -- python main.py     安全检查后运行
  %(prog)s run --force -- python main.py  强制运行
  %(prog)s monitor --interval 5      每5秒监控GPU
        """,
    )
    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # check 子命令
    subparsers.add_parser("check", help="查看 GPU 状态")

    # run 子命令
    run_parser = subparsers.add_parser("run", help="安全检查后运行命令")
    run_parser.add_argument("--threshold", type=float, default=50,
                            help="GPU 显存使用率上限（默认50%%，32B模型需要约24%%额外空间）")
    run_parser.add_argument("--force", action="store_true",
                            help="强制运行，忽略 GPU 检查")
    run_parser.add_argument("command", nargs=argparse.REMAINDER,
                            help="要运行的命令")

    # monitor 子命令
    mon_parser = subparsers.add_parser("monitor", help="持续监控 GPU")
    mon_parser.add_argument("--interval", type=int, default=5,
                            help="刷新间隔秒数（默认5）")

    args = parser.parse_args()

    if args.command == "check":
        cmd_check()
    elif args.command == "run":
        if not args.command:
            print("❌ 请提供要运行的命令，例如：")
            print("   python scripts/gpu_guard.py run -- python src/step2_build_graph.py")
            sys.exit(1)
        cmd_run(args)
    elif args.command == "monitor":
        cmd_monitor(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
