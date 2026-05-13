"""
知识图谱可视化
功能：读取LightRAG生成的graphml文件，用NetworkX绘制知识图谱
"""

import networkx as nx
import matplotlib.pyplot as plt
import os
import json

from src.config import config

# 配置matplotlib支持中文显示
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

GRAPH_FILE = config.graph_file
OUTPUT_DIR = config.processed_dir
TOP_K = 40


def load_graph(graph_file):
    """
    读取graphml格式的知识图谱文件

    参数:
        graph_file (str): graphml文件路径
    返回:
        nx.DiGraph: 有向图对象
    """
    if not os.path.exists(graph_file):
        raise FileNotFoundError(f"知识图谱文件不存在: {graph_file}")

    graph = nx.read_graphml(graph_file)
    print(f"知识图谱加载成功！")
    print(f"  节点数（实体）: {graph.number_of_nodes()}")
    print(f"  边数（关系）: {graph.number_of_edges()}")
    return graph


def get_top_k_nodes(graph, top_k):
    """
    获取连接数最多的前K个节点（度最高的实体）

    参数:
        graph (nx.DiGraph): 知识图谱
        top_k (int): 取前K个
    返回:
        list: 节点ID列表
    """
    # 计算每个节点的度（入度 + 出度）
    degree_dict = dict(graph.degree())
    # 按度从大到小排序
    sorted_nodes = sorted(degree_dict.items(), key=lambda item: item[1], reverse=True)
    # 取前K个
    top_nodes = [node_id for node_id, degree in sorted_nodes[:top_k]]

    print(f"\n连接数最多的前{top_k}个实体：")
    for index, (node_id, degree) in enumerate(sorted_nodes[:top_k], start=1):
        # 尝试获取节点的名称属性，如果没有就用ID
        node_data = graph.nodes[node_id]
        label = node_data.get("label", node_id) if node_data else node_id
        print(f"  {index}. {label} (连接数: {degree})")

    return top_nodes


def draw_subgraph(graph, top_nodes, output_path):
    """
    绘制核心子图（只包含连接最多的节点及其邻居）

    参数:
        graph (nx.DiGraph): 完整知识图谱
        top_nodes (list): 核心节点ID列表
        output_path (str): 图片保存路径
    """
    # 提取子图：只保留核心节点和它们之间的边
    subgraph = graph.subgraph(top_nodes).copy()

    print(f"\n子图统计：")
    print(f"  节点数: {subgraph.number_of_nodes()}")
    print(f"  边数: {subgraph.number_of_edges()}")

    # 准备节点标签（实体名称）
    labels = {}
    for node_id in subgraph.nodes():
        node_data = subgraph.nodes[node_id]
        label = node_data.get("label", node_id) if node_data else node_id
        # 截断过长的标签
        if len(label) > 20:
            label = label[:18] + "..."
        labels[node_id] = label

    # 计算节点大小（连接数越多，圆圈越大）
    degrees = dict(subgraph.degree())
    node_sizes = [degrees[node] * 80 + 200 for node in subgraph.nodes()]

    # 计算布局（spring布局：像弹簧一样自动排列，让连接紧密的节点靠近）
    print("正在计算布局（可能需要几十秒）...")
    pos = nx.spring_layout(subgraph, k=2.5, iterations=50, seed=42)

    # 创建画布
    plt.figure(figsize=(20, 16))

    # 画边（关系连线）
    nx.draw_networkx_edges(
        subgraph, pos,
        alpha=0.3,              # 透明度（0-1，越小越淡）
        edge_color="gray",
        arrows=True,            # 显示箭头（表示关系方向）
        arrowsize=10,
        width=0.8,
    )

    # 画节点（实体圆圈）
    nx.draw_networkx_nodes(
        subgraph, pos,
        node_size=node_sizes,
        node_color="lightblue",
        edgecolors="steelblue",
        linewidths=1.5,
        alpha=0.9,
    )

    # 画标签（实体名称）
    nx.draw_networkx_labels(
        subgraph, pos,
        labels=labels,
        font_size=7,
        font_weight="bold",
    )

    # 设置标题
    plt.title(
        "AcademicMind Knowledge Graph - Top Entities",
        fontsize=18,
        fontweight="bold",
        pad=20,
    )

    # 去掉坐标轴
    plt.axis("off")

    # 保存图片
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n知识图谱可视化已保存到: {output_path}")


def print_graph_stats(graph):
    """
    打印知识图谱的统计信息

    参数:
        graph (nx.DiGraph): 知识图谱
    """
    print("\n" + "=" * 50)
    print("知识图谱统计信息")
    print("=" * 50)

    # 节点类型分布
    entity_types = {}
    for node_id in graph.nodes():
        node_data = graph.nodes[node_id]
        entity_type = node_data.get("entity_type", "unknown") if node_data else "unknown"
        entity_types[entity_type] = entity_types.get(entity_type, 0) + 1

    print(f"实体类型分布:")
    for entity_type, count in sorted(entity_types.items(), key=lambda x: x[1], reverse=True):
        print(f"  {entity_type}: {count}")

    # 保存统计信息到JSON
    stats = {
        "total_nodes": graph.number_of_nodes(),
        "total_edges": graph.number_of_edges(),
        "entity_types": entity_types,
    }
    return stats


def main():
    # 1. 加载知识图谱
    print("正在加载知识图谱...")
    graph = load_graph(GRAPH_FILE)

    # 2. 打印统计信息
    stats = print_graph_stats(graph)

    # 3. 获取核心节点
    top_nodes = get_top_k_nodes(graph, TOP_K)

    # 4. 绘制可视化
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, "knowledge_graph_visualization.png")
    draw_subgraph(graph, top_nodes, output_path)

    # 5. 保存统计信息
    stats_path = os.path.join(OUTPUT_DIR, "graph_stats.json")
    with open(stats_path, "w", encoding="utf-8") as file:
        json.dump(stats, file, ensure_ascii=False, indent=2)
    print(f"统计信息已保存到: {stats_path}")


if __name__ == "__main__":
    main()