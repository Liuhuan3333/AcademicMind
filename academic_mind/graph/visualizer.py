"""
知识图谱可视化

读取 LightRAG 生成的 GraphML 文件，用 NetworkX + Matplotlib 绘制知识图谱
"""

import os
import json
import networkx as nx
import matplotlib.pyplot as plt

from academic_mind.config import config

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_graph(graph_file: str = None) -> nx.DiGraph:
    """读取 graphml 知识图谱文件"""
    if graph_file is None:
        graph_file = config.graph_file
    if not os.path.exists(graph_file):
        raise FileNotFoundError(f"知识图谱文件不存在: {graph_file}")
    graph = nx.read_graphml(graph_file)
    print(f"知识图谱加载成功！节点: {graph.number_of_nodes()}, 边: {graph.number_of_edges()}")
    return graph


def get_top_nodes(graph: nx.DiGraph, top_k: int = 40) -> list:
    """获取连接数最多的前K个节点"""
    degree_dict = dict(graph.degree())
    sorted_nodes = sorted(degree_dict.items(), key=lambda x: x[1], reverse=True)
    top_nodes = [node_id for node_id, _ in sorted_nodes[:top_k]]

    print(f"\n连接数最多的前{top_k}个实体：")
    for i, (node_id, degree) in enumerate(sorted_nodes[:top_k], start=1):
        node_data = graph.nodes[node_id]
        label = node_data.get("label", node_id) if node_data else node_id
        print(f"  {i}. {label} (连接数: {degree})")

    return top_nodes


def draw_subgraph(graph: nx.DiGraph, top_nodes: list, output_path: str):
    """绘制核心子图"""
    subgraph = graph.subgraph(top_nodes).copy()
    print(f"\n子图: {subgraph.number_of_nodes()} 节点, {subgraph.number_of_edges()} 边")

    # 节点标签
    labels = {}
    for node_id in subgraph.nodes():
        node_data = subgraph.nodes[node_id]
        label = node_data.get("label", node_id) if node_data else node_id
        labels[node_id] = label[:18] + "..." if len(label) > 20 else label

    # 节点大小（度越高越大）
    degrees = dict(subgraph.degree())
    node_sizes = [degrees[node] * 80 + 200 for node in subgraph.nodes()]

    print("计算布局中...")
    pos = nx.spring_layout(subgraph, k=2.5, iterations=50, seed=42)

    plt.figure(figsize=(20, 16))
    nx.draw_networkx_edges(subgraph, pos, alpha=0.3, edge_color="gray",
                           arrows=True, arrowsize=10, width=0.8)
    nx.draw_networkx_nodes(subgraph, pos, node_size=node_sizes,
                           node_color="lightblue", edgecolors="steelblue",
                           linewidths=1.5, alpha=0.9)
    nx.draw_networkx_labels(subgraph, pos, labels=labels,
                            font_size=7, font_weight="bold")

    plt.title("AcademicMind Knowledge Graph - Top Entities",
              fontsize=18, fontweight="bold", pad=20)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"可视化已保存: {output_path}")


def get_graph_stats(graph: nx.DiGraph) -> dict:
    """统计知识图谱信息"""
    entity_types = {}
    for node_id in graph.nodes():
        node_data = graph.nodes[node_id]
        etype = node_data.get("entity_type", "unknown") if node_data else "unknown"
        entity_types[etype] = entity_types.get(etype, 0) + 1

    print(f"\n实体类型分布:")
    for etype, count in sorted(entity_types.items(), key=lambda x: x[1], reverse=True):
        print(f"  {etype}: {count}")

    return {
        "total_nodes": graph.number_of_nodes(),
        "total_edges": graph.number_of_edges(),
        "entity_types": entity_types,
    }


def visualize(
    graph_file: str = None,
    output_dir: str = None,
    top_k: int = 40,
):
    """
    知识图谱可视化主入口

    参数:
        graph_file:  图谱文件路径
        output_dir:  输出目录
        top_k:       展示前K个核心实体
    """
    if output_dir is None:
        output_dir = config.processed_dir
    os.makedirs(output_dir, exist_ok=True)

    graph = load_graph(graph_file)
    stats = get_graph_stats(graph)
    top_nodes = get_top_nodes(graph, top_k)

    vis_path = os.path.join(output_dir, "knowledge_graph_visualization.png")
    draw_subgraph(graph, top_nodes, vis_path)

    stats_path = os.path.join(output_dir, "graph_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"统计信息已保存: {stats_path}")
