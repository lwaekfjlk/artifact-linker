#!/usr/bin/env python3
"""
可视化模型-数据集图的脚本
"""

import json
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from collections import defaultdict, Counter

# 可选的交互式可视化库
try:
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False


def load_graph_data(data_dir: str = "output/artifact_graph_data"):
    """加载图数据"""
    data_path = Path(data_dir)
    
    with open(data_path / "node_metadata.json", "r") as f:
        node_metadata = {int(k): v for k, v in json.load(f).items()}
    
    edges_data = np.load(data_path / "edges.npz")
    edges = edges_data["edges"]
    
    with open(data_path / "edge_metadata.json", "r") as f:
        edge_data = json.load(f)
        edge_metadata = {}
        for key_str, value in edge_data.items():
            node_a, node_b = map(int, key_str.split(","))
            edge_metadata[(node_a, node_b)] = value
    
    print(f"Loaded graph: {len(node_metadata)} nodes, {len(edges)} edges")
    return node_metadata, edges, edge_metadata


def create_networkx_graph(node_metadata, edges, edge_metadata):
    """创建NetworkX图对象"""
    G = nx.Graph()

    for node_id, data in node_metadata.items():
        G.add_node(node_id, **data)
    
    for edge in edges:
        u, v = int(edge[0]), int(edge[1])
        edge_meta = edge_metadata.get((u, v), {})
        G.add_edge(u, v, **edge_meta)

    return G


def plot_basic_statistics(node_metadata, edges, output_dir: str = "output/visualizations"):
    """绘制基本统计图表"""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    # 统计节点类型
    node_types = [data["type"] for data in node_metadata.values()]
    type_counts = Counter(node_types)
    
    # 统计下载量分布
    model_downloads = [data["downloads"] for data in node_metadata.values() if data["type"] == "model"]
    dataset_downloads = [data["downloads"] for data in node_metadata.values() if data["type"] == "dataset"]
    
    # 统计度分布
    node_degrees = defaultdict(int)
    for edge in edges:
        u, v = int(edge[0]), int(edge[1])
        node_degrees[u] += 1
        node_degrees[v] += 1
    
    degree_dist = Counter(node_degrees.values())
    
    # 创建子图
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Model-Dataset Graph Statistics', fontsize=16)
    
    # 1. 节点类型分布
    axes[0, 0].pie(type_counts.values(), labels=type_counts.keys(), autopct='%1.1f%%')
    axes[0, 0].set_title('Node Type Distribution')
    
    # 2. 模型下载量分布
    axes[0, 1].hist(model_downloads, bins=50, alpha=0.7, color='blue')
    axes[0, 1].set_xlabel('Downloads')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].set_title('Model Downloads Distribution')
    axes[0, 1].set_yscale('log')
    
    # 3. 数据集下载量分布
    axes[1, 0].hist(dataset_downloads, bins=50, alpha=0.7, color='green')
    axes[1, 0].set_xlabel('Downloads')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].set_title('Dataset Downloads Distribution')
    axes[1, 0].set_yscale('log')
    
    # 4. 度分布
    degrees = list(degree_dist.keys())
    counts = list(degree_dist.values())
    axes[1, 1].loglog(degrees, counts, 'bo-', alpha=0.7)
    axes[1, 1].set_xlabel('Degree')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].set_title('Degree Distribution (Log-Log)')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path / "graph_statistics.png", dpi=300, bbox_inches='tight')
    print(f"Saved statistics to {output_path}/graph_statistics.png")
    
    return fig


def plot_network_layout(G, node_metadata, output_dir: str = "output/visualizations", 
                       max_nodes: int = 500):
    """绘制网络布局图"""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    # 如果节点太多，进行采样
    if len(G.nodes()) > max_nodes:
        print(f"Sampling {max_nodes} nodes from {len(G.nodes())} total nodes")
        degrees = dict(G.degree())
        top_nodes = sorted(degrees.keys(), key=lambda x: degrees[x], reverse=True)[:max_nodes]
        G_sub = G.subgraph(top_nodes).copy()
    else:
        G_sub = G
    
    # 计算布局
    pos = nx.spring_layout(G_sub, k=1, iterations=50)
    
    # 分离模型和数据集节点
    model_nodes = [n for n in G_sub.nodes() if node_metadata[n]["type"] == "model"]
    dataset_nodes = [n for n in G_sub.nodes() if node_metadata[n]["type"] == "dataset"]
    
    # 创建图
    plt.figure(figsize=(16, 12))
    
    # 绘制边
    nx.draw_networkx_edges(G_sub, pos, alpha=0.3, width=0.5, edge_color='gray')
    
    # 绘制节点
    nx.draw_networkx_nodes(G_sub, pos, nodelist=model_nodes, 
                          node_color='lightblue', node_size=100, alpha=0.8, label='Models')
    nx.draw_networkx_nodes(G_sub, pos, nodelist=dataset_nodes, 
                          node_color='lightcoral', node_size=100, alpha=0.8, label='Datasets')
    
    plt.title(f'Model-Dataset Graph Network Layout\n'
              f'{len(model_nodes)} models, {len(dataset_nodes)} datasets, {G_sub.number_of_edges()} edges')
    plt.legend()
    plt.axis('off')
    
    # 保存图
    plt.savefig(output_path / "network_layout.png", dpi=300, bbox_inches='tight')
    print(f"Saved network layout to {output_path}/network_layout.png")
    
    return plt.gcf()


def create_interactive_plot(node_metadata, edges, edge_metadata, output_dir: str = "output/visualizations"):
    """创建交互式可视化"""
    if not PLOTLY_AVAILABLE:
        print("Plotly not available. Skipping interactive plot.")
        return None
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    # 创建NetworkX图用于布局计算
    G = create_networkx_graph(node_metadata, edges, edge_metadata)
    
    # 采样节点（如果太多）
    if len(G.nodes()) > 1000:
        degrees = dict(G.degree())
        top_nodes = sorted(degrees.keys(), key=lambda x: degrees[x], reverse=True)[:1000]
        G = G.subgraph(top_nodes).copy()
    
    pos = nx.spring_layout(G, k=1, iterations=50)
    
    # 准备边数据
    edge_trace = go.Scatter(x=[], y=[], mode='lines', line=dict(width=0.5, color='gray'),
                           hoverinfo='none', showlegend=False)
    
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_trace['x'] += (x0, x1, None)
        edge_trace['y'] += (y0, y1, None)
    
    # 准备节点数据
    node_trace = go.Scatter(x=[], y=[], mode='markers', text=[], 
                           marker=dict(size=[], color=[], colorscale='Viridis'),
                           hovertemplate='<b>%{text}</b><br>Type: %{customdata[0]}<br>Downloads: %{customdata[1]}<extra></extra>')
    
    node_colors = []
    node_info = []
    
    for node in G.nodes():
        x, y = pos[node]
        node_data = node_metadata[node]
        name = node_data["name"]
        node_type = node_data["type"]
        downloads = node_data["downloads"]
        
        node_trace['x'] += (x,)
        node_trace['y'] += (y,)
        node_trace['text'] += (name[:20] + "..." if len(name) > 20 else name,)
        
        # 颜色编码：模型=0, 数据集=1
        color = 0 if node_type == "model" else 1
        node_colors.append(color)
        
        # 节点大小基于度数
        size = max(5, min(20, G.degree(node) * 2))
        node_trace['marker']['size'] += (size,)
        
        node_info.append([node_type, downloads])
    
    node_trace['marker']['color'] = node_colors
    node_trace['customdata'] = node_info
    
    # 创建图形
    fig = go.Figure(data=[edge_trace, node_trace],
                   layout=go.Layout(
                       title='Interactive Model-Dataset Graph',
                       titlefont_size=16,
                       showlegend=False,
                       hovermode='closest',
                       margin=dict(b=20,l=5,r=5,t=40),
                       xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                       yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                       plot_bgcolor='white'
                   ))
    
    # 保存交互式图
    html_file = output_path / "interactive_graph.html"
    fig.write_html(str(html_file))
    print(f"Saved interactive plot to {html_file}")
    
    return fig


def main():
    parser = argparse.ArgumentParser(description="Visualize model-dataset graph")
    parser.add_argument("--data-dir", default="output/artifact_graph_data", 
                       help="Directory containing graph data")
    parser.add_argument("--output-dir", default="output/visualizations", 
                       help="Output directory for visualizations")
    parser.add_argument("--max-nodes", type=int, default=500,
                       help="Maximum nodes to show in network layout")
    parser.add_argument("--skip-interactive", action="store_true",
                       help="Skip interactive visualizations")
    
    args = parser.parse_args()
    
    # 加载数据
    print("Loading graph data...")
    node_metadata, edges, edge_metadata = load_graph_data(args.data_dir)
    
    # 创建NetworkX图
    G = create_networkx_graph(node_metadata, edges, edge_metadata)
    
    # 基本统计图表
    print("Creating basic statistics plots...")
    plot_basic_statistics(node_metadata, edges, args.output_dir)
    
    # 网络布局图
    print("Creating network layout plot...")
    plot_network_layout(G, node_metadata, args.output_dir, args.max_nodes)
    
    # 交互式可视化
    if not args.skip_interactive and PLOTLY_AVAILABLE:
        print("Creating interactive plot...")
        create_interactive_plot(node_metadata, edges, edge_metadata, args.output_dir)
    
    print(f"\nVisualization completed! Check {args.output_dir} for output files.")
    print("Generated files:")
    print("  - graph_statistics.png: Basic statistics and distributions")
    print("  - network_layout.png: Network layout visualization")
    if PLOTLY_AVAILABLE and not args.skip_interactive:
        print("  - interactive_graph.html: Interactive network plot")


if __name__ == "__main__":
    main()