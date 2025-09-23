import json
from pathlib import Path
from typing import Dict, Optional, Tuple, List, Any

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data


def _load_graph_raw_data(graph_data_dir: str) -> Tuple[Dict, np.ndarray, Dict]:
    data_path = Path(graph_data_dir)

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

    return node_metadata, edges, edge_metadata


def load_nx_graph(
    graph_data_dir: str = "output/artifact_graph_data",
) -> Tuple[nx.Graph, Dict, Dict]:
    node_metadata, edges, edge_metadata = _load_graph_raw_data(graph_data_dir)

    #filtered_edges, normalized_edge_metadata = _filter_and_normalize_edges(
    #    edges, edge_metadata
    #)
    filtered_edges = edges
    normalized_edge_metadata = edge_metadata

    G = nx.Graph()

    int_node_metadata = {int(k): v for k, v in node_metadata.items()}
    for node_id, data in int_node_metadata.items():
        G.add_node(node_id, **data)

    for u, v in filtered_edges:
        edge_meta = normalized_edge_metadata.get((u, v), {})
        metrics = edge_meta.get("metrics", {})
        G.add_edge(u, v, **metrics)

    print(
        f"Loaded NetworkX graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges (after filtering)"
    )
    return G, int_node_metadata, normalized_edge_metadata


def load_pyg_graph(
    graph_data_dir: str = "output/artifact_graph_data",
    metric_key: Optional[str] = None,
) -> Tuple[Data, Dict]:
    data_path = Path(graph_data_dir)
    node_metadata, edges, edge_metadata = _load_graph_raw_data(graph_data_dir)

    # Load embeddings
    embedding_file = data_path / "node_embeddings.npz"
    if not embedding_file.exists():
        raise FileNotFoundError(f"Embedding file not found: {embedding_file}")
    node_embeddings = np.load(embedding_file)["embeddings"]

    num_nodes = len(node_metadata)

    # Create node features from embeddings
    x = torch.from_numpy(node_embeddings).float()

    # Create edges
    edge_index = []
    edge_attr = []

    for edge in edges:
        node_a, node_b = int(edge[0]), int(edge[1])

        edge_meta = edge_metadata.get((node_a, node_b), {})
        metrics = edge_meta.get("metrics", {})

        if metric_key is not None:
            metric_value = metrics.get(metric_key)
        else:
            metric_value = next(iter(metrics.values()), None) if metrics else None

        if metric_value is not None:
            val = float(metric_value)
            val = val / 100 if val > 1 else val

            edge_index.extend([[node_a, node_b], [node_b, node_a]])
            edge_attr.extend([val, val])

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    pyg_data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
    )

    print(f"Loaded PyG graph: {num_nodes} nodes, {edge_index.shape[1]} edges")
    return pyg_data, node_metadata
