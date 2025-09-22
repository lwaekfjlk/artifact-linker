#!/usr/bin/env python3
from __future__ import annotations

import random
from typing import Dict, List, Set, Tuple

import networkx as nx

Edge = Tuple[int, int]


def prepare_link_predictor_dataset(
    G: nx.Graph,
    seed: int = 42,
    max_pairs: int = 0,
    balance_ratio: float = 1.0,
) -> Tuple[List[Edge], List[int]]:
    rng = random.Random(seed)
    
    # Extract model and dataset node IDs from graph attributes
    models = [node for node, data in G.nodes(data=True) if data.get("type") == "model"]
    datasets = [node for node, data in G.nodes(data=True) if data.get("type") == "dataset"]
    
    # Prepare positive edges using integer IDs
    pos_edges: Set[Edge] = set()
    for u, v in G.edges():
        u_type = G.nodes[u].get("type")
        v_type = G.nodes[v].get("type")
        # Ensure consistent order (model, dataset)
        if u_type == "model" and v_type == "dataset":
            pos_edges.add((u, v))

    # Sample negative edges
    num_negatives = int(len(pos_edges) * balance_ratio)
    neg_edges: Set[Edge] = set()
    
    if models and datasets:
        while len(neg_edges) < num_negatives:
            model_id = rng.choice(models)
            dataset_id = rng.choice(datasets)
            if (model_id, dataset_id) not in pos_edges:
                neg_edges.add((model_id, dataset_id))

    # Combine, label, and shuffle
    all_edges = list(pos_edges) + list(neg_edges)
    labels = [1] * len(pos_edges) + [0] * len(neg_edges)
    combined = list(zip(all_edges, labels))
    rng.shuffle(combined)

    if combined:
        shuffled_edges, shuffled_labels = zip(*combined)
    else:
        shuffled_edges, shuffled_labels = [], []

    shuffled_edges = list(shuffled_edges)[:max_pairs]
    shuffled_labels = list(shuffled_labels)[:max_pairs]
    return list(shuffled_edges), list(shuffled_labels)


def prepare_attribute_predictor_dataset(
    G: nx.Graph, metric_name: str
) -> Tuple[List[Edge], List[float]]:
    edges_to_predict: List[Edge] = []
    true_metrics: List[float] = []

    for u, v, data in G.edges(data=True):
        if metric_name in data:
            u_type = G.nodes[u].get("type")
            v_type = G.nodes[v].get("type")

            # Ensure consistent (model, dataset) order
            if u_type == "model" and v_type == "dataset":
                edges_to_predict.append((u, v))
                true_metrics.append(float(data[metric_name]))
            elif v_type == "model" and u_type == "dataset":
                edges_to_predict.append((v, u))
                true_metrics.append(float(data[metric_name]))

    if not edges_to_predict:
        print(f"Warning: No edges found with the metric '{metric_name}' in the graph.")

    return edges_to_predict, true_metrics


def prepare_link_ranker_dataset(
    G: nx.Graph, seed: int = 42, candidates_per_dataset: int = 10
) -> Dict[int, Tuple[List[int], List[int]]]:
    """
    Prepare dataset for link ranking: for each dataset, find positive models and negative candidates.
    
    Args:
        G: NetworkX graph with integer node IDs.
        seed: Random seed for negative sampling.
        candidates_per_dataset: Number of negative model candidates per dataset.
        
    Returns:
        Dict mapping dataset_id to (positive_models, negative_candidates) lists.
    """
    import random
    rng = random.Random(seed)
    
    # Get all models and datasets
    models = [n for n, d in G.nodes(data=True) if d.get("type") == "model"]
    datasets = [n for n, d in G.nodes(data=True) if d.get("type") == "dataset"]
    
    ranking_data = {}
    
    for dataset_id in datasets:
        # Find positive models (connected to this dataset)
        positive_models = []
        for neighbor_id in G.neighbors(dataset_id):
            if G.nodes[neighbor_id].get("type") == "model":
                positive_models.append(neighbor_id)
        
        # Sample negative models (not connected to this dataset)
        connected_models = set(positive_models)
        available_negatives = [m for m in models if m not in connected_models]
        
        negative_candidates = rng.sample(
            available_negatives, 
            min(candidates_per_dataset, len(available_negatives))
        )
        
        if positive_models:  # Only include datasets that have positive connections
            ranking_data[dataset_id] = (positive_models, negative_candidates)
    
    return ranking_data


def prepare_attribute_ranker_dataset(
    G: nx.Graph, metric_name: str
) -> List[Tuple[int, int, float]]:
    """
    Prepare dataset for attribute ranking: all positive edges with their metric values.
    
    Args:
        G: NetworkX graph with integer node IDs and edge attributes.
        metric_name: The name of the edge attribute to extract.
        
    Returns:
        List of (model_id, dataset_id, metric_value) tuples for ranking.
    """
    ranking_data = []
    
    for u, v, data in G.edges(data=True):
        if metric_name in data:
            u_type = G.nodes[u].get("type")
            v_type = G.nodes[v].get("type")
            
            # Ensure consistent (model, dataset) order
            if u_type == "model" and v_type == "dataset":
                ranking_data.append((u, v, float(data[metric_name])))
            elif v_type == "model" and u_type == "dataset":
                ranking_data.append((v, u, float(data[metric_name])))
    
    # Sort by metric value (descending order for ranking)
    ranking_data.sort(key=lambda x: x[2], reverse=True)
    
    return ranking_data


def create_safe_filename(model_name: str) -> str:
    """Create a filesystem-safe filename from model name."""
    return model_name.replace("/", "_").replace(":", "_")
