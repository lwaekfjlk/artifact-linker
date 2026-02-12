#!/usr/bin/env python3
"""
Step 7a: Transductive graph splitting for link prediction.

- Uses edge_metadata_normalized.json (edges with metric values only)
- Val/Test edges must have non-empty metrics
- Train edges can have empty metrics
- Negative samples are generated dynamically (full negative)
- Saves per-split edge_metadata_normalized.json so downstream code can read directly
"""
import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np

sys.path.append(str(Path(__file__).parent.parent))
from artifact_graph.utils.graph_builder import load_nx_graph


def load_normalized_edge_metadata(input_dir: Path) -> Dict[str, dict]:
    """
    Load the full normalized edge metadata.

    Returns:
        Raw dict keyed by "u,v" string with full edge info (model_id, dataset_id, metrics, ...).
    """
    edge_file = input_dir / "edge_metadata_normalized.json"
    with open(edge_file) as f:
        return json.load(f)


def separate_edges_by_metrics(
    edge_metadata: Dict[str, dict],
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """
    Separate edges by whether they have non-empty metrics.

    Returns:
        edges_with_metrics: Edges that have non-empty metrics (for val/test)
        edges_no_metrics: Edges with empty metrics (train only)
    """
    edges_with_metrics = []
    edges_no_metrics = []

    for edge_key, edge_info in edge_metadata.items():
        u, v = map(int, edge_key.split(","))
        metrics = edge_info.get("metrics", {})

        if metrics:  # Has non-empty metrics
            edges_with_metrics.append((u, v))
        else:
            edges_no_metrics.append((u, v))

    return edges_with_metrics, edges_no_metrics


def _normalize_model_dataset_edge(u: int, v: int, node_metadata: Dict) -> Tuple[int, int] | None:
    """Normalize edge direction to (model_id, dataset_id)."""
    u_meta = node_metadata.get(u, node_metadata.get(str(u), {}))
    v_meta = node_metadata.get(v, node_metadata.get(str(v), {}))
    u_type = u_meta.get("type")
    v_type = v_meta.get("type")
    if u_type == "model" and v_type == "dataset":
        return u, v
    if u_type == "dataset" and v_type == "model":
        return v, u
    return None


def _build_dataset_degree_map(
    node_metadata: Dict,
    all_edges: List[Tuple[int, int]],
) -> Dict[int, int]:
    """Count per-dataset degree on the full observed graph edge list."""
    degree: Dict[int, int] = {}
    for u, v in all_edges:
        normalized = _normalize_model_dataset_edge(u, v, node_metadata)
        if normalized is None:
            continue
        _, dataset_id = normalized
        degree[dataset_id] = degree.get(dataset_id, 0) + 1
    return degree


def _assign_by_ratio(items: List[Tuple[int, int]], val_ratio: float, test_ratio: float) -> Tuple[List, List, List]:
    """Split a list into train/val/test by ratios after shuffling."""
    n = len(items)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    test_items = items[:n_test]
    val_items = items[n_test:n_test + n_val]
    train_items = items[n_test + n_val:]
    return train_items, val_items, test_items


def _bucket_index(value: int, boundaries: np.ndarray) -> int:
    """Map degree value into a quantile bucket index."""
    if len(boundaries) < 2:
        return 0
    for i in range(len(boundaries) - 1):
        lo = boundaries[i]
        hi = boundaries[i + 1]
        if i == len(boundaries) - 2:
            if value >= lo and value <= hi:
                return i
        elif value >= lo and value < hi:
            return i
    return max(0, len(boundaries) - 2)


def _build_train_node_degree(
    train_metric_edges: List[Tuple[int, int]],
    train_no_metric_edges: List[Tuple[int, int]],
    node_metadata: Dict,
) -> Counter:
    """Count node degree within train split for model/dataset edges only."""
    degree: Counter = Counter()
    for u, v in train_metric_edges + train_no_metric_edges:
        normalized = _normalize_model_dataset_edge(u, v, node_metadata)
        if normalized is None:
            continue
        model_id, dataset_id = normalized
        degree[model_id] += 1
        degree[dataset_id] += 1
    return degree


def _is_both_seen_in_train(
    edge: Tuple[int, int],
    train_degree: Counter,
    node_metadata: Dict,
) -> bool:
    """Check whether both endpoints of an edge already appear in train."""
    normalized = _normalize_model_dataset_edge(edge[0], edge[1], node_metadata)
    if normalized is None:
        return False
    model_id, dataset_id = normalized
    return train_degree[model_id] > 0 and train_degree[dataset_id] > 0


def _can_move_train_edge_to_test(
    edge: Tuple[int, int],
    train_degree: Counter,
    node_metadata: Dict,
) -> bool:
    """Check whether removing this train edge keeps both endpoints seen in train."""
    normalized = _normalize_model_dataset_edge(edge[0], edge[1], node_metadata)
    if normalized is None:
        return False
    model_id, dataset_id = normalized
    return train_degree[model_id] > 1 and train_degree[dataset_id] > 1


def _update_train_degree(
    train_degree: Counter,
    edge: Tuple[int, int],
    node_metadata: Dict,
    delta: int,
) -> None:
    """Apply +/- 1 degree update for a normalized model-dataset edge."""
    normalized = _normalize_model_dataset_edge(edge[0], edge[1], node_metadata)
    if normalized is None:
        return
    model_id, dataset_id = normalized
    train_degree[model_id] += delta
    train_degree[dataset_id] += delta


def _enforce_both_seen_in_test(
    train_metric_edges: List[Tuple[int, int]],
    train_no_metric_edges: List[Tuple[int, int]],
    test_edges: List[Tuple[int, int]],
    node_metadata: Dict,
    seed: int,
) -> Dict[str, int]:
    """
    Repair test split so each test edge has both endpoints seen in train.

    Strategy:
    - Move invalid test edge into train
    - Swap out one eligible train-metric edge back to test
    """
    rng = random.Random(seed + 17)
    train_degree = _build_train_node_degree(train_metric_edges, train_no_metric_edges, node_metadata)
    invalid_edges = [e for e in test_edges if not _is_both_seen_in_train(e, train_degree, node_metadata)]
    initial_invalid = len(invalid_edges)
    repaired = 0
    dropped = 0

    for bad_edge in invalid_edges:
        try:
            test_edges.remove(bad_edge)
        except ValueError:
            continue
        train_metric_edges.append(bad_edge)
        _update_train_degree(train_degree, bad_edge, node_metadata, +1)

        candidate_indices = list(range(len(train_metric_edges)))
        rng.shuffle(candidate_indices)
        swapped = False
        for idx in candidate_indices:
            candidate = train_metric_edges[idx]
            if candidate == bad_edge:
                continue
            if not _can_move_train_edge_to_test(candidate, train_degree, node_metadata):
                continue
            train_metric_edges.pop(idx)
            _update_train_degree(train_degree, candidate, node_metadata, -1)
            test_edges.append(candidate)
            repaired += 1
            swapped = True
            break

        if not swapped:
            dropped += 1

    return {
        "initial_invalid_test_edges": initial_invalid,
        "repaired_by_swap": repaired,
        "dropped_from_test": dropped,
        "final_test_edges": len(test_edges),
    }


def split_edges(
    edges_with_metrics: List[Tuple[int, int]],
    edges_no_metrics: List[Tuple[int, int]],
    node_metadata: Dict,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    seed: int = 42,
    stratify_by_dataset_degree: bool = False,
    degree_bins: int = 4,
    enforce_both_seen_in_test: bool = False,
) -> Tuple[List, List, List, Dict[str, int]]:
    """
    Split edges into train/val/test.
    
    Val and Test only come from edges_with_metrics.
    Train includes remaining edges_with_metrics + all edges_no_metrics.
    """
    random.seed(seed)
    edges_with_metrics = list(edges_with_metrics)
    train_edges_from_metrics: List[Tuple[int, int]] = []
    val_edges: List[Tuple[int, int]] = []
    test_edges: List[Tuple[int, int]] = []

    if not stratify_by_dataset_degree:
        random.shuffle(edges_with_metrics)
        train_edges_from_metrics, val_edges, test_edges = _assign_by_ratio(
            edges_with_metrics, val_ratio, test_ratio
        )
    else:
        all_edges = edges_with_metrics + list(edges_no_metrics)
        dataset_degree = _build_dataset_degree_map(node_metadata, all_edges)
        edge_degrees = []
        for u, v in edges_with_metrics:
            normalized = _normalize_model_dataset_edge(u, v, node_metadata)
            if normalized is None:
                edge_degrees.append(0)
                continue
            _, dataset_id = normalized
            edge_degrees.append(dataset_degree.get(dataset_id, 0))

        if not edge_degrees:
            random.shuffle(edges_with_metrics)
            train_edges_from_metrics, val_edges, test_edges = _assign_by_ratio(
                edges_with_metrics, val_ratio, test_ratio
            )
        else:
            quantiles = np.linspace(0.0, 1.0, max(2, degree_bins + 1))
            boundaries = np.quantile(np.array(edge_degrees, dtype=float), quantiles)
            boundaries = np.unique(boundaries)
            num_buckets = max(1, len(boundaries) - 1)
            buckets: List[List[Tuple[int, int]]] = [[] for _ in range(num_buckets)]

            for edge, deg in zip(edges_with_metrics, edge_degrees):
                idx = _bucket_index(deg, boundaries)
                buckets[idx].append(edge)

            for bucket in buckets:
                random.shuffle(bucket)
                train_b, val_b, test_b = _assign_by_ratio(bucket, val_ratio, test_ratio)
                train_edges_from_metrics.extend(train_b)
                val_edges.extend(val_b)
                test_edges.extend(test_b)
    
    # Train includes edges without metrics too
    train_edges = train_edges_from_metrics + list(edges_no_metrics)
    random.shuffle(train_edges)

    repair_stats = {
        "initial_invalid_test_edges": 0,
        "repaired_by_swap": 0,
        "dropped_from_test": 0,
        "final_test_edges": len(test_edges),
    }

    if enforce_both_seen_in_test:
        repair_stats = _enforce_both_seen_in_test(
            train_edges_from_metrics,
            list(edges_no_metrics),
            test_edges,
            node_metadata,
            seed,
        )
        train_edges = train_edges_from_metrics + list(edges_no_metrics)
        random.shuffle(train_edges)

    return train_edges, val_edges, test_edges, repair_stats


def extract_split_edge_metadata(
    pos_edges: List[Tuple[int, int]],
    full_metadata: Dict[str, dict],
) -> Dict[str, dict]:
    """
    Extract the subset of normalized edge metadata for a given set of edges.

    Args:
        pos_edges: List of (u, v) tuples for this split.
        full_metadata: Full normalized edge metadata keyed by "u,v".

    Returns:
        Dict keyed by "u,v" with the metadata for edges in this split.
    """
    split_meta = {}
    for u, v in pos_edges:
        key = f"{u},{v}"
        if key in full_metadata:
            split_meta[key] = full_metadata[key]
        else:
            # Try reversed direction
            key_rev = f"{v},{u}"
            if key_rev in full_metadata:
                split_meta[key_rev] = full_metadata[key_rev]
    return split_meta


def _save_node_embeddings(input_dir: Path, output_dir: Path, num_nodes: int, seed: int):
    """Save node embeddings to split root so splits are self-contained.

    Copies real embeddings from input_dir and generates random embeddings.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Copy real embeddings and detect dimension
    src = input_dir / "node_embeddings_voyage.npy"
    dst = output_dir / "node_embeddings_voyage.npy"
    emb_dim = 1024  # default fallback
    if src.exists():
        shutil.copy2(src, dst)
        arr = np.load(dst, allow_pickle=False)
        if hasattr(arr.dtype, "names") and arr.dtype.names and "embedding" in arr.dtype.names:
            emb_dim = arr["embedding"].shape[1]
        else:
            emb_dim = arr.shape[1]
        print(f"   Copied real embeddings → {dst} (dim={emb_dim})")
    else:
        print(f"   ⚠️ Real embeddings not found at {src}, skipping")

    # Generate random embeddings with SAME dimension as real embeddings
    rng = np.random.RandomState(seed)
    random_emb = rng.randn(num_nodes, emb_dim).astype(np.float32)
    random_dst = output_dir / "node_embeddings_random.npy"
    np.save(random_dst, random_emb)
    print(f"   Generated random embeddings → {random_dst} (dim={emb_dim}, seed={seed})")


def save_split(
    split_dir: Path,
    message_edges: np.ndarray,
    pos_edges: List[Tuple[int, int]],
    node_metadata: Dict,
    edge_metadata: Dict[str, dict],
):
    """Save a split with edges, node metadata, and edge metadata."""
    split_dir.mkdir(parents=True, exist_ok=True)
    
    # Message-passing edges (undirected)
    np.savez(split_dir / "edges.npz", edges=message_edges)
    
    # Positive edges for this split
    pos_arr = np.array(pos_edges, dtype=np.int32).T
    np.savez(split_dir / "pos_edges.npz", edges=pos_arr)
    
    # Node metadata
    with open(split_dir / "node_metadata.json", "w") as f:
        json.dump(node_metadata, f, indent=2)

    # Edge metadata (normalized, only for this split's pos_edges)
    with open(split_dir / "edge_metadata_normalized.json", "w") as f:
        json.dump(edge_metadata, f, indent=2)

    # Count edges with actual metrics
    n_with_metrics = sum(1 for v in edge_metadata.values() if v.get("metrics"))
    return {"num_pos": len(pos_edges), "num_with_metrics": n_with_metrics}


def main():
    parser = argparse.ArgumentParser(description="Transductive graph split for link prediction")
    parser.add_argument("--input-dir", default="../data/artifact_graph_data_v2_1125")
    parser.add_argument("--output-dir", default="../data/artifact_graph_splits_v2_1125_transductive")
    parser.add_argument("--val-ratio", type=float, default=0.0)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stratify-by-dataset-degree", action="store_true")
    parser.add_argument("--degree-bins", type=int, default=4)
    parser.add_argument("--enforce-both-seen-in-test", action="store_true")
    args = parser.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    print("🚀 Transductive Graph Splitting")
    print("=" * 50)
    
    input_dir = Path(args.input_dir)
    
    # Load graph for node metadata
    print("1. Loading graph...")
    G, node_metadata, _ = load_nx_graph(args.input_dir)
    print(f"   Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
    
    # Load full normalized edge metadata
    print("\n2. Loading normalized edge metadata...")
    full_edge_metadata = load_normalized_edge_metadata(input_dir)
    edges_with_metrics, edges_no_metrics = separate_edges_by_metrics(full_edge_metadata)
    print(f"   Total edges: {len(full_edge_metadata)}")
    print(f"   Edges with metrics: {len(edges_with_metrics)}")
    print(f"   Edges without metrics: {len(edges_no_metrics)}")
    
    # Split edges
    print("\n3. Splitting edges...")
    train_pos, val_pos, test_pos, repair_stats = split_edges(
        edges_with_metrics, edges_no_metrics, node_metadata,
        args.val_ratio, args.test_ratio, args.seed,
        args.stratify_by_dataset_degree, args.degree_bins,
        args.enforce_both_seen_in_test
    )
    print(f"   Train: {len(train_pos)} (includes {len(edges_no_metrics)} without metrics)")
    print(f"   Val: {len(val_pos)} (all with metrics)")
    print(f"   Test: {len(test_pos)} (all with metrics)")
    if args.enforce_both_seen_in_test:
        print(
            "   Test repair:"
            f" invalid={repair_stats['initial_invalid_test_edges']},"
            f" repaired={repair_stats['repaired_by_swap']},"
            f" dropped={repair_stats['dropped_from_test']}"
        )
    
    # Extract per-split edge metadata from full normalized metadata
    train_edge_meta = extract_split_edge_metadata(train_pos, full_edge_metadata)
    test_edge_meta = extract_split_edge_metadata(test_pos, full_edge_metadata)

    # Build message-passing edges (undirected)
    train_arr = np.array(train_pos, dtype=np.int32)
    train_undirected = np.concatenate([train_arr, train_arr[:, ::-1]], axis=0).T
    
    # Save
    print("\n4. Saving splits...")
    output_dir = Path(args.output_dir)
    
    stats = {
        "train": save_split(output_dir / "train_split", train_undirected, train_pos, node_metadata, train_edge_meta),
        "test": save_split(output_dir / "test_split", train_undirected, test_pos, node_metadata, test_edge_meta),
    }

    # Save val_split only if val is non-empty
    if val_pos:
        val_edge_meta = extract_split_edge_metadata(val_pos, full_edge_metadata)
        stats["val"] = save_split(output_dir / "val_split", train_undirected, val_pos, node_metadata, val_edge_meta)
    else:
        # Remove stale val_split directory if exists
        val_dir = output_dir / "val_split"
        if val_dir.exists():
            shutil.rmtree(val_dir)
        print("   Skipping val_split (val_ratio=0, val merged into train)")
    
    # Save node embeddings to split root (makes splits self-contained)
    _save_node_embeddings(input_dir, output_dir, num_nodes=len(node_metadata), seed=args.seed)

    # Save split info
    split_info = {
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "seed": args.seed,
        "stratify_by_dataset_degree": args.stratify_by_dataset_degree,
        "degree_bins": args.degree_bins,
        "enforce_both_seen_in_test": args.enforce_both_seen_in_test,
        **repair_stats,
        "source": "edge_metadata_normalized.json",
        "negative_sampling": "full (all unconnected model-dataset pairs)",
        "edges_with_metrics": len(edges_with_metrics),
        "edges_no_metrics": len(edges_no_metrics),
        **{f"{k}_pos": v["num_pos"] for k, v in stats.items()},
        **{f"{k}_with_metrics": v["num_with_metrics"] for k, v in stats.items()},
    }
    
    with open(output_dir / "split_info.json", "w") as f:
        json.dump(split_info, f, indent=2)
    
    print(f"\n✅ Done! Output: {args.output_dir}")
    print(f"\nSplit sizes:")
    for name, s in stats.items():
        print(f"  {name}: {s['num_pos']} positive edges ({s['num_with_metrics']} with metrics)")
    print("\n📝 Note: Val/Test edges all have metric values")
    print("📝 Note: Per-split edge_metadata_normalized.json saved (from edge_metadata_normalized.json)")
    print("📝 Note: Negative samples will be generated dynamically (full negative)")


if __name__ == "__main__":
    main()
