#!/usr/bin/env python3
"""
Step 7b: Inductive graph splitting for link prediction.

- Uses edge_metadata_normalized.json (edges with metric values only)
- Val/Test edges must have non-empty metrics
- Inductive settings: new_models, new_datasets, new_both
- Negative samples are generated dynamically (full negative)
- Saves per-split edge_metadata_normalized.json so downstream code can read directly

Support edge mode (--support-edges N):
- Only models with >= (N+1) metric edges can be in the test set
- For each test model, N edges are randomly selected as "support" edges
  (added to the message-passing graph at test time for GNN inference)
- Remaining edges are "query" edges (prediction targets)
- Models with fewer metric edges are moved back to the train set
"""
import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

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

        if metrics:
            edges_with_metrics.append((u, v))
        else:
            edges_no_metrics.append((u, v))

    return edges_with_metrics, edges_no_metrics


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


def split_nodes(
    node_ids: List[int],
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    seed: int = 42,
    stratify_degrees: Dict[int, int] | None = None,
    degree_bins: int = 4,
) -> Tuple[Set[int], Set[int], Set[int]]:
    """Split nodes into train/val/test sets."""
    random.seed(seed)
    nodes = list(node_ids)
    if not stratify_degrees:
        random.shuffle(nodes)
        n = len(nodes)
        n_test = int(n * test_ratio)
        n_val = int(n * val_ratio)
        return (
            set(nodes[n_test + n_val:]),  # train
            set(nodes[n_test:n_test + n_val]),  # val
            set(nodes[:n_test]),  # test
        )

    node_degrees = [stratify_degrees.get(nid, 0) for nid in nodes]
    boundaries = np.quantile(
        np.array(node_degrees, dtype=float),
        np.linspace(0.0, 1.0, max(2, degree_bins + 1)),
    )
    boundaries = np.unique(boundaries)
    num_buckets = max(1, len(boundaries) - 1)
    buckets: List[List[int]] = [[] for _ in range(num_buckets)]

    for nid, deg in zip(nodes, node_degrees):
        bucket_idx = 0
        if len(boundaries) > 1:
            for i in range(len(boundaries) - 1):
                lo = boundaries[i]
                hi = boundaries[i + 1]
                if i == len(boundaries) - 2:
                    if deg >= lo and deg <= hi:
                        bucket_idx = i
                        break
                elif deg >= lo and deg < hi:
                    bucket_idx = i
                    break
        buckets[bucket_idx].append(nid)

    train_nodes: Set[int] = set()
    val_nodes: Set[int] = set()
    test_nodes: Set[int] = set()
    for bucket in buckets:
        random.shuffle(bucket)
        n = len(bucket)
        n_test = int(n * test_ratio)
        n_val = int(n * val_ratio)
        test_nodes.update(bucket[:n_test])
        val_nodes.update(bucket[n_test:n_test + n_val])
        train_nodes.update(bucket[n_test + n_val:])

    return train_nodes, val_nodes, test_nodes


def _normalize_model_dataset_edge(u: int, v: int, node_metadata: Dict) -> Tuple[int, int] | None:
    """Normalize edge direction to (model_id, dataset_id)."""
    u_type = node_metadata.get(u, {}).get("type")
    v_type = node_metadata.get(v, {}).get("type")
    if u_type == "model" and v_type == "dataset":
        return u, v
    if u_type == "dataset" and v_type == "model":
        return v, u
    return None


def _count_metric_edges_per_model(
    node_metadata: Dict,
    edges_with_metrics: List[Tuple[int, int]],
) -> Dict[int, int]:
    """Count how many metric edges each model has."""
    count: Dict[int, int] = {}
    for u, v in edges_with_metrics:
        normalized = _normalize_model_dataset_edge(u, v, node_metadata)
        if normalized is None:
            continue
        model_id, _ = normalized
        count[model_id] = count.get(model_id, 0) + 1
    return count


def _collect_metric_edges_per_model(
    node_metadata: Dict,
    edges_with_metrics: List[Tuple[int, int]],
) -> Dict[int, List[Tuple[int, int]]]:
    """Collect metric edges grouped by model id (in original (u,v) direction)."""
    edges_by_model: Dict[int, List[Tuple[int, int]]] = {}
    for u, v in edges_with_metrics:
        normalized = _normalize_model_dataset_edge(u, v, node_metadata)
        if normalized is None:
            continue
        model_id, _ = normalized
        edges_by_model.setdefault(model_id, []).append((u, v))
    return edges_by_model


def _build_node_degrees(
    node_metadata: Dict,
    edges_with_metrics: List[Tuple[int, int]],
    edges_no_metrics: List[Tuple[int, int]],
) -> Dict[int, int]:
    """Build node degree map on full observed graph edge list."""
    degree: Dict[int, int] = {}
    for u, v in edges_with_metrics + edges_no_metrics:
        normalized = _normalize_model_dataset_edge(u, v, node_metadata)
        if normalized is None:
            continue
        model_id, dataset_id = normalized
        degree[model_id] = degree.get(model_id, 0) + 1
        degree[dataset_id] = degree.get(dataset_id, 0) + 1
    return degree


def get_edge_split(model_id: int, dataset_id: int, mode: str,
                   train_m: Set, val_m: Set, test_m: Set,
                   train_d: Set, val_d: Set, test_d: Set) -> str:
    """Determine which split an edge belongs to based on node membership."""
    if mode == "new_models":
        if model_id in train_m:
            return "train"
        elif model_id in val_m:
            return "val"
        return "test"
    elif mode == "new_datasets":
        if dataset_id in train_d:
            return "train"
        elif dataset_id in val_d:
            return "val"
        return "test"
    else:  # new_both
        if model_id in test_m or dataset_id in test_d:
            return "test"
        elif model_id in val_m or dataset_id in val_d:
            return "val"
        return "train"


def create_inductive_split(
    node_metadata: Dict,
    edges_with_metrics: List[Tuple[int, int]],
    edges_no_metrics: List[Tuple[int, int]],
    mode: str,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    seed: int = 42,
    stratify_by_degree: bool = False,
    degree_bins: int = 4,
    support_edges: int = 0,
) -> Dict:
    """
    Create inductive split.

    Val/Test edges must have metrics.
    Train edges can include edges without metrics.

    When support_edges > 0:
    - Only models with >= (support_edges + 1) metric edges can be in test set
    - For each test model, `support_edges` metric edges are randomly selected
      as support (added to msg-passing graph at test time), rest are query targets
    - Models that don't meet the threshold are moved back to train
    """
    # Get model and dataset nodes
    model_ids = [int(k) for k, v in node_metadata.items() if v.get("type") == "model"]
    dataset_ids = [int(k) for k, v in node_metadata.items() if v.get("type") == "dataset"]

    print(f"Models: {len(model_ids)}, Datasets: {len(dataset_ids)}")

    node_degrees = _build_node_degrees(node_metadata, edges_with_metrics, edges_no_metrics)

    # If support_edges > 0, count metric edges per model for filtering
    metric_edge_counts: Dict[int, int] = {}
    if support_edges > 0:
        metric_edge_counts = _count_metric_edges_per_model(node_metadata, edges_with_metrics)
        min_required = support_edges + 1
        n_eligible = sum(1 for m in model_ids if metric_edge_counts.get(m, 0) >= min_required)
        print(f"Support edges mode: {support_edges} support per test model")
        print(f"  Min metric edges required: {min_required}")
        print(f"  Eligible models: {n_eligible} / {len(model_ids)}")

    # Split nodes based on mode
    if mode == "new_models":
        model_degree_map = {nid: node_degrees.get(nid, 0) for nid in model_ids} if stratify_by_degree else None
        train_m, val_m, test_m = split_nodes(
            model_ids, val_ratio, test_ratio, seed,
            stratify_degrees=model_degree_map, degree_bins=degree_bins
        )
        train_d = val_d = test_d = set(dataset_ids)
        print(f"Model split (before filtering) - Train: {len(train_m)}, Val: {len(val_m)}, Test: {len(test_m)}")
    elif mode == "new_datasets":
        dataset_degree_map = {nid: node_degrees.get(nid, 0) for nid in dataset_ids} if stratify_by_degree else None
        train_d, val_d, test_d = split_nodes(
            dataset_ids, val_ratio, test_ratio, seed,
            stratify_degrees=dataset_degree_map, degree_bins=degree_bins
        )
        train_m = val_m = test_m = set(model_ids)
        print(f"Dataset split - Train: {len(train_d)}, Val: {len(val_d)}, Test: {len(test_d)}")
    else:  # new_both
        model_degree_map = {nid: node_degrees.get(nid, 0) for nid in model_ids} if stratify_by_degree else None
        dataset_degree_map = {nid: node_degrees.get(nid, 0) for nid in dataset_ids} if stratify_by_degree else None
        train_m, val_m, test_m = split_nodes(
            model_ids, val_ratio, test_ratio, seed,
            stratify_degrees=model_degree_map, degree_bins=degree_bins
        )
        train_d, val_d, test_d = split_nodes(
            dataset_ids, val_ratio, test_ratio, seed + 1,
            stratify_degrees=dataset_degree_map, degree_bins=degree_bins
        )
        print(f"Model split (before filtering) - Train: {len(train_m)}, Val: {len(val_m)}, Test: {len(test_m)}")
        print(f"Dataset split - Train: {len(train_d)}, Val: {len(val_d)}, Test: {len(test_d)}")

    # Filter test/val models: move those with too few metric edges back to train
    if support_edges > 0 and mode in ("new_models", "new_both"):
        min_required = support_edges + 1
        demoted_from_test = {m for m in test_m if metric_edge_counts.get(m, 0) < min_required}
        demoted_from_val = {m for m in val_m if metric_edge_counts.get(m, 0) < min_required}
        test_m -= demoted_from_test
        val_m -= demoted_from_val
        train_m |= demoted_from_test | demoted_from_val
        print(f"  Demoted {len(demoted_from_test)} test + {len(demoted_from_val)} val models → train (< {min_required} metric edges)")
        print(f"Model split (after filtering) - Train: {len(train_m)}, Val: {len(val_m)}, Test: {len(test_m)}")

    # Assign edges with metrics to splits
    splits = {"train": [], "val": [], "test": []}

    for (u, v) in edges_with_metrics:
        u_type = node_metadata.get(u, {}).get("type")
        v_type = node_metadata.get(v, {}).get("type")

        if u_type == "model" and v_type == "dataset":
            model_id, dataset_id = u, v
        elif u_type == "dataset" and v_type == "model":
            model_id, dataset_id = v, u
        else:
            continue

        split = get_edge_split(model_id, dataset_id, mode, train_m, val_m, test_m, train_d, val_d, test_d)
        splits[split].append((u, v))

    # Add edges without metrics to train only
    train_edges_no_metrics = []
    for (u, v) in edges_no_metrics:
        u_type = node_metadata.get(u, {}).get("type")
        v_type = node_metadata.get(v, {}).get("type")

        if u_type == "model" and v_type == "dataset":
            model_id, dataset_id = u, v
        elif u_type == "dataset" and v_type == "model":
            model_id, dataset_id = v, u
        else:
            continue

        split = get_edge_split(model_id, dataset_id, mode, train_m, val_m, test_m, train_d, val_d, test_d)
        if split == "train":
            train_edges_no_metrics.append((u, v))

    splits["train"].extend(train_edges_no_metrics)

    # Support/query split for test and val edges
    support_edge_list: List[Tuple[int, int]] = []
    if support_edges > 0:
        rng = random.Random(seed + 100)
        for split_name in ("test", "val"):
            edges_by_model = _collect_metric_edges_per_model(node_metadata, splits[split_name])
            query_edges = []
            for model_id, model_edges in edges_by_model.items():
                rng.shuffle(model_edges)
                support_edge_list.extend(model_edges[:support_edges])
                query_edges.extend(model_edges[support_edges:])
            splits[split_name] = query_edges
        print(f"  Support edges selected: {len(support_edge_list)}")

    print(f"Edge split:")
    print(f"  Train: {len(splits['train'])} ({len(train_edges_no_metrics)} without metrics)")
    print(f"  Val: {len(splits['val'])} (all with metrics)")
    print(f"  Test: {len(splits['test'])} (all with metrics, query only)")
    if support_edges > 0:
        print(f"  Support: {len(support_edge_list)} (added to test msg-passing graph)")

    return {
        "mode": mode,
        "edges": splits,
        "support_edges": support_edge_list,
        "models": {"train": list(train_m), "val": list(val_m), "test": list(test_m)},
        "datasets": {"train": list(train_d), "val": list(val_d), "test": list(test_d)},
        "train_edges_no_metrics": len(train_edges_no_metrics),
    }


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
    msg_edges: np.ndarray,
    pos_edges: List,
    node_meta: Dict,
    edge_metadata: Dict[str, dict],
):
    """Save a single split with edges, node metadata, and edge metadata."""
    split_dir.mkdir(parents=True, exist_ok=True)
    np.savez(split_dir / "edges.npz", edges=msg_edges)
    
    if pos_edges:
        np.savez(split_dir / "pos_edges.npz", edges=np.array(pos_edges, dtype=np.int32).T)
    else:
        np.savez(split_dir / "pos_edges.npz", edges=np.array([]).reshape(2, 0))
    
    with open(split_dir / "node_metadata.json", "w") as f:
        json.dump({str(k): v for k, v in node_meta.items()}, f, indent=2)

    # Edge metadata (normalized, only for this split's pos_edges)
    with open(split_dir / "edge_metadata_normalized.json", "w") as f:
        json.dump(edge_metadata, f, indent=2)

    n_with_metrics = sum(1 for v in edge_metadata.values() if v.get("metrics"))
    return {"num_pos": len(pos_edges), "num_with_metrics": n_with_metrics}


def main():
    parser = argparse.ArgumentParser(description="Inductive graph split for link prediction")
    parser.add_argument("--input-dir", default="../data/artifact_graph_data_v2_1125")
    parser.add_argument("--output-dir", default="../data/artifact_graph_splits_v2_1125_inductive")
    parser.add_argument("--mode", choices=["new_models", "new_datasets", "new_both"], default="new_models")
    parser.add_argument("--val-ratio", type=float, default=0.0)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stratify-by-degree", action="store_true")
    parser.add_argument("--degree-bins", type=int, default=4)
    parser.add_argument("--support-edges", type=int, default=0,
                        help="Number of support edges per test model for message passing. "
                             "0 = no support (original cold-start). "
                             "N > 0 = each test model gets N observed edges for GNN, rest are query.")
    parser.add_argument("--output-transductive-dir", default=None,
                        help="If set, also generate a transductive variant sharing the same "
                             "test edges but with test models visible during training.")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    support_str = f", support={args.support_edges}" if args.support_edges > 0 else ""
    print(f"🚀 Inductive Graph Split ({args.mode}{support_str})")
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

    # Create split
    print("\n3. Creating split...")
    split_data = create_inductive_split(
        node_metadata, edges_with_metrics, edges_no_metrics,
        args.mode, args.val_ratio, args.test_ratio, args.seed,
        args.stratify_by_degree, args.degree_bins,
        support_edges=args.support_edges,
    )

    # Extract per-split edge metadata from full normalized metadata
    train_edge_meta = extract_split_edge_metadata(split_data["edges"]["train"], full_edge_metadata)
    val_edge_meta = extract_split_edge_metadata(split_data["edges"]["val"], full_edge_metadata)
    test_edge_meta = extract_split_edge_metadata(split_data["edges"]["test"], full_edge_metadata)

    # Build message-passing edges
    # Training msg-passing graph: train edges only (undirected)
    train_arr = np.array(split_data["edges"]["train"], dtype=np.int32) if split_data["edges"]["train"] else np.array([]).reshape(0, 2)
    train_undirected = np.concatenate([train_arr, train_arr[:, ::-1]], axis=0).T if len(train_arr) else np.array([]).reshape(2, 0)

    # Test msg-passing graph: train + val edges + support edges (undirected)
    support_edges_list = split_data.get("support_edges", [])
    train_val_support = split_data["edges"]["train"] + split_data["edges"]["val"] + support_edges_list
    train_val_support_arr = np.array(train_val_support, dtype=np.int32) if train_val_support else np.array([]).reshape(0, 2)
    train_val_support_undirected = np.concatenate([train_val_support_arr, train_val_support_arr[:, ::-1]], axis=0).T if len(train_val_support_arr) else np.array([]).reshape(2, 0)

    # Save splits
    print("\n4. Saving splits...")
    output_dir = Path(args.output_dir)

    stats = {
        "train": save_split(output_dir / "train_split", train_undirected, split_data["edges"]["train"], node_metadata, train_edge_meta),
        "test": save_split(output_dir / "test_split", train_val_support_undirected, split_data["edges"]["test"], node_metadata, test_edge_meta),
    }
    if args.val_ratio > 0:
        stats["val"] = save_split(output_dir / "val_split", train_undirected, split_data["edges"]["val"], node_metadata, val_edge_meta)

    # Pre-compute support edge data (reused for both inductive and transductive)
    support_arr = None
    support_edge_meta = {}
    if support_edges_list:
        support_arr = np.array(support_edges_list, dtype=np.int32).T
        support_edge_meta = extract_split_edge_metadata(support_edges_list, full_edge_metadata)

    # Save support edges separately for reference
    if support_edges_list:
        np.savez(output_dir / "test_split" / "support_edges.npz", edges=support_arr)
        with open(output_dir / "test_split" / "support_edge_metadata.json", "w") as f:
            json.dump(support_edge_meta, f, indent=2)
        print(f"   Saved {len(support_edges_list)} support edges to test_split/support_edges.npz")

    # Save node embeddings to split root (makes splits self-contained)
    _save_node_embeddings(input_dir, output_dir, num_nodes=len(node_metadata), seed=args.seed)

    # Save node split info
    node_split_data = {"models": split_data["models"], "datasets": split_data["datasets"]}
    with open(output_dir / "node_split.json", "w") as f:
        json.dump(node_split_data, f, indent=2)

    # Save split info
    split_info = {
        "type": "inductive",
        "mode": args.mode,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "seed": args.seed,
        "stratify_by_degree": args.stratify_by_degree,
        "degree_bins": args.degree_bins,
        "support_edges": args.support_edges,
        "source": "edge_metadata_normalized.json",
        "negative_sampling": "full (all unconnected model-dataset pairs)",
        "edges_with_metrics": len(edges_with_metrics),
        "edges_no_metrics": len(edges_no_metrics),
        "train_edges": len(split_data["edges"]["train"]),
        "train_edges_no_metrics": split_data["train_edges_no_metrics"],
        "val_edges": len(split_data["edges"]["val"]),
        "test_edges": len(split_data["edges"]["test"]),
        "num_support_edges": len(support_edges_list),
        **{f"{k}_with_metrics": v["num_with_metrics"] for k, v in stats.items()},
    }
    with open(output_dir / "split_info.json", "w") as f:
        json.dump(split_info, f, indent=2)

    print(f"\n✅ Inductive split done! Output: {output_dir}")
    print(f"\nInductive split sizes:")
    for name, s in stats.items():
        print(f"  {name}: {s['num_pos']} positive edges ({s['num_with_metrics']} with metrics)")
    if support_edges_list:
        print(f"  support: {len(support_edges_list)} edges (in test msg-passing graph)")

    # ==================== Transductive variant ====================
    if args.output_transductive_dir:
        trans_dir = Path(args.output_transductive_dir)
        print(f"\n{'=' * 50}")
        print(f"5. Building transductive variant → {trans_dir}")
        print("   (Same test edges, but test models visible during training)")

        # Transductive train = ALL edges EXCEPT query edges (and val query edges)
        # Support edges are merged into training (test models already visible)
        query_set = set(map(tuple, split_data["edges"]["test"]))
        val_query_set = set(map(tuple, split_data["edges"]["val"]))
        excluded_from_train = query_set | val_query_set

        all_edges = edges_with_metrics + edges_no_metrics
        trans_train_pos = [e for e in all_edges if tuple(e) not in excluded_from_train]

        n_extra = len(trans_train_pos) - len(split_data["edges"]["train"])
        print(f"   Transductive train edges: {len(trans_train_pos)} "
              f"(+{n_extra} from test models vs inductive, support edges merged into train)")

        # Build undirected message-passing edges for training
        trans_train_arr = np.array(trans_train_pos, dtype=np.int32)
        trans_train_undirected = np.concatenate(
            [trans_train_arr, trans_train_arr[:, ::-1]], axis=0
        ).T

        # Test msg-passing graph = training graph (no separate support needed)
        trans_test_undirected = trans_train_undirected

        # Edge metadata for transductive train
        trans_train_edge_meta = extract_split_edge_metadata(trans_train_pos, full_edge_metadata)

        # Save transductive splits (test query edges are IDENTICAL to inductive)
        trans_stats = {
            "train": save_split(
                trans_dir / "train_split", trans_train_undirected,
                trans_train_pos, node_metadata, trans_train_edge_meta
            ),
            "test": save_split(
                trans_dir / "test_split", trans_test_undirected,
                split_data["edges"]["test"], node_metadata, test_edge_meta
            ),
        }

        # No separate support_edges.npz for transductive (merged into train)
        # Clean up stale files from previous runs
        for stale in ("support_edges.npz", "support_edge_metadata.json"):
            stale_path = trans_dir / "test_split" / stale
            if stale_path.exists():
                stale_path.unlink()

        # Save embeddings
        _save_node_embeddings(input_dir, trans_dir, num_nodes=len(node_metadata), seed=args.seed)

        # Save node split (same partition for reference)
        with open(trans_dir / "node_split.json", "w") as f:
            json.dump(node_split_data, f, indent=2)

        # Save transductive split info
        trans_split_info = {
            "type": "transductive",
            "mode": args.mode,
            "val_ratio": args.val_ratio,
            "test_ratio": args.test_ratio,
            "seed": args.seed,
            "stratify_by_degree": args.stratify_by_degree,
            "degree_bins": args.degree_bins,
            "support_edges_in_inductive": args.support_edges,
            "support_edges_merged_into_train": True,
            "source": "edge_metadata_normalized.json",
            "negative_sampling": "full (all unconnected model-dataset pairs)",
            "shared_test_edges_with": str(output_dir),
            "edges_with_metrics": len(edges_with_metrics),
            "edges_no_metrics": len(edges_no_metrics),
            "train_edges": len(trans_train_pos),
            "test_edges": len(split_data["edges"]["test"]),
            **{f"{k}_with_metrics": v["num_with_metrics"] for k, v in trans_stats.items()},
        }
        with open(trans_dir / "split_info.json", "w") as f:
            json.dump(trans_split_info, f, indent=2)

        print(f"\n✅ Transductive split done! Output: {trans_dir}")
        print(f"\nTransductive split sizes:")
        for name, s in trans_stats.items():
            print(f"  {name}: {s['num_pos']} positive edges ({s['num_with_metrics']} with metrics)")
        print(f"  (support edges merged into train, no separate support_edges.npz)")

    # Final notes
    print("\n📝 Note: Val/Test edges all have metric values")
    print("📝 Note: Per-split edge_metadata_normalized.json saved (from edge_metadata_normalized.json)")
    print("📝 Note: Negative samples will be generated dynamically (full negative)")
    if args.support_edges > 0:
        print(f"📝 Note: Each test model has {args.support_edges} support edge(s) for GNN message passing")
    if args.output_transductive_dir:
        print("📝 Note: Transductive and inductive share the SAME test edges for fair comparison")


if __name__ == "__main__":
    main()
