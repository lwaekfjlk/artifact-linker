#!/usr/bin/env python3
"""
Visualize transductive and inductive graph splits.

Produces two figures:
  1. Transductive: all nodes shared, edges colored by train/val/test split.
  2. Inductive: nodes colored by split assignment (new_models held-out),
     edges colored by split.

Each figure uses a bipartite-like layout (datasets top, models bottom) with
spring refinement for readability.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np

# ── Colour palette ──────────────────────────────────────────────────────────
EDGE_COLORS = {"train": "#3B82F6", "val": "#22C55E", "test": "#EF4444"}  # blue / green / red
NODE_COLORS = {
    "model_train": "#93C5FD",   # light blue
    "model_val": "#86EFAC",     # light green
    "model_test": "#FCA5A5",    # light red
    "dataset_train": "#1E40AF", # dark blue
    "dataset_val": "#15803D",   # dark green
    "dataset_test": "#B91C1C",  # dark red
    "model": "#93C5FD",         # default for transductive
    "dataset": "#1E40AF",       # default for transductive
}


def load_split_edges(split_dir: Path):
    """Load pos_edges from each split and return {split_name: edge_array (2, N)}."""
    splits = {}
    for name in ["train_split", "val_split", "test_split"]:
        p = split_dir / name / "pos_edges.npz"
        if p.exists():
            edges = np.load(p)["edges"]
            if edges.shape[0] != 2:
                edges = edges.T
            splits[name.replace("_split", "")] = edges
    return splits


def load_node_metadata(split_dir: Path):
    """Load node_metadata.json from any split (same across splits)."""
    for name in ["train_split", "val_split", "test_split"]:
        p = split_dir / name / "node_metadata.json"
        if p.exists():
            with open(p) as f:
                return {int(k): v for k, v in json.load(f).items()}
    return {}


def build_graph(node_meta, split_edges):
    """Build a NetworkX graph with edges labelled by split."""
    G = nx.Graph()
    for nid, info in node_meta.items():
        G.add_node(nid, type=info.get("type", "unknown"))
    for split_name, edges in split_edges.items():
        for i in range(edges.shape[1]):
            u, v = int(edges[0, i]), int(edges[1, i])
            G.add_edge(u, v, split=split_name)
    return G


def bipartite_spring_layout(G, node_meta, seed=42):
    """Create a layout: datasets on top, models on bottom, then spring-refine."""
    models = [n for n in G.nodes if node_meta.get(n, {}).get("type") == "model"]
    datasets = [n for n in G.nodes if node_meta.get(n, {}).get("type") == "dataset"]

    pos = {}
    rng = np.random.RandomState(seed)

    # Place datasets on top band, models on bottom band
    for i, d in enumerate(datasets):
        pos[d] = np.array([i / max(len(datasets), 1), 1.0 + rng.uniform(-0.05, 0.05)])
    for i, m in enumerate(models):
        pos[m] = np.array([i / max(len(models), 1), rng.uniform(-0.05, 0.05)])

    # Spring refinement (short iterations to keep bipartite structure)
    pos = nx.spring_layout(G, pos=pos, iterations=30, seed=seed, k=0.3)
    return pos


# ═════════════════════════════════════════════════════════════════════════════
# Transductive visualisation
# ═════════════════════════════════════════════════════════════════════════════
def plot_transductive(ax, split_dir: Path):
    """Plot transductive split: same nodes, edges colored by split."""
    node_meta = load_node_metadata(split_dir)
    split_edges = load_split_edges(split_dir)

    G = build_graph(node_meta, split_edges)
    pos = bipartite_spring_layout(G, node_meta)

    # Node colours by type
    node_colors = []
    node_sizes = []
    for n in G.nodes:
        ntype = node_meta.get(n, {}).get("type", "model")
        node_colors.append(NODE_COLORS.get(ntype, "#999999"))
        deg = G.degree(n)
        node_sizes.append(max(3, min(deg * 2, 30)))

    # Draw edges by split (train first, then val, then test on top)
    for split_name in ["train", "val", "test"]:
        edge_list = [(u, v) for u, v, d in G.edges(data=True) if d.get("split") == split_name]
        if edge_list:
            nx.draw_networkx_edges(
                G, pos, edgelist=edge_list, ax=ax,
                edge_color=EDGE_COLORS[split_name],
                alpha=0.4 if split_name == "train" else 0.7,
                width=0.5 if split_name == "train" else 1.0,
            )

    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        edgecolors="white",
        linewidths=0.2,
    )

    # Stats text
    stats = []
    for s in ["train", "val", "test"]:
        n = split_edges.get(s, np.empty((2, 0))).shape[1]
        stats.append(f"{s}: {n} edges")
    ax.set_title("Transductive Split\n(all nodes shared, edges split)", fontsize=12, fontweight="bold")
    ax.text(0.02, 0.02, "\n".join(stats), transform=ax.transAxes,
            fontsize=8, verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    # Legend
    handles = [
        mpatches.Patch(color=EDGE_COLORS["train"], label="Train edges"),
        mpatches.Patch(color=EDGE_COLORS["val"], label="Val edges"),
        mpatches.Patch(color=EDGE_COLORS["test"], label="Test edges"),
        mpatches.Patch(color=NODE_COLORS["dataset"], label="Datasets"),
        mpatches.Patch(color=NODE_COLORS["model"], label="Models"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=7, framealpha=0.8)
    ax.axis("off")


# ═════════════════════════════════════════════════════════════════════════════
# Inductive visualisation
# ═════════════════════════════════════════════════════════════════════════════
def plot_inductive(ax, split_dir: Path):
    """Plot inductive split: held-out nodes highlighted, edges colored by split."""
    node_meta = load_node_metadata(split_dir)
    split_edges = load_split_edges(split_dir)

    # Load node split info
    node_split_path = split_dir / "node_split.json"
    node_split = {}
    if node_split_path.exists():
        with open(node_split_path) as f:
            node_split = json.load(f)

    # Build node → split assignment
    model_split_map = {}  # node_id → "train" / "val" / "test"
    for split_name in ["train", "val", "test"]:
        for nid in node_split.get("models", {}).get(split_name, []):
            model_split_map[nid] = split_name

    dataset_split_map = {}
    for split_name in ["train", "val", "test"]:
        for nid in node_split.get("datasets", {}).get(split_name, []):
            dataset_split_map[nid] = split_name

    G = build_graph(node_meta, split_edges)
    pos = bipartite_spring_layout(G, node_meta)

    # Node colours by type + split assignment
    node_colors = []
    node_sizes = []
    for n in G.nodes:
        ntype = node_meta.get(n, {}).get("type", "model")
        if ntype == "model":
            s = model_split_map.get(n, "train")
            node_colors.append(NODE_COLORS.get(f"model_{s}", NODE_COLORS["model"]))
        else:
            s = dataset_split_map.get(n, "train")
            node_colors.append(NODE_COLORS.get(f"dataset_{s}", NODE_COLORS["dataset"]))
        deg = G.degree(n)
        node_sizes.append(max(3, min(deg * 2, 30)))

    # Draw edges by split
    for split_name in ["train", "val", "test"]:
        edge_list = [(u, v) for u, v, d in G.edges(data=True) if d.get("split") == split_name]
        if edge_list:
            nx.draw_networkx_edges(
                G, pos, edgelist=edge_list, ax=ax,
                edge_color=EDGE_COLORS[split_name],
                alpha=0.4 if split_name == "train" else 0.7,
                width=0.5 if split_name == "train" else 1.0,
            )

    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        edgecolors="white",
        linewidths=0.2,
    )

    # Stats text
    n_train_m = len(node_split.get("models", {}).get("train", []))
    n_val_m = len(node_split.get("models", {}).get("val", []))
    n_test_m = len(node_split.get("models", {}).get("test", []))
    stats = [
        f"Models: train={n_train_m}, val={n_val_m}, test={n_test_m}",
    ]
    for s in ["train", "val", "test"]:
        n = split_edges.get(s, np.empty((2, 0))).shape[1]
        stats.append(f"{s}: {n} edges")
    ax.set_title("Inductive Split (new_models)\n(held-out model nodes unseen at train time)", fontsize=12, fontweight="bold")
    ax.text(0.02, 0.02, "\n".join(stats), transform=ax.transAxes,
            fontsize=8, verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    # Legend
    handles = [
        mpatches.Patch(color=EDGE_COLORS["train"], label="Train edges"),
        mpatches.Patch(color=EDGE_COLORS["val"], label="Val edges"),
        mpatches.Patch(color=EDGE_COLORS["test"], label="Test edges"),
        mpatches.Patch(color=NODE_COLORS["model_train"], label="Train models"),
        mpatches.Patch(color=NODE_COLORS["model_val"], label="Val models (held-out)"),
        mpatches.Patch(color=NODE_COLORS["model_test"], label="Test models (held-out)"),
        mpatches.Patch(color=NODE_COLORS["dataset_train"], label="Datasets (shared)"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=6, framealpha=0.8)
    ax.axis("off")


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════
def main():
    data_root = Path(__file__).parent.parent / "data"
    trans_dir = data_root / "artifact_graph_splits_v2_1125_transductive"
    induc_dir = data_root / "artifact_graph_splits_v2_1125_inductive" / "new_models"

    output_dir = data_root / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Figure 1: side-by-side comparison ──
    fig, axes = plt.subplots(1, 2, figsize=(24, 12))
    print("Plotting transductive split...")
    plot_transductive(axes[0], trans_dir)
    print("Plotting inductive split...")
    plot_inductive(axes[1], induc_dir)

    fig.suptitle("Graph Split Comparison: Transductive vs Inductive", fontsize=16, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = output_dir / "graph_splits_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Saved: {out_path}")

    # ── Figure 2: transductive only (larger) ──
    fig2, ax2 = plt.subplots(1, 1, figsize=(16, 12))
    plot_transductive(ax2, trans_dir)
    fig2.tight_layout()
    out2 = output_dir / "graph_split_transductive.png"
    fig2.savefig(out2, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Saved: {out2}")

    # ── Figure 3: inductive only (larger) ──
    fig3, ax3 = plt.subplots(1, 1, figsize=(16, 12))
    plot_inductive(ax3, induc_dir)
    fig3.tight_layout()
    out3 = output_dir / "graph_split_inductive.png"
    fig3.savefig(out3, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Saved: {out3}")

    plt.close("all")
    print("Done!")


if __name__ == "__main__":
    main()
