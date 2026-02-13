#!/usr/bin/env python3
"""GNN runner for attribute ranking."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict

import numpy as np

from .attribute_runner import (
    AttributeConfig,
    _build_attr_ranking_tasks,
    _load_attribute_ranking_inputs,
)
from .runner_utils import load_node_embeddings
from ..utils.attribute_ranking_utils import create_attribute_ranking_row, print_attribute_ranking_metrics, save_attribute_rankings


def run(config: AttributeConfig, output: Path) -> Dict[str, Any]:
    import torch

    random.seed(config.seed)
    np.random.seed(config.seed)

    G, node_meta, _, ranking_data, dataset_metrics = _load_attribute_ranking_inputs(config)
    ranking_tasks = _build_attr_ranking_tasks(
        ranking_data,
        dataset_metrics,
        config.metric_name,
    )
    tasks = []
    for did, models, metric in ranking_tasks:
        truth = {m: float(v) for m, v in models}
        tasks.append(
            {
                "dataset_id": did,
                "models": [m for m, _ in models],
                "ground_truth": truth,
                "metric": metric,
            }
        )

    print(f"Built {len(tasks)} ranking tasks [GNN]")

    try:
        from ..training.gnn_attribute_trainer import AttributeModelConfig, build_attribute_model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(config.model_path, map_location=device, weights_only=False)
        cfg_dict = dict(ckpt["model_config"])
        # Backward compatibility: old checkpoints may lack model_type
        # Drop legacy backbone field if present (now derived from model_type)
        cfg_dict.pop("backbone", None)
        if "model_type" not in cfg_dict:
            cfg_dict["model_type"] = "gatv2"
        model_cfg = AttributeModelConfig(**cfg_dict)
        model = build_attribute_model(model_cfg, device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        x = load_node_embeddings(config.split_dir, config.embedding_mode).to(device)
        # Use test_split msg-passing graph for ranking (includes support edges
        # in the inductive support setting for GNN message passing on new nodes)
        edges = np.load(Path(config.split_dir) / "test_split" / "edges.npz")["edges"]
        if edges.shape[0] != 2:
            edges = edges.T
        edge_index = torch.from_numpy(edges).long().to(device)

        with torch.no_grad():
            z = model.encode(x, edge_index)
        use_gnn = True
    except Exception as e:
        print(f"Model load failed: {e}, using random")
        use_gnn = False

    results = []
    for t in tasks:
        if use_gnn:
            pairs = torch.tensor([[m, t["dataset_id"]] for m in t["models"]], dtype=torch.long, device=device).t()
            with torch.no_grad():
                scores = torch.sigmoid(model.decode(z, pairs)).cpu().numpy().flatten()
            pred = {m: float(s) for m, s in zip(t["models"], scores)}
        else:
            pred = {m: random.random() for m in t["models"]}

        ranked = sorted(pred.items(), key=lambda x: x[1], reverse=True)
        results.append(
            create_attribute_ranking_row(
                dataset_id=t["dataset_id"],
                metric_used=t["metric"],
                ranked_models=[
                    {"model_id": m, "expected_score": pred[m], "true_value": t["ground_truth"].get(m, 0)}
                    for m, _ in ranked
                ],
            )
        )

    emb_tag = "random" if config.embedding_mode == "random" else "emb"
    model_tag = config.gnn_model
    print_attribute_ranking_metrics(results, f"GNN Attribute Ranking ({model_tag}, {emb_tag})")
    save_attribute_rankings({"results": results, "model_used": use_gnn, "embedding_mode": config.embedding_mode}, output)
    return {"rankings": results, "output": str(output)}
