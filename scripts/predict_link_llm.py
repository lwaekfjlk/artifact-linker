#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List
from tqdm import tqdm

from artifact_graph.models.llm_link_predictor import LLMLinkPredictor
from artifact_graph.utils.graph_builder import load_nx_graph
from artifact_graph.utils.graph_utils import (
    create_safe_filename,
    prepare_link_predictor_dataset,
)
from artifact_graph.utils.evaluation_utils import evaluate_binary_classification


def run(
    graph_data_dir: Path,
    model_name: str,
    hops: int,
    use_info: bool,
    metric_name: str,
    seed: int,
    max_pairs: int,
):
    safe_model_name = create_safe_filename(model_name)
    output_file = Path(f"output/llm_link_predictions_{hops}hop_{safe_model_name}.json")

    G, node_metadata, _ = load_nx_graph(graph_data_dir=str(graph_data_dir))

    edges, labels = prepare_link_predictor_dataset(G, seed=seed, max_pairs=max_pairs)

    print(f"Total pairs to predict: {len(edges)}  (hops={hops}, use_info={use_info}, metric={metric_name})")

    link_predictor = LLMLinkPredictor(model_name=model_name, hop_number=hops, use_info=use_info)

    out_rows = []
    y_true, y_pred = [], []
    
    for (m, d), y in tqdm(zip(edges, labels), total=len(edges), desc="Predicting links"):
        obj = link_predictor.predict(
            model_id=m,
            dataset_id=d,
            G=G,
            node_metadata=node_metadata,
        )
        row = {
            "model_id": m,
            "dataset_id": d,
            "model_name": node_metadata.get(m, {}).get("name"),
            "dataset_name": node_metadata.get(d, {}).get("name"),
            "true_label": y,
            "predicted_label": None,
            "reason": "",
            "status": "Failed",
        }
        if obj and (obj.get("prediction") is not None):
            pred_label = 1 if bool(obj["prediction"]) else 0
            y_true.append(y)
            y_pred.append(pred_label)
            row.update(
                {
                    "predicted_label": pred_label,
                    "reason": obj.get("reason", ""),
                    "status": "Success",
                }
            )
        out_rows.append(row)

    if y_pred:
        metrics = evaluate_binary_classification(y_true, y_pred)
        print("\n--- Binary Classification Metrics ---")
        for k, v in metrics.items():
            print(f"  - {k.capitalize()}: {v:.4f}")
        print("------------------------------------")
    else:
        print("No valid predictions produced.")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w") as f:
        json.dump(out_rows, f, indent=2)
    print(f"\nPredictions saved to {output_file}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--graph-data-dir", default="output/artifact_graph_data")
    p.add_argument(
        "--model",
        choices=["openai/gpt-4o", "openai/o3", "Qwen/Qwen2.5-72B-Instruct-Turbo"],
        default="openai/gpt-4o",
    )
    p.add_argument(
        "--hops", type=int, choices=[0, 1, 2], default=1, help="Number of hops for neighborhood context"
    )
    p.add_argument(
        "--no-info", action="store_false", dest="use_info", help="Disable using model/dataset info in the prompt"
    )
    p.add_argument("--metric", default="accuracy")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-pairs", type=int, default=5)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run(
        graph_data_dir=Path(a.graph_data_dir),
        model_name=a.model,
        hops=a.hops,
        use_info=a.use_info,
        metric_name=a.metric,
        seed=a.seed,
        max_pairs=a.max_pairs,
    )
