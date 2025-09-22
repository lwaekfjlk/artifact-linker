#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np

from artifact_graph.models.llm_attribute_predictor import LLMAttributePredictor
from artifact_graph.utils.graph_builder import load_nx_graph
from artifact_graph.utils.evaluation_utils import calculate_mse
from artifact_graph.utils.graph_utils import prepare_attribute_predictor_dataset, create_safe_filename

Edge = Tuple[int, int]


def run(
    graph_data_dir: Path,
    model_name: str,
    hops: int,
    use_info: bool,
    metric_name: str,
    max_pairs: int,
):
    safe_model_name = model_name.replace("/", "_")
    output_file = Path(
        f"output/llm_attribute_predictions_{hops}hop_{safe_model_name}_{metric_name}.json"
    )

    G, node_metadata, edge_metadata = load_nx_graph(graph_data_dir=str(graph_data_dir))
    edges_to_predict, true_metrics = prepare_attribute_predictor_dataset(G, metric_name)
    if not edges_to_predict:
        return

    if max_pairs > 0:
        edges_to_predict = edges_to_predict[:max_pairs]
        true_metrics = true_metrics[:max_pairs]

    print(f"Total pairs to predict: {len(edges_to_predict)} (hops={hops}, use_info={use_info}, metric={metric_name})")

    predictor = LLMAttributePredictor(
        model_name=model_name, hop_number=hops, use_info=use_info
    )
    predicted_results = predictor.predict(
        edges_to_predict,
        G=G,
        node_metadata=node_metadata,
        edge_metadata=edge_metadata,
        metric_name=metric_name,
    )

    out_rows = []
    valid_predictions = []
    valid_true_metrics = []

    for edge, true_metric, result in zip(edges_to_predict, true_metrics, predicted_results):
        model_id, dataset_id = edge
        row = {
            "model_id": model_id,
            "dataset_id": dataset_id,
            "metric_name": metric_name,
            "true_metric": true_metric,
            "predicted_metric": None,
            "reason": "",
            "status": "Failed",
        }
        if result and result.get("prediction") is not None:
            pred_metric = result["prediction"]
            valid_predictions.append(pred_metric)
            valid_true_metrics.append(true_metric)
            row.update(
                {
                    "predicted_metric": pred_metric,
                    "reason": result.get("reason", ""),
                    "status": "Success",
                }
            )
        out_rows.append(row)

    if valid_predictions:
        metrics = {"mse": calculate_mse(valid_true_metrics, valid_predictions)}
        print("\n--- Regression Metrics ---")
        for k, v in metrics.items():
            print(f"  - {k.upper()}: {v:.4f}")
        print("--------------------------")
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
        default="openai/gpt-4o",
        choices=[
            "openai/gpt-4o",
            "openai/gpt-3.5-turbo",
            "Qwen/Qwen2.5-72B-Instruct-Turbo",
        ],
    )
    p.add_argument(
        "--hops", type=int, choices=[0, 1], default=1, help="Number of hops for neighborhood context (0 or 1)"
    )
    p.add_argument(
        "--no-info", action="store_false", dest="use_info", help="Disable using model/dataset info in the prompt"
    )
    p.add_argument("--metric", default="accuracy")
    p.add_argument(
        "--max-pairs",
        type=int,
        default=0,
        help="Cap the number of pairs to predict (0 for no limit)",
    )
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run(
        graph_data_dir=Path(a.graph_data_dir),
        model_name=a.model,
        hops=a.hops,
        use_info=a.use_info,
        metric_name=a.metric,
        max_pairs=a.max_pairs,
    )
