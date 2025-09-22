#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
from tqdm import tqdm
from artifact_graph.models.llm_attribute_predictor import LLMAttributePredictor
from artifact_graph.utils.graph_builder import load_nx_graph
from artifact_graph.utils.evaluation_utils import (
    calculate_mse,
    calculate_mae,
    calculate_rmse,
    calculate_mape,
    calculate_r_squared,
    calculate_mean_absolute_difference,
)
from artifact_graph.utils.graph_utils import prepare_attribute_predictor_dataset, create_safe_filename

Edge = Tuple[int, int]


def run(
    graph_data_dir: Path,
    model_name: str,
    hops: int,
    use_info: bool,
    metric_name: str | None,
    max_pairs: int,
):
    safe_model_name = model_name.replace("/", "_")
    metric_suffix = "all_metrics" if metric_name is None else metric_name
    output_file = Path(
        f"output/llm_attribute_predictions_{hops}hop_{safe_model_name}_{metric_suffix}.json"
    )

    G, node_metadata, edge_metadata = load_nx_graph(graph_data_dir=str(graph_data_dir))
    edges_to_predict, true_metrics, metric_names = prepare_attribute_predictor_dataset(G, metric_name)

    if not edges_to_predict:
        return

    if max_pairs > 0:
        edges_to_predict = edges_to_predict[:max_pairs]
        true_metrics = true_metrics[:max_pairs]
        metric_names = metric_names[:max_pairs]

    if metric_name is None:
        print(f"Total pairs to predict: {len(edges_to_predict)} across {len(set(metric_names))} different metrics (hops={hops}, use_info={use_info})")
        print(f"Metrics found: {sorted(set(metric_names))}")
    else:
        print(f"Total pairs to predict: {len(edges_to_predict)} (hops={hops}, use_info={use_info}, metric={metric_name})")

    predictor = LLMAttributePredictor(
        model_name=model_name, hop_number=hops, use_info=use_info
    )

    out_rows = []
    valid_predictions = []
    valid_true_metrics = []

    # Always predict one edge-metric pair at a time
    for edge, true_metric, current_metric_name in tqdm(zip(edges_to_predict, true_metrics, metric_names), 
                                                       total=len(edges_to_predict), 
                                                       desc="Predicting attributes"):
        model_id, dataset_id = edge
        row = {
            "model_id": model_id,
            "dataset_id": dataset_id,
            "metric_name": current_metric_name,
            "true_metric": true_metric,
            "predicted_metric": None,
            "reason": "",
            "status": "Failed",
        }
        
        # Predict this single edge-metric pair
        result = predictor.predict(
            model_id,
            dataset_id,
            G=G,
            node_metadata=node_metadata,
            edge_metadata=edge_metadata,
            metric_name=current_metric_name,
        )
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
        # Calculate comprehensive regression metrics
        metrics = {
            "mse": calculate_mse(valid_predictions, valid_true_metrics),
            "mae": calculate_mae(valid_predictions, valid_true_metrics),
            "rmse": calculate_rmse(valid_predictions, valid_true_metrics),
            "mape": calculate_mape(valid_predictions, valid_true_metrics),
            "r_squared": calculate_r_squared(valid_predictions, valid_true_metrics),
            "mean_abs_diff": calculate_mean_absolute_difference(valid_predictions, valid_true_metrics),
        }
        
        print("\n--- Regression Metrics ---")
        print(f"  - MSE (Mean Squared Error): {metrics['mse']:.4f}")
        print(f"  - MAE (Mean Absolute Error): {metrics['mae']:.4f}")
        print(f"  - RMSE (Root Mean Squared Error): {metrics['rmse']:.4f}")
        if metrics['mape'] != float('inf'):
            print(f"  - MAPE (Mean Absolute Percentage Error): {metrics['mape']:.2f}%")
        else:
            print(f"  - MAPE: Undefined (zero true values)")
        print(f"  - R² (R-squared): {metrics['r_squared']:.4f}")
        print(f"  - Mean Absolute Difference: {metrics['mean_abs_diff']:.4f}")
        print(f"  - Valid predictions: {len(valid_predictions)}/{len(out_rows)}")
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
    p.add_argument("--metric", default="accuracy", help="Metric name to predict (use 'auto' to use first available metric)")
    p.add_argument(
        "--max-pairs",
        type=int,
        default=10,
        help="Cap the number of pairs to predict (0 for no limit)",
    )
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    
    # Handle 'auto' metric selection
    metric_name = None if a.metric == "auto" else a.metric
    
    run(
        graph_data_dir=Path(a.graph_data_dir),
        model_name=a.model,
        hops=a.hops,
        use_info=a.use_info,
        #metric_name=metric_name,
        metric_name=None,
        max_pairs=a.max_pairs,
    )
