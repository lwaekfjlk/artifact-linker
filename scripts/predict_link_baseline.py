#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tqdm import tqdm
from typing import Tuple

from artifact_graph.models.baseline_link_predictor import BaselineLinkPredictor
from artifact_graph.utils.graph_builder import load_nx_graph
from artifact_graph.utils.graph_utils import prepare_link_predictor_dataset
from artifact_graph.utils.evaluation_utils import evaluate_binary_classification

Edge = Tuple[int, int]

def run(
    graph_data_dir: Path,
    mode: str,
    max_pairs: int,
    seed: int,
    **kwargs
):
    output_file = Path(
        f"output/final_results/baseline_link_predictions_{mode}.json"
    )

    G, node_metadata, _ = load_nx_graph(graph_data_dir=str(graph_data_dir))
    edges, labels = prepare_link_predictor_dataset(G, seed=seed, max_pairs=max_pairs)
    
    if not edges:
        print("No edges to predict.")
        return

    print(f"Total pairs to predict: {len(edges)} (mode={mode})")

    predictor = BaselineLinkPredictor(mode=mode, **kwargs)

    out_rows = []
    y_true, y_pred = [], []
    
    for (m, d), y in tqdm(zip(edges, labels), total=len(edges), desc="Predicting links (baseline)"):
        result = predictor.predict(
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

        if result and (result.get("prediction") is not None):
            pred_label = 1 if bool(result["prediction"]) else 0
            y_true.append(y)
            y_pred.append(pred_label)
            row.update(
                {
                    "predicted_label": pred_label,
                    "reason": result.get("reason", ""),
                    "status": "Success",
                }
            )
        out_rows.append(row)

    if y_pred:
        metrics = evaluate_binary_classification(y_true, y_pred)
        print("\n--- Binary Classification Metrics (Baseline) ---")
        for k, v in metrics.items():
            print(f"  - {k.capitalize()}: {v:.4f}")
        print("---------------------------------------------")
    else:
        print("No valid predictions produced.")

    # Convert numpy types to native Python types for JSON serialization
    def convert_numpy_types(obj):
        if isinstance(obj, dict):
            return {k: convert_numpy_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy_types(v) for v in obj]
        elif hasattr(obj, 'item'):  # numpy scalar
            return obj.item()
        elif hasattr(obj, 'tolist'):  # numpy array
            return obj.tolist()
        else:
            return obj
    
    serializable_rows = convert_numpy_types(out_rows)
    
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w") as f:
        json.dump(serializable_rows, f, indent=2)
    print(f"\nPredictions saved to {output_file}")


def parse_args():
    p = argparse.ArgumentParser(description="Run Baseline Link Predictor")
    p.add_argument("--graph-data-dir", default="output/artifact_graph_data")
    p.add_argument(
        "--mode",
        default="downloads",
        choices=["downloads", "common_neighbors", "jaccard", "adamic_adar", 
                "preferential_attachment", "resource_allocation", "katz"],
        help="Prediction mode",
    )
    # Download-based parameters
    p.add_argument(
        "--model-download-threshold",
        type=int,
        default=500,
        help="Download threshold for models (downloads mode only)",
    )
    p.add_argument(
        "--dataset-download-threshold",
        type=int,
        default=1000,
        help="Download threshold for datasets (downloads mode only)",
    )
    # Graph-based parameters
    p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="General threshold for graph-based methods",
    )
    p.add_argument(
        "--beta",
        type=float,
        default=0.1,
        help="Beta parameter for Katz centrality",
    )
    p.add_argument(
        "--max-pairs",
        type=int,
        default=500000,
        help="Cap the number of pairs to predict (0 for no limit)",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed for negative sampling")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    
    # Prepare mode-specific kwargs
    kwargs = {}
    if a.mode == "downloads":
        kwargs["model_download_threshold"] = a.model_download_threshold
        kwargs["dataset_download_threshold"] = a.dataset_download_threshold
    elif a.threshold is not None:
        kwargs["threshold"] = a.threshold
    
    if a.mode == "katz":
        kwargs["beta"] = a.beta
    
    run(
        graph_data_dir=Path(a.graph_data_dir),
        mode=a.mode,
        max_pairs=a.max_pairs,
        seed=a.seed,
        **kwargs
    )
