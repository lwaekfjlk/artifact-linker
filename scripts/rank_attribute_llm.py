#!/usr/bin/env python3
"""
Script for LLM-based attribute ranking.
"""

import argparse
import json
from pathlib import Path
from tqdm import tqdm

from artifact_graph.models.llm_attribute_ranker import LLMAttributeRanker
from artifact_graph.utils.graph_builder import load_nx_graph
from artifact_graph.utils.graph_utils import prepare_attribute_ranker_dataset
from artifact_graph.utils.evaluation_utils import (
    calculate_ndcg,
    calculate_map,
    calculate_ranking_correlation,
)


def run(
    graph_data_dir: Path,
    model_name: str,
    hops: int,
    use_info: bool,
    metric_name: str,
    max_models_per_dataset: int = 20,
):
    safe_model_name = model_name.replace("/", "_")
    output_file = Path(
        f"output/llm_attribute_rankings_{hops}hop_{safe_model_name}_{metric_name}.json"
    )

    G, node_metadata, edge_metadata = load_nx_graph(graph_data_dir=str(graph_data_dir))
    ranking_data = prepare_attribute_ranker_dataset(G, metric_name)

    if not ranking_data:
        print(f"No ranking data available for metric '{metric_name}'")
        return

    print(f"Total datasets to rank: {len(ranking_data)} (hops={hops}, use_info={use_info}, metric={metric_name})")

    ranker = LLMAttributeRanker(model_name=model_name, hop_number=hops, use_info=use_info)

    out_rows = []

    for dataset_id, models_to_rank in tqdm(ranking_data.items(), total=len(ranking_data), desc="Ranking models per dataset"):
        # Chunk models if there are too many for a single dataset
        chunks = [
            models_to_rank[i:i + max_models_per_dataset]
            for i in range(0, len(models_to_rank), max_models_per_dataset)
        ]
        
        for chunk_idx, chunk in enumerate(chunks):
            result = ranker.rank(
                dataset_id=dataset_id,
                models_to_rank=chunk,
                G=G,
                node_metadata=node_metadata,
                edge_metadata=edge_metadata,
                metric_name=metric_name,
            )
            
            if result:
                result["chunk_index"] = chunk_idx
                result["total_chunks"] = len(chunks)
            
            out_rows.append(result)

    # Calculate evaluation metrics
    print("\n--- Attribute Ranking Metrics ---")
    
    valid_results = [r for r in out_rows if r and r.get("ranked_models")]
    if valid_results:
        all_ndcg = []
        all_map = []
        all_kendall_tau = []
        all_spearman = []
        
        for result in valid_results:
            if "ranked_models" in result:
                ranked_models = result["ranked_models"]
                if not ranked_models:
                    continue
                
                # Extract predicted ranking and ground truth from the unified structure
                predicted_items_with_scores = []
                ground_truth = {}
                
                for item in ranked_models:
                    model_id = item["model_id"]
                    item_key = f"{model_id}_{result['dataset_id']}" # Create a unique key
                    predicted_items_with_scores.append((item_key, item.get("expected_score", 0)))
                    ground_truth[item_key] = item["true_value"]

                predicted_items = [item[0] for item in predicted_items_with_scores]
                relevant_items = set(ground_truth.keys())

                # Calculate NDCG and MAP (using top 10 as default)
                all_ndcg.append(calculate_ndcg(predicted_items, relevant_items, k=min(10, len(predicted_items))))
                all_map.append(calculate_map(predicted_items, relevant_items, k=min(10, len(predicted_items))))
                
                # Calculate ranking correlation
                try:
                    correlation_metrics = calculate_ranking_correlation(
                        predicted_items_with_scores, ground_truth
                    )
                    if "kendall_tau" in correlation_metrics:
                        all_kendall_tau.append(correlation_metrics["kendall_tau"])
                    if "spearman" in correlation_metrics:
                        all_spearman.append(correlation_metrics["spearman"])
                except Exception as e:
                    print(f"Warning: Could not calculate correlation metrics: {e}")
        
        # Print average metrics
        if all_ndcg: print(f"  - NDCG@10: {sum(all_ndcg) / len(all_ndcg):.4f}")
        if all_map: print(f"  - MAP@10: {sum(all_map) / len(all_map):.4f}")
        if all_kendall_tau: print(f"  - Kendall's Tau: {sum(all_kendall_tau) / len(all_kendall_tau):.4f}")
        if all_spearman: print(f"  - Spearman's Rho: {sum(all_spearman) / len(all_spearman):.4f}")
        
        print(f"  - Valid rankings: {len(valid_results)}/{len(out_rows)}")
    else:
        print("No valid rankings produced.")
    
    print("----------------------------------")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w") as f:
        json.dump(out_rows, f, indent=2)
    print(f"\nRankings saved to {output_file}")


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
        "--hops", type=int, choices=[0, 1], default=1, help="Number of hops for neighborhood context"
    )
    p.add_argument(
        "--no-info", action="store_false", dest="use_info", help="Disable using model/dataset info"
    )
    p.add_argument("--metric", default="accuracy", help="Metric name to rank by")
    p.add_argument("--max-models-per-dataset", type=int, default=5, help="Maximum models per dataset ranking chunk")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run(
        graph_data_dir=Path(a.graph_data_dir),
        model_name=a.model,
        hops=a.hops,
        use_info=a.use_info,
        metric_name=a.metric,
        max_models_per_dataset=a.max_models_per_dataset,
    )