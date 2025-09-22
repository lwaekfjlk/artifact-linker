from __future__ import annotations

import random
from typing import Dict, List, Tuple

import networkx as nx
from tqdm import tqdm

from artifact_graph.utils.llm_client import call_llm
from artifact_graph.utils.llm_response_parser import parse_llm_response_to_json


class LLMAttributeRanker:
    """Attribute ranker for model-dataset pairs using LLM."""

    def __init__(
        self, model_name="openai/gpt-3.5-turbo", hop_number: int = 1, use_info: bool = True
    ):
        self.model_name = model_name
        self.hop_number = hop_number
        self.use_info = use_info

    def rank(
        self,
        ranking_data: List[Tuple[int, int, float]],
        G: nx.Graph,
        node_metadata: dict,
        edge_metadata: dict,
        metric_name: str,
        max_edges_to_rank: int = 20,
    ):
        """
        Rank positive edges by their expected attribute scores.
        
        Args:
            ranking_data: List of (model_id, dataset_id, true_metric_value) tuples.
            G: NetworkX graph with integer node IDs.
            node_metadata: Dictionary with node metadata.
            edge_metadata: Dictionary with edge metadata.
            metric_name: The name of the attribute to rank by.
            max_edges_to_rank: Maximum number of edges to include in a single ranking.
            
        Returns:
            List of ranking results.
        """
        # Split into chunks if there are too many edges
        chunks = [
            ranking_data[i:i + max_edges_to_rank]
            for i in range(0, len(ranking_data), max_edges_to_rank)
        ]
        
        results = []
        
        for chunk_idx, chunk in enumerate(tqdm(chunks, desc="Ranking edge chunks")):
            try:
                # Shuffle to avoid ordering bias
                chunk_shuffled = chunk.copy()
                random.shuffle(chunk_shuffled)

                # Extract edge information
                edge_info = {}
                for model_id, dataset_id, true_value in chunk_shuffled:
                    model_name = node_metadata.get(model_id, {}).get("name")
                    dataset_name = node_metadata.get(dataset_id, {}).get("name")
                    model_info = node_metadata.get(model_id, {}).get("info")
                    dataset_info = node_metadata.get(dataset_id, {}).get("info")
                    
                    # Get edge metadata
                    edge_key = tuple(sorted((model_id, dataset_id)))
                    edge_meta = edge_metadata.get(edge_key, {})
                    
                    edge_info[(model_id, dataset_id)] = {
                        "model_name": model_name,
                        "dataset_name": dataset_name,
                        "model_info": model_info,
                        "dataset_info": dataset_info,
                        "edge_metadata": edge_meta,
                        "true_value": true_value,
                    }

                prompt = self._build_attribute_ranking_prompt(
                    chunk_shuffled, edge_info, metric_name
                )

                messages = [{"role": "user", "content": prompt}]
                response = call_llm(messages, model=self.model_name, agent_name="attribute_ranker")

                if not response["success"]:
                    print(f"Warning: LLM attribute ranking call failed for chunk {chunk_idx}. Error: {response.get('error')}")
                    ranking_result = None
                else:
                    answer = response["content"].strip()
                    ranking_result = self._parse_attribute_ranking_answer(answer, chunk_shuffled, edge_info, metric_name)

                # Add metadata
                if ranking_result:
                    ranking_result.update({
                        "chunk_index": chunk_idx,
                        "metric_name": metric_name,
                        "total_edges_ranked": len(chunk_shuffled),
                    })

                results.append(ranking_result)

            except Exception as e:
                print(f"Error ranking chunk {chunk_idx}: {e}")
                results.append(None)

        return results

    def _build_attribute_ranking_prompt(
        self,
        edges_to_rank: List[Tuple[int, int, float]],
        edge_info: Dict,
        metric_name: str,
    ):
        prompt = f"Please rank the following {len(edges_to_rank)} model-dataset pairs by their expected {metric_name} performance (highest {metric_name} first):\n\n"

        for i, (model_id, dataset_id, _) in enumerate(edges_to_rank, 1):
            info = edge_info[(model_id, dataset_id)]
            model_name = info["model_name"]
            dataset_name = info["dataset_name"]
            
            prompt += f"{i}. Model: {model_name}, Dataset: {dataset_name}\n"

            if self.use_info:
                if info["model_info"]:
                    prompt += f"   Model description: {info['model_info'][:200]}{'...' if len(info['model_info']) > 200 else ''}\n"
                if info["dataset_info"]:
                    prompt += f"   Dataset description: {info['dataset_info'][:200]}{'...' if len(info['dataset_info']) > 200 else ''}\n"
                
                # Add edge metadata if available
                if info["edge_metadata"]:
                    prompt += f"   Evaluation config: {info['edge_metadata']}\n"

            prompt += "\n"

        prompt += f"Consider the compatibility between each model and dataset, as well as the model's capabilities and the dataset's characteristics when predicting {metric_name} performance.\n\n"

        prompt += "Provide your answer as a JSON object with the following structure:"
        prompt += f"""
{{
  "ranked_pairs": [
    {{"model": "model1", "dataset": "dataset1", "rank": 1, "expected_score": 0.95}},
    {{"model": "model2", "dataset": "dataset2", "rank": 2, "expected_score": 0.87}},
    ...
  ],
  "reasoning": "Brief explanation of your ranking criteria and key decisions"
}}

The 'ranked_pairs' list should contain all model-dataset pairs ordered from highest to lowest expected {metric_name} score.
Include an 'expected_score' (float between 0 and 1) for each pair representing your predicted {metric_name} value."""

        return prompt

    def _parse_attribute_ranking_answer(
        self, answer: str, original_edges: List[Tuple[int, int, float]], edge_info: Dict, metric_name: str
    ):
        result_json = parse_llm_response_to_json(answer)
        if not result_json:
            print(f"Warning: Could not parse LLM attribute ranking output. Output was: {answer}")
            return None

        try:
            ranked_pairs = result_json.get("ranked_pairs", [])
            reasoning = result_json.get("reasoning", "")

            if not isinstance(ranked_pairs, list):
                return None

            # Create name to ID mapping
            name_to_edge = {}
            for model_id, dataset_id, true_value in original_edges:
                info = edge_info[(model_id, dataset_id)]
                model_name = info["model_name"]
                dataset_name = info["dataset_name"]
                name_to_edge[(model_name, dataset_name)] = (model_id, dataset_id)

            # Validate and normalize the ranking
            original_edges_names = set(name_to_edge.keys())
            valid_ranked_pairs = []

            for item in ranked_pairs:
                if isinstance(item, dict):
                    model_name = item.get("model")
                    dataset_name = item.get("dataset")
                    rank = item.get("rank")
                    expected_score = item.get("expected_score")

                    if model_name and dataset_name and (model_name, dataset_name) in original_edges_names:
                        model_id, dataset_id = name_to_edge[(model_name, dataset_name)]
                        true_value = edge_info[(model_id, dataset_id)]["true_value"]
                        
                        valid_ranked_pairs.append({
                            "model_id": model_id,
                            "dataset_id": dataset_id,
                            "model_name": model_name,
                            "dataset_name": dataset_name,
                            "rank": rank,
                            "expected_score": expected_score,
                            "true_value": true_value,
                        })

            # Check if we have all original edges
            ranked_edges_names = {(item["model_name"], item["dataset_name"]) for item in valid_ranked_pairs}
            missing_edges = original_edges_names - ranked_edges_names

            if missing_edges:
                print(f"Warning: Some edges missing from ranking: {missing_edges}")
                # Add missing edges at the end with lowest scores
                for model_name, dataset_name in missing_edges:
                    model_id, dataset_id = name_to_edge[(model_name, dataset_name)]
                    true_value = edge_info[(model_id, dataset_id)]["true_value"]
                    valid_ranked_pairs.append({
                        "model_id": model_id,
                        "dataset_id": dataset_id,
                        "model_name": model_name,
                        "dataset_name": dataset_name,
                        "rank": len(valid_ranked_pairs) + 1,
                        "expected_score": 0.5,  # Default middle score
                        "true_value": true_value,
                    })

            return {"ranked_pairs": valid_ranked_pairs, "reasoning": reasoning}

        except (ValueError, TypeError) as e:
            print(f"Warning: Could not process attribute ranking JSON. Error: {e}")
            return None
