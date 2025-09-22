#!/usr/bin/env python3
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional


class BaselineLinkRanker:
    """
    Ranker that sorts models by their download counts (highest first).
    """

    def __init__(self):
        pass

    def rank_models_for_dataset(
        self,
        dataset_name: str,
        G,
        summaries: dict | None = None,
        num_negative_samples: int = 5,
        max_models_to_rank: int = 10,
    ) -> Optional[Dict[str, Any]]:
        """
        Rank models for a dataset based on download counts.

        Args:
            dataset_name: Target dataset name
            G: Graph containing model-dataset connections
            summaries: Summary data (ignored for baseline)
            num_negative_samples: Number of negative samples
            max_models_to_rank: Maximum models to rank

        Returns:
            Dictionary with ranked models and metadata
        """
        try:
            # Find neighbor models (positive samples)
            neighbor_models = []
            all_models = [n for n, d in G.nodes(data=True) if d.get("type") == "model"]

            for neighbor in G.neighbors(dataset_name):
                if G.nodes[neighbor].get("type") == "model":
                    neighbor_models.append(neighbor)

            # Sample negative models
            connected_models = set(neighbor_models)
            unconnected_models = [m for m in all_models if m not in connected_models]

            actual_negative_samples = min(num_negative_samples, len(unconnected_models))
            negative_models = random.sample(unconnected_models, actual_negative_samples)

            # Combine models
            all_models_to_rank = neighbor_models + negative_models
            if len(all_models_to_rank) > max_models_to_rank:
                if len(neighbor_models) >= max_models_to_rank:
                    all_models_to_rank = neighbor_models[:max_models_to_rank]
                else:
                    remaining_slots = max_models_to_rank - len(neighbor_models)
                    negative_models = negative_models[:remaining_slots]
                    all_models_to_rank = neighbor_models + negative_models

            # Sort by download counts (highest first)
            models_with_downloads = []
            for model in all_models_to_rank:
                downloads = G.nodes[model].get("downloads", 0)
                models_with_downloads.append((model, downloads))

            # Sort by downloads descending
            models_with_downloads.sort(key=lambda x: x[1], reverse=True)
            ranked_models = [model for model, _ in models_with_downloads]

            return {
                "ranked_models": ranked_models,
                "reasoning": f"Ranked {len(ranked_models)} models by download counts (highest first)",
                "dataset_name": dataset_name,
                "neighbor_models": neighbor_models,
                "negative_models": negative_models,
                "total_models_ranked": len(all_models_to_rank),
                "download_counts": {model: downloads for model, downloads in models_with_downloads},
            }

        except Exception as e:
            print(f"Error ranking models for dataset {dataset_name}: {e}")
            return None
