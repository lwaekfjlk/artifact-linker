#!/usr/bin/env python3
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


class BaselineAttributeRanker:
    """
    Attribute ranker that ranks model-dataset pairs by model download counts.
    Higher downloads = higher predicted performance.
    """

    def __init__(self):
        pass

    def rank_edges_by_attribute(
        self,
        positive_edges: List[Tuple[str, str]],
        G,
        attribute_name: str,
        summaries: dict | None = None,
        max_edges_to_rank: int = 10,
    ) -> Optional[Dict[str, Any]]:
        """
        Rank model-dataset pairs by model download counts.

        Args:
            positive_edges: List of (model, dataset) pairs
            G: Graph containing node information
            attribute_name: Target attribute (used for metadata)
            summaries: Summary data (ignored for baseline)
            max_edges_to_rank: Maximum edges to rank

        Returns:
            Dictionary with ranked pairs and metadata
        """
        try:
            # Limit edges if needed
            edges_to_rank = (
                positive_edges[:max_edges_to_rank]
                if len(positive_edges) > max_edges_to_rank
                else positive_edges
            )

            # Get download counts for each model
            edges_with_downloads = []
            for model, dataset in edges_to_rank:
                downloads = G.nodes[model].get("downloads", 0) if model in G.nodes else 0
                edges_with_downloads.append((model, dataset, downloads))

            # Sort by downloads descending
            edges_with_downloads.sort(key=lambda x: x[2], reverse=True)

            # Create ranked pairs with expected scores based on normalized downloads
            if edges_with_downloads:
                max_downloads = max(downloads for _, _, downloads in edges_with_downloads)
                min_downloads = min(downloads for _, _, downloads in edges_with_downloads)
                download_range = (
                    max_downloads - min_downloads if max_downloads > min_downloads else 1
                )
            else:
                max_downloads = min_downloads = download_range = 1

            ranked_pairs = []
            for rank, (model, dataset, downloads) in enumerate(edges_with_downloads, 1):
                # Normalize downloads to 0.1-0.9 range for expected score
                if download_range > 0:
                    normalized_score = 0.1 + 0.8 * (downloads - min_downloads) / download_range
                else:
                    normalized_score = 0.5

                ranked_pairs.append(
                    {
                        "model": model,
                        "dataset": dataset,
                        "rank": rank,
                        "expected_score": round(normalized_score, 3),
                        "downloads": downloads,
                    }
                )

            return {
                "ranked_pairs": ranked_pairs,
                "reasoning": f"Ranked {len(ranked_pairs)} model-dataset pairs by model download counts",
                "attribute_name": attribute_name,
                "total_edges_ranked": len(edges_to_rank),
                "original_edges_count": len(positive_edges),
                "download_stats": {
                    "max_downloads": max_downloads,
                    "min_downloads": min_downloads,
                    "avg_downloads": sum(downloads for _, _, downloads in edges_with_downloads)
                    / len(edges_with_downloads)
                    if edges_with_downloads
                    else 0,
                },
            }

        except Exception as e:
            print(f"Error ranking edges by attribute: {e}")
            return None
