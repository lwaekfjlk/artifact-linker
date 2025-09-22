#!/usr/bin/env python3
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


class BaselineAttributePredictor:
    """
    Attribute predictor that predicts performance values based on model download counts.
    Higher downloads = higher predicted performance.
    """

    def __init__(self, min_score: float = 0.1, max_score: float = 0.9):
        self.min_score = min_score
        self.max_score = max_score

    def predict(
        self,
        edge_pairs: List[Tuple[str, str]],
        G=None,
        mode="simple",
        metric_name=None,
        summaries: dict | None = None,
    ) -> List[Optional[Dict[str, Any]]]:
        """
        Predict attribute values based on model download counts.

        Args:
            edge_pairs: List of (model, dataset) pairs
            G: Graph containing node information
            mode: Prediction mode (ignored for baseline)
            metric_name: Target metric name
            summaries: Summary data (ignored for baseline)

        Returns:
            List of prediction results
        """
        results = []

        # Get all download counts to normalize
        all_downloads = []
        for model_name, _ in edge_pairs:
            if G and model_name in G.nodes:
                downloads = G.nodes[model_name].get("downloads", 0)
                all_downloads.append(downloads)
            else:
                all_downloads.append(0)

        # Calculate normalization range
        if all_downloads:
            max_downloads = max(all_downloads)
            min_downloads = min(all_downloads)
            download_range = max_downloads - min_downloads if max_downloads > min_downloads else 1
        else:
            max_downloads = min_downloads = download_range = 1

        for i, (model_name, dataset_name) in enumerate(edge_pairs):
            try:
                downloads = all_downloads[i]

                # Normalize downloads to score range
                if download_range > 0:
                    normalized_score = self.min_score + (self.max_score - self.min_score) * (
                        downloads - min_downloads
                    ) / download_range
                else:
                    normalized_score = (self.min_score + self.max_score) / 2

                reason = f"Model {model_name} has {downloads} downloads, normalized to score {normalized_score:.3f}"

                result = {
                    "prediction": round(normalized_score, 3),
                    "reason": reason,
                    "downloads": downloads,
                    "metric_name": metric_name or "unknown",
                }
                results.append(result)

            except Exception as e:
                print(f"Error predicting for ({model_name}, {dataset_name}): {e}")
                results.append(None)

        return results
