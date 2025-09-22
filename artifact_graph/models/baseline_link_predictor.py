#!/usr/bin/env python3
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple


class BaselineLinkPredictor:
    """
    Binary predictor that uses download counts as the decision criterion.
    Predicts 'connected' if model has high downloads, 'not connected' otherwise.
    """

    def __init__(self, download_threshold: int = 1000):
        self.download_threshold = download_threshold

    def predict(
        self,
        edge_pairs: List[Tuple[str, str]],
        G=None,
        mode="simple",
        summaries: dict | None = None,
    ) -> List[Optional[Dict[str, Any]]]:
        """
        Predict binary connections based on model download counts.

        Args:
            edge_pairs: List of (model, dataset) pairs
            G: Graph (used to get download info if available)
            mode: Prediction mode (ignored for baseline)
            summaries: Summary data (ignored for baseline)

        Returns:
            List of prediction results
        """
        results = []

        for model_name, dataset_name in edge_pairs:
            try:
                # Get download count from graph node attributes
                downloads = 0
                if G and model_name in G.nodes:
                    downloads = G.nodes[model_name].get("downloads", 0)

                # Simple threshold-based prediction
                prediction = downloads >= self.download_threshold

                reason = f"Model {model_name} has {downloads} downloads (threshold: {self.download_threshold})"

                result = {"prediction": prediction, "reason": reason, "downloads": downloads}
                results.append(result)

            except Exception as e:
                print(f"Error predicting for ({model_name}, {dataset_name}): {e}")
                results.append(None)

        return results
