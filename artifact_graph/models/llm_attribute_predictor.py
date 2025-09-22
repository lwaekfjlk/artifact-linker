from __future__ import annotations

import networkx as nx
from tqdm import tqdm

from artifact_graph.utils.llm_client import call_llm
from artifact_graph.utils.llm_response_parser import parse_llm_response_to_json


class LLMAttributePredictor:
    """Attribute value predictor using LLM."""

    def __init__(
        self, model_name="openai/gpt-3.5-turbo", hop_number: int = 1, use_info: bool = True
    ):
        self.model_name = model_name
        self.hop_number = hop_number
        self.use_info = use_info

    def predict(
        self,
        edge_pairs,
        G: nx.Graph,
        node_metadata: dict,
        edge_metadata: dict,
        metric_name: str,
    ):
        """Predict attribute values for model-dataset pairs."""
        results = []
        for model_id, dataset_id in tqdm(edge_pairs, desc="Predicting Attributes"):
            try:
                model_name = node_metadata.get(model_id, {}).get("name")
                dataset_name = node_metadata.get(dataset_id, {}).get("name")
                model_info = node_metadata.get(model_id, {}).get("info")
                dataset_info = node_metadata.get(dataset_id, {}).get("info")

                model_neighbors = None
                dataset_neighbors = None
                if self.hop_number > 0:
                    model_neighbors = []
                    for neighbor_id in G.neighbors(model_id):
                        edge_key = tuple(sorted((model_id, neighbor_id)))
                        if (
                            neighbor_id != dataset_id
                            and G.nodes[neighbor_id].get("type") == "dataset"
                            and metric_name in G.edges[model_id, neighbor_id]
                        ):
                            neighbor_name = node_metadata.get(neighbor_id, {}).get("name")
                            metric_val = G.edges[model_id, neighbor_id][metric_name]
                            meta = edge_metadata.get(edge_key, {})
                            model_neighbors.append((neighbor_name, metric_val, meta))

                    dataset_neighbors = []
                    for neighbor_id in G.neighbors(dataset_id):
                        edge_key = tuple(sorted((neighbor_id, dataset_id)))
                        if (
                            neighbor_id != model_id
                            and G.nodes[neighbor_id].get("type") == "model"
                            and metric_name in G.edges[neighbor_id, dataset_id]
                        ):
                            neighbor_name = node_metadata.get(neighbor_id, {}).get("name")
                            metric_val = G.edges[neighbor_id, dataset_id][metric_name]
                            meta = edge_metadata.get(edge_key, {})
                            dataset_neighbors.append((neighbor_name, metric_val, meta))

                prompt = self._build_prompt(
                    model_name=model_name,
                    dataset_name=dataset_name,
                    model_info=model_info,
                    dataset_info=dataset_info,
                    model_neighbors=model_neighbors,
                    dataset_neighbors=dataset_neighbors,
                    metric_name=metric_name,
                )
                breakpoint()

                messages = [{"role": "user", "content": prompt}]
                response = call_llm(
                    messages, model=self.model_name, agent_name="attribute_predictor"
                )

                if not response["success"]:
                    print(
                        f"Warning: LLM call failed for ({model_name}, {dataset_name}). Error: {response.get('error')}"
                    )
                    prediction_result = None
                else:
                    answer = response["content"].strip()
                    prediction_result = self._parse_llm_answer(answer, model_name, dataset_name)

                results.append(prediction_result)

            except Exception as e:
                print(f"Error predicting for ({model_id}, {dataset_id}): {e}")
                results.append(None)

        return results

    def _build_prompt(
        self,
        model_name,
        dataset_name,
        model_info=None,
        dataset_info=None,
        model_neighbors=None,
        dataset_neighbors=None,
        metric_name=None,
    ):
        metric_str = metric_name if metric_name else "performance"
        prediction_instruction = f"Please predict the expected {metric_str} that this model would achieve on this dataset. Provide your answer as a JSON object with two keys: 'prediction' (a float between 0 and 1) and 'reason' (a brief explanation of your reasoning)."

        prompt = f"Given a machine learning model named '{model_name}' and a dataset named '{dataset_name}'."
        
        if self.use_info:
            if model_info:
                prompt += f"\n\nMore information about this model: {model_info}"
            if dataset_info:
                prompt += f"\n\nMore information about this dataset: {dataset_info}"

        if self.hop_number > 0:
            prompt += f"\nThe model's performance on other datasets (metric: {metric_str}):\n"
            if model_neighbors:
                for ds, acc, meta in model_neighbors:
                    meta_str = f" (config: {meta})" if meta else ""
                    prompt += f"- {ds}: {acc:.2f}{meta_str}\n"
            else:
                prompt += "- (no other datasets)\n"
            prompt += "The dataset's performance with other models:\n"
            if dataset_neighbors:
                for mdl, acc, meta in dataset_neighbors:
                    meta_str = f" (config: {meta})" if meta else ""
                    prompt += f"- {mdl}: {acc:.2f}{meta_str}\n"
            else:
                prompt += "- (no other models)\n"

        prompt += f"\n{prediction_instruction}"
        return prompt

    def _parse_llm_answer(self, answer, model_name, dataset_name):
        result_json = parse_llm_response_to_json(answer)
        if not result_json:
            print(
                f"Warning: Could not parse LLM JSON output for ({model_name}, {dataset_name}). Output was: {answer}"
            )
            return None
        try:
            prediction = result_json.get("prediction")
            reason = result_json.get("reason", "")

            if prediction is None:
                return None

            prob = float(prediction)
            final_prediction = max(0.0, min(1.0, prob))
            return {"prediction": final_prediction, "reason": reason}

        except (ValueError, TypeError):
            print(
                f"Warning: Could not process parsed JSON for ({model_name}, {dataset_name}). JSON was: {result_json}"
            )
            return None
