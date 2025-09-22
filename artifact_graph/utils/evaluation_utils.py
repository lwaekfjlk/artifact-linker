#!/usr/bin/env python3
#!/usr/bin/env python3
from __future__ import annotations

import math
from typing import List, Tuple, Dict, Any, Optional

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


try:
    from scipy.stats import kendalltau, spearmanr
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    kendalltau = None
    spearmanr = None

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    np = None


def calculate_ndcg(ranked_items: List[Any], relevant_items: set, k: Optional[int] = None) -> float:
    """
    Calculate Normalized Discounted Cumulative Gain (NDCG).
    
    Args:
        ranked_items: List of items in ranked order
        relevant_items: Set of relevant items
        k: Consider only top k items (None for all items)
        
    Returns:
        NDCG score
    """
    if k is not None:
        ranked_items = ranked_items[:k]
    
    if not ranked_items or not relevant_items:
        return 0.0
    
    # Calculate DCG
    dcg = 0.0
    for i, item in enumerate(ranked_items):
        if item in relevant_items:
            dcg += 1.0 / math.log2(i + 2)  # i+2 because log2(1) = 0
    
    # Calculate IDCG (ideal DCG)
    num_relevant = min(len(relevant_items), len(ranked_items))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(num_relevant))
    
    return dcg / idcg if idcg > 0 else 0.0


def calculate_map(ranked_items: List[Any], relevant_items: set, k: Optional[int] = None) -> float:
    """
    Calculate Mean Average Precision (MAP).
    
    Args:
        ranked_items: List of items in ranked order
        relevant_items: Set of relevant items
        k: Consider only top k items (None for all items)
        
    Returns:
        MAP score
    """
    if k is not None:
        ranked_items = ranked_items[:k]
    
    if not ranked_items or not relevant_items:
        return 0.0
    
    relevant_count = 0
    precision_sum = 0.0
    
    for i, item in enumerate(ranked_items):
        if item in relevant_items:
            relevant_count += 1
            precision_at_i = relevant_count / (i + 1)
            precision_sum += precision_at_i
    
    return precision_sum / len(relevant_items) if relevant_items else 0.0


def calculate_recall_at_k(ranked_items: List[Any], relevant_items: set, k: int) -> float:
    """
    Calculate Recall@K.
    
    Args:
        ranked_items: List of items in ranked order
        relevant_items: Set of relevant items
        k: Number of top items to consider
        
    Returns:
        Recall@K score
    """
    if not relevant_items:
        return 0.0
    
    top_k = ranked_items[:k]
    relevant_in_top_k = sum(1 for item in top_k if item in relevant_items)
    return relevant_in_top_k / len(relevant_items)


def calculate_precision_at_k(ranked_items: List[Any], relevant_items: set, k: int) -> float:
    """
    Calculate Precision@K.
    
    Args:
        ranked_items: List of items in ranked order
        relevant_items: Set of relevant items
        k: Number of top items to consider
        
    Returns:
        Precision@K score
    """
    if k == 0:
        return 0.0
    
    top_k = ranked_items[:k]
    relevant_in_top_k = sum(1 for item in top_k if item in relevant_items)
    return relevant_in_top_k / k


def calculate_mrr(ranked_items: List[Any], relevant_items: set) -> float:
    """
    Calculate Mean Reciprocal Rank (MRR).
    
    Args:
        ranked_items: List of items in ranked order
        relevant_items: Set of relevant items
        
    Returns:
        MRR score (reciprocal rank of first relevant item)
    """
    for i, item in enumerate(ranked_items):
        if item in relevant_items:
            return 1.0 / (i + 1)
    return 0.0


def calculate_ranking_correlation(
    predicted_ranking: List[Tuple[Any, float]], 
    ground_truth: Dict[Any, float]
) -> Dict[str, float]:
    """
    Calculate ranking correlation metrics (Kendall Tau, Spearman Rho).
    
    Args:
        predicted_ranking: List of (item, predicted_score) tuples
        ground_truth: Dictionary mapping items to ground truth scores
        
    Returns:
        Dictionary with correlation metrics
    """
    results = {}
    
    # Filter to items that exist in both rankings
    common_items = []
    pred_scores = []
    true_scores = []
    
    for item, pred_score in predicted_ranking:
        if item in ground_truth:
            common_items.append(item)
            pred_scores.append(pred_score)
            true_scores.append(ground_truth[item])
    
    if len(common_items) < 2:
        return {"kendall_tau": 0.0, "spearman_rho": 0.0, "common_items": len(common_items)}
    
    # Calculate correlations if scipy is available
    if SCIPY_AVAILABLE:
        try:
            tau, tau_p = kendalltau(pred_scores, true_scores)
            rho, rho_p = spearmanr(pred_scores, true_scores)
            results["kendall_tau"] = float(tau) if not math.isnan(tau) else 0.0
            results["spearman_rho"] = float(rho) if not math.isnan(rho) else 0.0
            results["kendall_tau_pvalue"] = float(tau_p) if not math.isnan(tau_p) else 1.0
            results["spearman_rho_pvalue"] = float(rho_p) if not math.isnan(rho_p) else 1.0
        except Exception as e:
            print(f"Warning: Could not calculate correlations: {e}")
            results["kendall_tau"] = 0.0
            results["spearman_rho"] = 0.0
    else:
        results["kendall_tau"] = 0.0
        results["spearman_rho"] = 0.0
        print("Warning: scipy not available, correlation metrics set to 0")
    
    results["common_items"] = len(common_items)
    return results


def calculate_mse(predicted_scores: List[float], true_scores: List[float]) -> float:
    """Calculate Mean Squared Error."""
    if len(predicted_scores) != len(true_scores):
        raise ValueError("Predicted and true scores must have the same length")
    
    if not predicted_scores:
        return 0.0
    
    mse = sum((p - t) ** 2 for p, t in zip(predicted_scores, true_scores)) / len(predicted_scores)
    return float(mse)


def calculate_mae(predicted_scores: List[float], true_scores: List[float]) -> float:
    """Calculate Mean Absolute Error."""
    if len(predicted_scores) != len(true_scores):
        raise ValueError("Predicted and true scores must have the same length")
    
    if not predicted_scores:
        return 0.0
    
    mae = sum(abs(p - t) for p, t in zip(predicted_scores, true_scores)) / len(predicted_scores)
    return float(mae)


def calculate_rmse(predicted_scores: List[float], true_scores: List[float]) -> float:
    """Calculate Root Mean Squared Error."""
    mse = calculate_mse(predicted_scores, true_scores)
    return math.sqrt(mse)


def calculate_mape(predicted_scores: List[float], true_scores: List[float]) -> float:
    """
    Calculate Mean Absolute Percentage Error.
    
    Note: This metric is undefined when true_scores contains zeros.
    Such values are excluded from the calculation.
    """
    if len(predicted_scores) != len(true_scores):
        raise ValueError("Predicted and true scores must have the same length")
    
    valid_pairs = [(p, t) for p, t in zip(predicted_scores, true_scores) if t != 0]
    
    if not valid_pairs:
        return float('inf')  # All true values are zero
    
    mape = sum(abs((t - p) / t) for p, t in valid_pairs) / len(valid_pairs) * 100
    return mape


def calculate_r_squared(predicted_scores: List[float], true_scores: List[float]) -> float:
    """Calculate R-squared (coefficient of determination)."""
    if len(predicted_scores) != len(true_scores):
        raise ValueError("Predicted and true scores must have the same length")
    
    if not predicted_scores:
        return 0.0
    
    # Calculate mean of true values
    mean_true = sum(true_scores) / len(true_scores)
    
    # Total sum of squares
    ss_tot = sum((t - mean_true) ** 2 for t in true_scores)
    
    # Residual sum of squares
    ss_res = sum((t - p) ** 2 for p, t in zip(predicted_scores, true_scores))
    
    # R-squared
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    
    r_squared = 1 - (ss_res / ss_tot)
    return r_squared


def calculate_mean_absolute_difference(predicted_scores: List[float], true_scores: List[float]) -> float:
    """Calculate Mean Absolute Difference (same as MAE, included for clarity)."""
    return calculate_mae(predicted_scores, true_scores)


def evaluate_ranking_performance(
    ranked_models: List[str],
    positive_models: set,
    negative_models: set,
    k_values: List[int] = [5, 10]
) -> Dict[str, float]:
    """
    Evaluate ranking performance with multiple metrics.
    
    Args:
        ranked_models: List of models in ranked order
        positive_models: Set of positive (relevant) models
        negative_models: Set of negative models
        k_values: List of k values for top-k evaluation
        
    Returns:
        Dictionary with evaluation metrics
    """
    results = {}
    
    # Calculate metrics for different k values
    for k in k_values:
        results[f"ndcg@{k}"] = calculate_ndcg(ranked_models, positive_models, k)
        results[f"map@{k}"] = calculate_map(ranked_models, positive_models, k)
    
    # Overall metrics
    results["ndcg"] = calculate_ndcg(ranked_models, positive_models)
    results["map"] = calculate_map(ranked_models, positive_models)
    results["mrr"] = calculate_mrr(ranked_models, positive_models)
    
    # Count-based metrics
    total_models = len(ranked_models)
    total_positive = len(positive_models)
    total_negative = len(negative_models)
    
    results.update({
        "total_models_ranked": total_models,
        "total_positive_models": total_positive,
        "total_negative_models": total_negative,
    })
    
    return results




def evaluate_binary_classification(true_labels: List[int], pred_labels: List[int]) -> Dict[str, float]:
    """Evaluate binary classification performance."""
    return {
        "accuracy": float(accuracy_score(true_labels, pred_labels)),
        "precision": float(precision_score(true_labels, pred_labels, zero_division=0)),
        "recall": float(recall_score(true_labels, pred_labels, zero_division=0)),
        "f1": float(f1_score(true_labels, pred_labels, zero_division=0)),
    }
