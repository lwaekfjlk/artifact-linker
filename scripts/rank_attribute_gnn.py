#!/usr/bin/env python3
"""
使用GNN进行属性排名

运行GNN属性排名并评估排名质量。
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any, Set, Tuple
import random

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from artifact_graph.models import GNNAttributeRanker, GNN_AVAILABLE
from artifact_graph.utils.graph_builder import load_nx_graph
from artifact_graph.utils.evaluation_utils import calculate_ndcg, calculate_map


def prepare_attribute_ranking_data(G, edge_metadata: dict, metric_name: str = "accuracy", 
                                 seed: int = 42, max_datasets: int = 20) -> List[Dict[str, Any]]:
    """
    准备属性排名测试数据
    """
    random.seed(seed)
    
    # 收集有指定指标的数据集
    dataset_models_map = {}
    
    for (u, v), edge_data in edge_metadata.items():
        if "metrics" not in edge_data or metric_name not in edge_data["metrics"]:
            continue
        
        # 确定哪个是模型，哪个是数据集
        u_type = G.nodes[u].get("type") if u in G.nodes else None
        v_type = G.nodes[v].get("type") if v in G.nodes else None
        
        if u_type == "model" and v_type == "dataset":
            model_id, dataset_id = u, v
        elif u_type == "dataset" and v_type == "model":
            model_id, dataset_id = v, u
        else:
            continue
        
        metric_value = float(edge_data["metrics"][metric_name])
        
        if dataset_id not in dataset_models_map:
            dataset_models_map[dataset_id] = []
        
        dataset_models_map[dataset_id].append((model_id, metric_value))
    
    # 过滤有足够模型的数据集
    valid_datasets = []
    for dataset_id, models_metrics in dataset_models_map.items():
        if len(models_metrics) >= 3:  # 至少需要3个模型来进行有意义的排名
            valid_datasets.append(dataset_id)
    
    if len(valid_datasets) > max_datasets:
        valid_datasets = random.sample(valid_datasets, max_datasets)
    
    ranking_tasks = []
    
    for dataset_id in valid_datasets:
        models_metrics = dataset_models_map[dataset_id]
        
        # 根据真实指标值确定相关性（高于中位数的被认为是相关的）
        metric_values = [metric for _, metric in models_metrics]
        median_value = sorted(metric_values)[len(metric_values) // 2]
        
        relevant_models = set()
        for model_id, metric_value in models_metrics:
            if metric_value >= median_value:
                relevant_models.add(model_id)
        
        if relevant_models:  # 确保有相关模型
            ranking_tasks.append({
                "dataset_id": dataset_id,
                "models_to_rank": models_metrics,
                "relevant_models": relevant_models,
                "median_value": median_value
            })
    
    return ranking_tasks


def evaluate_attribute_ranking(ranked_model_ids: List[int], relevant_models: Set[int]) -> Dict[str, float]:
    """
    评估属性排名质量
    """
    if not relevant_models:
        return {"ndcg@10": 0.0, "ndcg@20": 0.0, "map@10": 0.0, "map@20": 0.0}
    
    ndcg_10 = calculate_ndcg(ranked_model_ids, relevant_models, k=10)
    ndcg_20 = calculate_ndcg(ranked_model_ids, relevant_models, k=20)
    map_10 = calculate_map(ranked_model_ids, relevant_models, k=10)
    map_20 = calculate_map(ranked_model_ids, relevant_models, k=20)
    
    return {
        "ndcg@10": ndcg_10,
        "ndcg@20": ndcg_20,
        "map@10": map_10,
        "map@20": map_20
    }


def calculate_ranking_correlation(ranked_models: List[Dict], true_order: List[Tuple[int, float]]) -> float:
    """
    计算排名相关性（Spearman相关性）
    """
    try:
        from scipy.stats import spearmanr
        
        # 构建预测排名和真实排名的映射
        predicted_ranks = {item["model_id"]: item["rank"] for item in ranked_models}
        true_ranks = {model_id: rank for rank, (model_id, _) in enumerate(sorted(true_order, key=lambda x: x[1], reverse=True), 1)}
        
        # 获取公共模型的排名
        common_models = set(predicted_ranks.keys()) & set(true_ranks.keys())
        if len(common_models) < 2:
            return 0.0
        
        predicted_ranking = [predicted_ranks[model_id] for model_id in common_models]
        true_ranking = [true_ranks[model_id] for model_id in common_models]
        
        correlation, _ = spearmanr(predicted_ranking, true_ranking)
        return correlation if not np.isnan(correlation) else 0.0
    
    except ImportError:
        # 如果没有scipy，使用简单的相关性计算
        return 0.0


def main():
    parser = argparse.ArgumentParser(description="使用GNN进行属性排名")
    parser.add_argument("--data_dir", type=str, default="scripts/output/artifact_graph_data",
                       help="图数据目录")
    parser.add_argument("--model_path", type=str,
                       help="预训练GNN模型路径（可选）")
    parser.add_argument("--metric_name", type=str, default="accuracy",
                       help="要排名的指标名称")
    parser.add_argument("--output_file", type=str, default="scripts/output/gnn_attribute_rankings.json",
                       help="输出文件路径")
    parser.add_argument("--max_datasets", type=int, default=20,
                       help="最大测试数据集数量")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    
    args = parser.parse_args()
    
    if not GNN_AVAILABLE:
        print("错误：GNN模型不可用。请确保安装了PyTorch Geometric。")
        return
    
    print(f"开始GNN属性排名（指标: {args.metric_name}）...")
    
    try:
        # 设置随机种子
        random.seed(args.seed)
        
        # 加载图数据
        print("加载图数据...")
        G, node_metadata, edge_metadata = load_nx_graph(args.data_dir)
        print(f"图包含 {G.number_of_nodes()} 个节点和 {G.number_of_edges()} 条边")
        
        # 准备排名任务
        print(f"准备{args.metric_name}排名任务...")
        ranking_tasks = prepare_attribute_ranking_data(
            G, edge_metadata, metric_name=args.metric_name, 
            seed=args.seed, max_datasets=args.max_datasets
        )
        
        if not ranking_tasks:
            print(f"警告：没有找到{args.metric_name}的排名任务")
            return
        
        print(f"准备了 {len(ranking_tasks)} 个排名任务")
        
        # 初始化GNN排名器
        print("初始化GNN模型...")
        gnn_ranker = GNNAttributeRanker(model_path=args.model_path, seed=args.seed)
        
        # 进行排名
        print("开始排名...")
        all_rankings = []
        all_evaluations = []
        
        for i, task in enumerate(ranking_tasks):
            if i % 5 == 0:
                print(f"已处理 {i}/{len(ranking_tasks)} 个排名任务")
            
            dataset_id = task["dataset_id"]
            models_to_rank = task["models_to_rank"]
            relevant_models = task["relevant_models"]
            
            # 使用GNN排名
            result = gnn_ranker.rank(
                dataset_id=dataset_id,
                models_to_rank=models_to_rank,
                G=G,
                node_metadata=node_metadata,
                edge_metadata=edge_metadata,
                metric_name=args.metric_name
            )
            
            if result and "ranked_models" in result:
                ranked_models = result["ranked_models"]
                ranked_model_ids = [item["model_id"] for item in ranked_models]
                
                # 评估排名质量
                evaluation = evaluate_attribute_ranking(ranked_model_ids, relevant_models)
                
                # 计算排名相关性
                try:
                    correlation = calculate_ranking_correlation(ranked_models, models_to_rank)
                except:
                    correlation = 0.0
                
                evaluation["spearman_correlation"] = correlation
                
                # 获取数据集名称
                dataset_name = node_metadata.get(dataset_id, {}).get("name", f"Dataset_{dataset_id}")
                
                ranking_result = {
                    "dataset_id": dataset_id,
                    "dataset_name": dataset_name,
                    "metric_name": args.metric_name,
                    "num_models": len(models_to_rank),
                    "num_relevant": len(relevant_models),
                    "median_value": task["median_value"],
                    "ranked_models": ranked_models,
                    "relevant_models": list(relevant_models),
                    "true_order": sorted(models_to_rank, key=lambda x: x[1], reverse=True),
                    "evaluation": evaluation,
                    "reasoning": result.get("reasoning", "")
                }
                
                all_rankings.append(ranking_result)
                all_evaluations.append(evaluation)
            else:
                # 排名失败
                evaluation = {
                    "ndcg@10": 0.0, "ndcg@20": 0.0, "map@10": 0.0, "map@20": 0.0,
                    "spearman_correlation": 0.0
                }
                
                ranking_result = {
                    "dataset_id": dataset_id,
                    "dataset_name": node_metadata.get(dataset_id, {}).get("name", f"Dataset_{dataset_id}"),
                    "metric_name": args.metric_name,
                    "num_models": len(models_to_rank),
                    "num_relevant": len(relevant_models),
                    "median_value": task["median_value"],
                    "ranked_models": [],
                    "relevant_models": list(relevant_models),
                    "true_order": sorted(models_to_rank, key=lambda x: x[1], reverse=True),
                    "evaluation": evaluation,
                    "reasoning": "Ranking failed"
                }
                
                all_rankings.append(ranking_result)
                all_evaluations.append(evaluation)
        
        # 计算平均评估指标
        if all_evaluations:
            avg_metrics = {}
            for metric in ["ndcg@10", "ndcg@20", "map@10", "map@20", "spearman_correlation"]:
                values = [eval_result[metric] for eval_result in all_evaluations if metric in eval_result]
                avg_metrics[metric] = sum(values) / len(values) if values else 0.0
        else:
            avg_metrics = {
                "ndcg@10": 0.0, "ndcg@20": 0.0, "map@10": 0.0, "map@20": 0.0,
                "spearman_correlation": 0.0
            }
        
        # 准备结果
        results = {
            "model_type": "GNN Attribute Ranker",
            "metric_name": args.metric_name,
            "total_ranking_tasks": len(ranking_tasks),
            "average_metrics": avg_metrics,
            "model_path": args.model_path,
            "rankings": all_rankings
        }
        
        # 保存结果
        output_path = Path(args.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n=== GNN属性排名结果 ===")
        print(f"排名指标: {args.metric_name}")
        print(f"总排名任务数: {len(ranking_tasks)}")
        print(f"平均 NDCG@10: {avg_metrics['ndcg@10']:.4f}")
        print(f"平均 NDCG@20: {avg_metrics['ndcg@20']:.4f}")
        print(f"平均 MAP@10: {avg_metrics['map@10']:.4f}")
        print(f"平均 MAP@20: {avg_metrics['map@20']:.4f}")
        print(f"平均 Spearman 相关性: {avg_metrics['spearman_correlation']:.4f}")
        print(f"结果已保存到: {output_path}")
        
    except Exception as e:
        print(f"排名过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
