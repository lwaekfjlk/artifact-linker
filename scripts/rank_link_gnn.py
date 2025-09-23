#!/usr/bin/env python3
"""
使用GNN进行链接排名

运行GNN链接排名并评估排名质量。
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any, Set
import random

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from artifact_graph.models import GNNLinkRanker, GNN_AVAILABLE
from artifact_graph.utils.graph_builder import load_nx_graph
from artifact_graph.utils.evaluation_utils import calculate_ndcg, calculate_map


def prepare_ranking_data(G, seed: int = 42, max_datasets: int = 20) -> List[Dict[str, Any]]:
    """
    准备链接排名测试数据
    """
    random.seed(seed)
    
    # 获取所有数据集
    datasets = [node for node, data in G.nodes(data=True) if data.get("type") == "dataset"]
    models = [node for node, data in G.nodes(data=True) if data.get("type") == "model"]
    
    if len(datasets) > max_datasets:
        datasets = random.sample(datasets, max_datasets)
    
    ranking_tasks = []
    
    for dataset_id in datasets:
        # 获取与该数据集连接的模型（正样本）
        connected_models = []
        for neighbor in G.neighbors(dataset_id):
            if G.nodes[neighbor].get("type") == "model":
                connected_models.append(neighbor)
        
        if not connected_models:
            continue
        
        # 随机选择一些未连接的模型作为负样本
        unconnected_models = [m for m in models if m not in connected_models]
        
        if unconnected_models:
            num_negatives = min(len(connected_models) * 2, len(unconnected_models))
            negative_candidates = random.sample(unconnected_models, num_negatives)
        else:
            negative_candidates = []
        
        if connected_models or negative_candidates:
            ranking_tasks.append({
                "dataset_id": dataset_id,
                "positive_models": connected_models,
                "negative_candidates": negative_candidates,
                "relevant_items": set(connected_models)  # 用于评估的相关项目
            })
    
    return ranking_tasks


def evaluate_ranking(ranked_items: List[int], relevant_items: Set[int]) -> Dict[str, float]:
    """
    评估排名质量
    """
    if not relevant_items:
        return {"ndcg@10": 0.0, "ndcg@20": 0.0, "map@10": 0.0, "map@20": 0.0}
    
    ndcg_10 = calculate_ndcg(ranked_items, relevant_items, k=10)
    ndcg_20 = calculate_ndcg(ranked_items, relevant_items, k=20)
    map_10 = calculate_map(ranked_items, relevant_items, k=10)
    map_20 = calculate_map(ranked_items, relevant_items, k=20)
    
    return {
        "ndcg@10": ndcg_10,
        "ndcg@20": ndcg_20,
        "map@10": map_10,
        "map@20": map_20
    }


def main():
    parser = argparse.ArgumentParser(description="使用GNN进行链接排名")
    parser.add_argument("--data_dir", type=str, default="scripts/output/artifact_graph_data",
                       help="图数据目录")
    parser.add_argument("--model_path", type=str,
                       help="预训练GNN模型路径（可选）")
    parser.add_argument("--output_file", type=str, default="scripts/output/gnn_link_rankings.json",
                       help="输出文件路径")
    parser.add_argument("--max_datasets", type=int, default=20,
                       help="最大测试数据集数量")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    
    args = parser.parse_args()
    
    if not GNN_AVAILABLE:
        print("错误：GNN模型不可用。请确保安装了PyTorch Geometric。")
        return
    
    print("开始GNN链接排名...")
    
    try:
        # 设置随机种子
        random.seed(args.seed)
        
        # 加载图数据
        print("加载图数据...")
        G, node_metadata, edge_metadata = load_nx_graph(args.data_dir)
        print(f"图包含 {G.number_of_nodes()} 个节点和 {G.number_of_edges()} 条边")
        
        # 准备排名任务
        print("准备排名任务...")
        ranking_tasks = prepare_ranking_data(G, seed=args.seed, max_datasets=args.max_datasets)
        
        if not ranking_tasks:
            print("警告：没有找到排名任务")
            return
        
        print(f"准备了 {len(ranking_tasks)} 个排名任务")
        
        # 初始化GNN排名器
        print("初始化GNN模型...")
        gnn_ranker = GNNLinkRanker(model_path=args.model_path, seed=args.seed)
        
        # 进行排名
        print("开始排名...")
        all_rankings = []
        all_evaluations = []
        
        for i, task in enumerate(ranking_tasks):
            if i % 5 == 0:
                print(f"已处理 {i}/{len(ranking_tasks)} 个排名任务")
            
            dataset_id = task["dataset_id"]
            positive_models = task["positive_models"]
            negative_candidates = task["negative_candidates"]
            relevant_items = task["relevant_items"]
            
            # 使用GNN排名
            result = gnn_ranker.rank(
                dataset_id=dataset_id,
                positive_models=positive_models,
                negative_candidates=negative_candidates,
                G=G,
                node_metadata=node_metadata
            )
            
            if result and "ranked_model_ids" in result:
                ranked_models = result["ranked_model_ids"]
                
                # 评估排名质量
                evaluation = evaluate_ranking(ranked_models, relevant_items)
                
                # 获取数据集名称
                dataset_name = node_metadata.get(dataset_id, {}).get("name", f"Dataset_{dataset_id}")
                
                ranking_result = {
                    "dataset_id": dataset_id,
                    "dataset_name": dataset_name,
                    "num_positive": len(positive_models),
                    "num_candidates": len(negative_candidates),
                    "ranked_models": ranked_models,
                    "relevant_models": list(relevant_items),
                    "evaluation": evaluation,
                    "reasoning": result.get("reasoning", "")
                }
                
                all_rankings.append(ranking_result)
                all_evaluations.append(evaluation)
            else:
                # 排名失败
                evaluation = {"ndcg@10": 0.0, "ndcg@20": 0.0, "map@10": 0.0, "map@20": 0.0}
                
                ranking_result = {
                    "dataset_id": dataset_id,
                    "dataset_name": node_metadata.get(dataset_id, {}).get("name", f"Dataset_{dataset_id}"),
                    "num_positive": len(positive_models),
                    "num_candidates": len(negative_candidates),
                    "ranked_models": [],
                    "relevant_models": list(relevant_items),
                    "evaluation": evaluation,
                    "reasoning": "Ranking failed"
                }
                
                all_rankings.append(ranking_result)
                all_evaluations.append(evaluation)
        
        # 计算平均评估指标
        if all_evaluations:
            avg_metrics = {}
            for metric in ["ndcg@10", "ndcg@20", "map@10", "map@20"]:
                values = [eval_result[metric] for eval_result in all_evaluations]
                avg_metrics[metric] = sum(values) / len(values)
        else:
            avg_metrics = {"ndcg@10": 0.0, "ndcg@20": 0.0, "map@10": 0.0, "map@20": 0.0}
        
        # 准备结果
        results = {
            "model_type": "GNN Link Ranker",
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
        
        print(f"\n=== GNN链接排名结果 ===")
        print(f"总排名任务数: {len(ranking_tasks)}")
        print(f"平均 NDCG@10: {avg_metrics['ndcg@10']:.4f}")
        print(f"平均 NDCG@20: {avg_metrics['ndcg@20']:.4f}")
        print(f"平均 MAP@10: {avg_metrics['map@10']:.4f}")
        print(f"平均 MAP@20: {avg_metrics['map@20']:.4f}")
        print(f"结果已保存到: {output_path}")
        
    except Exception as e:
        print(f"排名过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
