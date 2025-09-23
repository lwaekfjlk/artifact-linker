#!/usr/bin/env python3
"""
使用GNN进行属性预测

运行GNN属性预测并评估性能。
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any
import random

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from artifact_graph.models import GNNAttributePredictor, GNN_AVAILABLE
from artifact_graph.utils.graph_builder import load_nx_graph
from artifact_graph.utils.graph_utils import prepare_attribute_predictor_dataset


def calculate_mse(predictions: List[float], targets: List[float]) -> float:
    """计算均方误差"""
    if len(predictions) != len(targets):
        return float('inf')
    
    return sum((p - t) ** 2 for p, t in zip(predictions, targets)) / len(predictions)


def main():
    parser = argparse.ArgumentParser(description="使用GNN进行属性预测")
    parser.add_argument("--data_dir", type=str, default="scripts/output/artifact_graph_data",
                       help="图数据目录")
    parser.add_argument("--model_path", type=str,
                       help="预训练GNN模型路径（可选）")
    parser.add_argument("--metric_name", type=str, default="accuracy",
                       help="要预测的指标名称")
    parser.add_argument("--output_file", type=str, default="scripts/output/gnn_attribute_predictions.json",
                       help="输出文件路径")
    parser.add_argument("--max_predictions", type=int, default=100,
                       help="最大预测数量")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    
    args = parser.parse_args()
    
    if not GNN_AVAILABLE:
        print("错误：GNN模型不可用。请确保安装了PyTorch Geometric。")
        return
    
    print(f"开始GNN属性预测（指标: {args.metric_name}）...")
    
    try:
        # 设置随机种子
        random.seed(args.seed)
        
        # 加载图数据
        print("加载图数据...")
        G, node_metadata, edge_metadata = load_nx_graph(args.data_dir)
        print(f"图包含 {G.number_of_nodes()} 个节点和 {G.number_of_edges()} 条边")
        
        # 准备测试数据
        print(f"准备{args.metric_name}预测数据...")
        test_edges, test_values, test_metric_names = prepare_attribute_predictor_dataset(
            G, metric_name=args.metric_name
        )
        
        if not test_edges:
            print(f"警告：没有找到{args.metric_name}的测试数据")
            return
        
        # 限制预测数量
        if len(test_edges) > args.max_predictions:
            indices = random.sample(range(len(test_edges)), args.max_predictions)
            test_edges = [test_edges[i] for i in indices]
            test_values = [test_values[i] for i in indices]
            test_metric_names = [test_metric_names[i] for i in indices]
        
        print(f"准备了 {len(test_edges)} 个测试样本")
        
        # 初始化GNN预测器
        print("初始化GNN模型...")
        gnn_predictor = GNNAttributePredictor(model_path=args.model_path)
        
        # 进行预测
        print("开始预测...")
        predictions = []
        predicted_values = []
        true_values = []
        
        for i, ((model_id, dataset_id), true_value, metric_name) in enumerate(zip(test_edges, test_values, test_metric_names)):
            if i % 20 == 0:
                print(f"已处理 {i}/{len(test_edges)} 个样本")
            
            # 使用GNN预测
            result = gnn_predictor.predict(
                model_id=model_id,
                dataset_id=dataset_id,
                G=G,
                node_metadata=node_metadata,
                edge_metadata=edge_metadata,
                metric_name=metric_name
            )
            
            if result:
                predicted_value = result["prediction"]
                
                predictions.append({
                    "model_id": model_id,
                    "dataset_id": dataset_id,
                    "metric_name": metric_name,
                    "true_value": float(true_value),
                    "predicted_value": float(predicted_value),
                    "absolute_error": abs(float(predicted_value) - float(true_value)),
                    "reasoning": result.get("reason", "")
                })
                
                predicted_values.append(float(predicted_value))
                true_values.append(float(true_value))
            else:
                # 预测失败，使用默认值
                default_value = 0.5 if args.metric_name in ['accuracy', 'f1', 'precision', 'recall'] else 20.0
                
                predictions.append({
                    "model_id": model_id,
                    "dataset_id": dataset_id,
                    "metric_name": metric_name,
                    "true_value": float(true_value),
                    "predicted_value": default_value,
                    "absolute_error": abs(default_value - float(true_value)),
                    "reasoning": "Prediction failed, using default value"
                })
                
                predicted_values.append(default_value)
                true_values.append(float(true_value))
        
        # 计算评估指标
        if predicted_values and true_values:
            mse = calculate_mse(predicted_values, true_values)
            mae = sum(abs(p - t) for p, t in zip(predicted_values, true_values)) / len(predicted_values)
            
            # 计算相对误差
            relative_errors = []
            for p, t in zip(predicted_values, true_values):
                if t != 0:
                    relative_errors.append(abs(p - t) / abs(t))
                else:
                    relative_errors.append(abs(p - t))
            
            mean_relative_error = sum(relative_errors) / len(relative_errors) if relative_errors else 0.0
        else:
            mse = mae = mean_relative_error = float('inf')
        
        # 准备结果
        results = {
            "model_type": "GNN Attribute Predictor",
            "metric_name": args.metric_name,
            "total_predictions": len(predictions),
            "mse": mse,
            "mae": mae,
            "mean_relative_error": mean_relative_error,
            "model_path": args.model_path,
            "predictions": predictions
        }
        
        # 保存结果
        output_path = Path(args.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n=== GNN属性预测结果 ===")
        print(f"预测指标: {args.metric_name}")
        print(f"总预测数量: {len(predictions)}")
        print(f"均方误差 (MSE): {mse:.6f}")
        print(f"平均绝对误差 (MAE): {mae:.6f}")
        print(f"平均相对误差: {mean_relative_error:.6f}")
        print(f"结果已保存到: {output_path}")
        
    except Exception as e:
        print(f"预测过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
