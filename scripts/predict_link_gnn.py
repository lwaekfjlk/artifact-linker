#!/usr/bin/env python3
"""
使用GNN进行链接预测

运行GNN链接预测并与现有基线模型进行比较。
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from artifact_graph.models import GNNLinkPredictor, GNN_AVAILABLE
from artifact_graph.utils.graph_builder import load_nx_graph
from artifact_graph.utils.graph_utils import prepare_link_predictor_dataset


def main():
    parser = argparse.ArgumentParser(description="使用GNN进行链接预测")
    parser.add_argument("--data_dir", type=str, default="scripts/output/artifact_graph_data",
                       help="图数据目录")
    parser.add_argument("--model_path", type=str, 
                       help="预训练GNN模型路径（可选）")
    parser.add_argument("--output_file", type=str, default="scripts/output/gnn_link_predictions.json",
                       help="输出文件路径")
    parser.add_argument("--max_predictions", type=int, default=100,
                       help="最大预测数量")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    
    args = parser.parse_args()
    
    if not GNN_AVAILABLE:
        print("错误：GNN模型不可用。请确保安装了PyTorch Geometric。")
        return
    
    print("开始GNN链接预测...")
    
    try:
        # 加载图数据
        print("加载图数据...")
        G, node_metadata, edge_metadata = load_nx_graph(args.data_dir)
        print(f"图包含 {G.number_of_nodes()} 个节点和 {G.number_of_edges()} 条边")
        
        # 准备测试数据
        print("准备测试数据...")
        test_edges, test_labels = prepare_link_predictor_dataset(
            G, seed=args.seed, max_pairs=args.max_predictions, balance_ratio=1.0
        )
        
        if not test_edges:
            print("警告：没有找到测试边")
            return
        
        print(f"准备了 {len(test_edges)} 条测试边")
        
        # 初始化GNN预测器
        print("初始化GNN模型...")
        gnn_predictor = GNNLinkPredictor(model_path=args.model_path)
        
        # 进行预测
        print("开始预测...")
        predictions = []
        correct_predictions = 0
        
        for i, ((model_id, dataset_id), true_label) in enumerate(zip(test_edges, test_labels)):
            if i % 20 == 0:
                print(f"已处理 {i}/{len(test_edges)} 条边")
            
            # 使用GNN预测
            result = gnn_predictor.predict(model_id, dataset_id, G, node_metadata)
            
            if result:
                predicted = result["prediction"]
                confidence = result.get("confidence", 0.0)
                
                # 检查预测正确性
                if bool(predicted) == bool(true_label):
                    correct_predictions += 1
                
                predictions.append({
                    "model_id": model_id,
                    "dataset_id": dataset_id,
                    "true_label": bool(true_label),
                    "predicted_label": predicted,
                    "confidence": confidence,
                    "correct": bool(predicted) == bool(true_label),
                    "reasoning": result.get("reason", "")
                })
            else:
                predictions.append({
                    "model_id": model_id,
                    "dataset_id": dataset_id,
                    "true_label": bool(true_label),
                    "predicted_label": False,
                    "confidence": 0.0,
                    "correct": False,
                    "reasoning": "Prediction failed"
                })
        
        # 计算准确率
        accuracy = correct_predictions / len(predictions) if predictions else 0.0
        
        # 准备结果
        results = {
            "model_type": "GNN Link Predictor",
            "total_predictions": len(predictions),
            "correct_predictions": correct_predictions,
            "accuracy": accuracy,
            "model_path": args.model_path,
            "predictions": predictions
        }
        
        # 保存结果
        output_path = Path(args.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n=== GNN链接预测结果 ===")
        print(f"总预测数量: {len(predictions)}")
        print(f"正确预测数量: {correct_predictions}")
        print(f"准确率: {accuracy:.4f}")
        print(f"结果已保存到: {output_path}")
        
    except Exception as e:
        print(f"预测过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
