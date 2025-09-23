#!/usr/bin/env python3
"""
GNN属性预测器

使用统一的GNN架构预测模型在数据集上的性能指标（如accuracy）。
"""

from __future__ import annotations
import torch
import torch.nn as nn
from torch_geometric.data import Data
from typing import Dict, List, Optional, Tuple, Any
import networkx as nx

try:
    from .gnn_unified_models import GNNUnifiedModel
    from .gnn_link_predictor import GNNLinkPredictor  # 重用数据转换逻辑
except ImportError:
    print("Warning: GNN unified models not available")
    GNNUnifiedModel = None
    GNNLinkPredictor = None


class GNNAttributePredictor:
    """
    GNN属性预测器
    
    预测模型在数据集上的性能指标值
    """
    
    def __init__(self, 
                 model_path: Optional[str] = None,
                 hidden_feats: int = 256,
                 device: Optional[torch.device] = None):
        """
        初始化GNN属性预测器
        """
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.hidden_feats = hidden_feats
        self.model = None
        self.model_path = model_path
        self.is_initialized = False
        
        # 重用链接预测器的数据转换逻辑
        if GNNLinkPredictor:
            self._link_predictor = GNNLinkPredictor(device=device)
    
    def _initialize_model(self, in_feats: int):
        """初始化模型"""
        if self.model is None and GNNUnifiedModel:
            self.model = GNNUnifiedModel(in_feats=in_feats, hidden_feats=self.hidden_feats).to(self.device)
            
            if self.model_path:
                try:
                    checkpoint = torch.load(self.model_path, map_location=self.device)
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                    print(f"成功加载预训练模型: {self.model_path}")
                except Exception as e:
                    print(f"警告：无法加载预训练模型: {e}")
            
            self.is_initialized = True
    
    def predict(self,
                model_id: int,
                dataset_id: int,
                G: nx.Graph,
                node_metadata: dict,
                edge_metadata: dict,
                metric_name: str) -> Optional[Dict[str, Any]]:
        """
        预测单个模型在数据集上的性能指标
        
        Args:
            model_id: 模型ID
            dataset_id: 数据集ID
            G: NetworkX图
            node_metadata: 节点元数据
            edge_metadata: 边元数据
            metric_name: 要预测的指标名称
            
        Returns:
            预测结果字典
        """
        try:
            # 检查节点是否存在
            if model_id not in G.nodes or dataset_id not in G.nodes:
                return {
                    "prediction": 0.5,
                    "reason": f"Model {model_id} or dataset {dataset_id} not found in graph"
                }
            
            if not GNNUnifiedModel:
                # 如果GNN模型不可用，使用简单的基线预测
                return self._baseline_predict(model_id, dataset_id, G, node_metadata, edge_metadata, metric_name)
            
            # 使用链接预测器的数据转换逻辑
            data = self._link_predictor._convert_nx_to_pyg(G, node_metadata)
            
            # 初始化模型
            if not self.is_initialized:
                self._initialize_model(data.x.size(1))
            
            # 获取节点索引
            model_idx = data.node_to_idx[model_id]
            dataset_idx = data.node_to_idx[dataset_id]
            
            # 创建预测边
            prediction_edge = torch.tensor([[model_idx], [dataset_idx]], dtype=torch.long)
            
            # 模型预测
            self.model.eval()
            with torch.no_grad():
                data = data.to(self.device)
                prediction_edge = prediction_edge.to(self.device)
                
                # 预测属性值
                predicted_value = self.model(data.x, data.edge_index,
                                           task="attribute_prediction",
                                           prediction_edge_index=prediction_edge)
                
                prediction = predicted_value.item()
                
                # 确保预测值在合理范围内
                if metric_name in ['accuracy', 'f1', 'precision', 'recall']:
                    prediction = max(0.0, min(1.0, prediction))
                elif metric_name == 'bleu':
                    prediction = max(0.0, min(100.0, prediction))
            
            # 获取节点名称
            model_name = node_metadata.get(model_id, {}).get("name", f"Model_{model_id}")
            dataset_name = node_metadata.get(dataset_id, {}).get("name", f"Dataset_{dataset_id}")
            
            return {
                "prediction": prediction,
                "reason": f"GNN predicted {metric_name}={prediction:.4f} for {model_name} on {dataset_name}"
            }
            
        except Exception as e:
            print(f"Error in GNN attribute prediction: {e}")
            # 返回基线预测作为备选
            return self._baseline_predict(model_id, dataset_id, G, node_metadata, edge_metadata, metric_name)
    
    def _baseline_predict(self, model_id: int, dataset_id: int, G: nx.Graph, 
                         node_metadata: dict, edge_metadata: dict, metric_name: str) -> Dict[str, Any]:
        """
        基线预测方法：当GNN不可用时使用
        """
        try:
            # 计算数据集上其他模型的平均性能
            dataset_neighbors = list(G.neighbors(dataset_id))
            model_neighbors = [n for n in dataset_neighbors if G.nodes[n].get('type') == 'model' and n != model_id]
            
            if model_neighbors:
                # 从边元数据中收集指标值
                metric_values = []
                for neighbor_model in model_neighbors:
                    edge_key = (neighbor_model, dataset_id)
                    if edge_key not in edge_metadata:
                        edge_key = (dataset_id, neighbor_model)
                    
                    if edge_key in edge_metadata:
                        edge_data = edge_metadata[edge_key]
                        if "metrics" in edge_data and metric_name in edge_data["metrics"]:
                            metric_values.append(float(edge_data["metrics"][metric_name]))
                
                if metric_values:
                    prediction = sum(metric_values) / len(metric_values)
                    return {
                        "prediction": prediction,
                        "reason": f"Average {metric_name} from {len(metric_values)} similar models on dataset"
                    }
            
            # 默认值
            default_values = {
                'accuracy': 0.5,
                'f1': 0.3,
                'precision': 0.4,
                'recall': 0.4,
                'bleu': 20.0
            }
            prediction = default_values.get(metric_name, 0.5)
            
            return {
                "prediction": prediction,
                "reason": f"Default {metric_name} value (no training data available)"
            }
            
        except Exception as e:
            print(f"Error in baseline prediction: {e}")
            return {
                "prediction": 0.5,
                "reason": f"Fallback prediction due to error: {str(e)}"
            }
    
    def predict_batch(self,
                     model_dataset_pairs: List[Tuple[int, int]],
                     G: nx.Graph,
                     node_metadata: dict,
                     edge_metadata: dict,
                     metric_name: str) -> List[Dict[str, Any]]:
        """
        批量预测多个模型-数据集对的性能指标
        """
        results = []
        for model_id, dataset_id in model_dataset_pairs:
            result = self.predict(model_id, dataset_id, G, node_metadata, edge_metadata, metric_name)
            results.append(result)
        return results
