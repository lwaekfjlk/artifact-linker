#!/usr/bin/env python3
"""
GNN链接预测器 - 重构版本

使用统一的GNN架构进行链接预测，与现有基线模型接口兼容。
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, GeneralConv
from torch_geometric.data import Data
from typing import Dict, List, Optional, Tuple, Any
import networkx as nx
import numpy as np

try:
    from .gnn_unified_models import GNNUnifiedModel
except ImportError:
    # 如果统一模型不可用，提供一个简单的备选实现
    print("Warning: GNNUnifiedModel not available, using simple implementation")
    
    class SimpleGNNModel(nn.Module):
        def __init__(self, in_feats, hidden_feats):
            super().__init__()
            self.conv1 = GeneralConv(in_feats, hidden_feats)
            self.conv2 = GeneralConv(hidden_feats, hidden_feats)
            self.predictor = nn.Sequential(
                nn.Linear(hidden_feats * 2, hidden_feats),
                nn.ReLU(),
                nn.Linear(hidden_feats, 1),
                nn.Sigmoid()
            )
        
        def forward(self, x, edge_index, task, prediction_edge_index):
            x = F.relu(self.conv1(x, edge_index))
            x = self.conv2(x, edge_index)
            
            src = x[prediction_edge_index[0]]
            dst = x[prediction_edge_index[1]]
            edge_feat = torch.cat([src, dst], dim=-1)
            return self.predictor(edge_feat).squeeze(-1)
    
    GNNUnifiedModel = SimpleGNNModel


class GNNLinkPredictor:
    """
    GNN链接预测器
    
    预测模型-数据集之间是否存在连接的概率
    """
    
    def __init__(self, 
                 model_path: Optional[str] = None,
                 hidden_feats: int = 256,
                 device: Optional[torch.device] = None):
        """
        初始化GNN链接预测器
        """
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.hidden_feats = hidden_feats
        self.model = None
        self.model_path = model_path
        self.is_initialized = False
    
    def _initialize_model(self, in_feats: int):
        """初始化模型"""
        if self.model is None:
            self.model = GNNUnifiedModel(in_feats=in_feats, hidden_feats=self.hidden_feats).to(self.device)
            self.is_initialized = True
    
    def _convert_nx_to_pyg(self, G: nx.Graph, node_metadata: dict) -> Data:
        """将NetworkX图转换为PyTorch Geometric格式"""
        node_ids = list(G.nodes())
        node_to_idx = {node_id: idx for idx, node_id in enumerate(node_ids)}
        
        # 创建简单节点特征
        node_features = []
        for node_id in node_ids:
            node_data = G.nodes[node_id]
            node_type = node_data.get('type', 'unknown')
            downloads = node_data.get('downloads', 0)
            degree = float(G.degree(node_id))
            
            if node_type == 'model':
                feature = [1.0, 0.0, min(downloads / 100000.0, 1.0), degree]
            elif node_type == 'dataset':
                feature = [0.0, 1.0, min(downloads / 10000.0, 1.0), degree]
            else:
                feature = [0.0, 0.0, 0.0, degree]
            
            node_features.append(feature)
        
        x = torch.tensor(node_features, dtype=torch.float)
        
        # 创建边索引
        edge_list = []
        for u, v in G.edges():
            u_idx = node_to_idx[u]
            v_idx = node_to_idx[v]
            edge_list.append([u_idx, v_idx])
            edge_list.append([v_idx, u_idx])
        
        edge_index = torch.tensor(edge_list, dtype=torch.long).t() if edge_list else torch.empty((2, 0), dtype=torch.long)
        
        data = Data(x=x, edge_index=edge_index)
        data.node_to_idx = node_to_idx
        data.idx_to_node = {idx: node_id for node_id, idx in node_to_idx.items()}
        
        return data
    
    def predict(self,
                model_id: int,
                dataset_id: int,
                G: nx.Graph,
                node_metadata: dict) -> Optional[Dict[str, Any]]:
        """预测单个模型-数据集对的连接概率"""
        try:
            if model_id not in G.nodes or dataset_id not in G.nodes:
                return {
                    "prediction": False,
                    "reason": f"Model {model_id} or dataset {dataset_id} not found in graph",
                    "confidence": 0.0
                }
            
            data = self._convert_nx_to_pyg(G, node_metadata)
            
            if not self.is_initialized:
                self._initialize_model(data.x.size(1))
            
            model_idx = data.node_to_idx[model_id]
            dataset_idx = data.node_to_idx[dataset_id]
            prediction_edge = torch.tensor([[model_idx], [dataset_idx]], dtype=torch.long)
            
            self.model.eval()
            with torch.no_grad():
                data = data.to(self.device)
                prediction_edge = prediction_edge.to(self.device)
                
                prob = self.model(data.x, data.edge_index, 
                                task="link_prediction", 
                                prediction_edge_index=prediction_edge)
                
                confidence = prob.item()
                prediction = confidence > 0.5
            
            model_name = node_metadata.get(model_id, {}).get("name", f"Model_{model_id}")
            dataset_name = node_metadata.get(dataset_id, {}).get("name", f"Dataset_{dataset_id}")
            
            return {
                "prediction": prediction,
                "reason": f"GNN predicted link probability {confidence:.4f} for {model_name} -> {dataset_name}",
                "confidence": confidence
            }
            
        except Exception as e:
            print(f"Error in GNN link prediction: {e}")
            return {
                "prediction": False,
                "reason": f"GNN prediction failed: {str(e)}",
                "confidence": 0.0
            }


class GNNBinaryLinkPredictor(nn.Module):
    """GNN二分类链接预测器（兼容性保持）"""
    
    def __init__(self, in_feats, hidden_feats):
        super().__init__()
        self.encoder_conv_1 = GeneralConv(in_feats, hidden_feats)
        self.encoder_conv_2 = GeneralConv(hidden_feats, hidden_feats)
        self.bn1 = nn.BatchNorm1d(hidden_feats)
        self.bn2 = nn.BatchNorm1d(hidden_feats)

        self.edge_predictor = nn.Sequential(
            nn.Linear(hidden_feats * 2, hidden_feats),
            nn.ReLU(),
            nn.Linear(hidden_feats, 1),
            nn.Sigmoid(),
        )

    def forward(self, x, edge_index):
        x = F.relu(self.bn1(self.encoder_conv_1(x, edge_index)))
        x = self.bn2(self.encoder_conv_2(x, edge_index))
        return x

    def predict_link_probability(self, x, edge_index_to_predict):
        src_nodes = x[edge_index_to_predict[0]]
        dst_nodes = x[edge_index_to_predict[1]]
        edge_features = torch.cat([src_nodes, dst_nodes], dim=-1)
        link_probability = self.edge_predictor(edge_features).squeeze(-1)
        return link_probability
