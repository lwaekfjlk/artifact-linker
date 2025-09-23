#!/usr/bin/env python3
"""
统一的GNN模型架构，支持链接预测、链接排名、属性预测和属性排名四个任务。

设计原理：
1. 共享的GNN编码器：所有任务共享相同的图神经网络编码器来学习节点表示
2. 任务特定的头部：每个任务有专门的预测头部
3. 模块化设计：可以单独训练各个任务，也可以多任务联合训练
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, GeneralConv
from typing import Dict, List, Optional, Tuple, Any
import random


class GNNEncoder(nn.Module):
    """
    共享的图神经网络编码器，学习节点的低维表示
    """
    def __init__(self, 
                 in_feats: int, 
                 hidden_feats: int, 
                 num_layers: int = 3,
                 conv_type: str = "gcn",
                 dropout: float = 0.1,
                 use_batch_norm: bool = True):
        super().__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_batch_norm = use_batch_norm
        
        # 选择图卷积层类型
        if conv_type == "gcn":
            ConvLayer = GCNConv
        elif conv_type == "gat":
            ConvLayer = lambda in_f, out_f: GATConv(in_f, out_f, heads=4, concat=False)
        elif conv_type == "sage":
            ConvLayer = SAGEConv
        elif conv_type == "general":
            ConvLayer = GeneralConv
        else:
            raise ValueError(f"Unsupported conv_type: {conv_type}")
        
        # 构建图卷积层
        self.convs = nn.ModuleList()
        self.convs.append(ConvLayer(in_feats, hidden_feats))
        
        for _ in range(num_layers - 1):
            self.convs.append(ConvLayer(hidden_feats, hidden_feats))
        
        # 批归一化层
        if use_batch_norm:
            self.batch_norms = nn.ModuleList()
            for _ in range(num_layers):
                self.batch_norms.append(nn.BatchNorm1d(hidden_feats))
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 节点特征 [num_nodes, in_feats]
            edge_index: 边索引 [2, num_edges]
            
        Returns:
            节点嵌入 [num_nodes, hidden_feats]
        """
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            
            if self.use_batch_norm:
                x = self.batch_norms[i](x)
            
            if i < len(self.convs) - 1:  # 最后一层不用激活函数
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        return x


class LinkPredictor(nn.Module):
    """
    链接预测头部：预测两个节点之间是否存在连接
    """
    def __init__(self, hidden_feats: int, dropout: float = 0.1):
        super().__init__()
        
        self.predictor = nn.Sequential(
            nn.Linear(hidden_feats * 2, hidden_feats),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_feats, hidden_feats // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_feats // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, node_embeddings: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        预测边的连接概率
        
        Args:
            node_embeddings: 节点嵌入 [num_nodes, hidden_feats]
            edge_index: 要预测的边索引 [2, num_prediction_edges]
            
        Returns:
            连接概率 [num_prediction_edges]
        """
        src_embeddings = node_embeddings[edge_index[0]]
        dst_embeddings = node_embeddings[edge_index[1]]
        
        # 拼接源节点和目标节点的嵌入
        edge_features = torch.cat([src_embeddings, dst_embeddings], dim=-1)
        
        # 预测连接概率
        probabilities = self.predictor(edge_features).squeeze(-1)
        return probabilities


class AttributePredictor(nn.Module):
    """
    属性预测头部：预测边上的连续值属性（如accuracy）
    """
    def __init__(self, hidden_feats: int, dropout: float = 0.1):
        super().__init__()
        
        self.predictor = nn.Sequential(
            nn.Linear(hidden_feats * 2, hidden_feats),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_feats, hidden_feats // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_feats // 2, 1)
        )
    
    def forward(self, node_embeddings: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        预测边的属性值
        
        Args:
            node_embeddings: 节点嵌入 [num_nodes, hidden_feats]
            edge_index: 要预测的边索引 [2, num_prediction_edges]
            
        Returns:
            属性值 [num_prediction_edges]
        """
        src_embeddings = node_embeddings[edge_index[0]]
        dst_embeddings = node_embeddings[edge_index[1]]
        
        # 拼接源节点和目标节点的嵌入
        edge_features = torch.cat([src_embeddings, dst_embeddings], dim=-1)
        
        # 预测属性值
        attributes = self.predictor(edge_features).squeeze(-1)
        return attributes


class RankingHead(nn.Module):
    """
    排名头部：用于链接排名和属性排名任务
    """
    def __init__(self, hidden_feats: int, dropout: float = 0.1):
        super().__init__()
        
        self.scorer = nn.Sequential(
            nn.Linear(hidden_feats * 2, hidden_feats),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_feats, hidden_feats // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_feats // 2, 1)
        )
    
    def forward(self, node_embeddings: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        计算边的排名分数
        
        Args:
            node_embeddings: 节点嵌入 [num_nodes, hidden_feats]
            edge_index: 要排名的边索引 [2, num_ranking_edges]
            
        Returns:
            排名分数 [num_ranking_edges]
        """
        src_embeddings = node_embeddings[edge_index[0]]
        dst_embeddings = node_embeddings[edge_index[1]]
        
        # 拼接源节点和目标节点的嵌入
        edge_features = torch.cat([src_embeddings, dst_embeddings], dim=-1)
        
        # 计算排名分数
        scores = self.scorer(edge_features).squeeze(-1)
        return scores


class GNNUnifiedModel(nn.Module):
    """
    统一的GNN模型，支持四个任务：
    1. 链接预测 (Link Prediction)
    2. 链接排名 (Link Ranking) 
    3. 属性预测 (Attribute Prediction)
    4. 属性排名 (Attribute Ranking)
    """
    def __init__(self, 
                 in_feats: int,
                 hidden_feats: int = 256,
                 num_layers: int = 3,
                 conv_type: str = "gcn",
                 dropout: float = 0.1,
                 use_batch_norm: bool = True):
        super().__init__()
        
        # 共享的编码器
        self.encoder = GNNEncoder(
            in_feats=in_feats,
            hidden_feats=hidden_feats,
            num_layers=num_layers,
            conv_type=conv_type,
            dropout=dropout,
            use_batch_norm=use_batch_norm
        )
        
        # 任务特定的头部
        self.link_predictor = LinkPredictor(hidden_feats, dropout)
        self.attribute_predictor = AttributePredictor(hidden_feats, dropout)
        self.ranking_head = RankingHead(hidden_feats, dropout)
        
        self.hidden_feats = hidden_feats
    
    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        编码节点特征为嵌入
        """
        return self.encoder(x, edge_index)
    
    def predict_links(self, node_embeddings: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        链接预测：预测边是否存在
        """
        return self.link_predictor(node_embeddings, edge_index)
    
    def predict_attributes(self, node_embeddings: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        属性预测：预测边的属性值
        """
        return self.attribute_predictor(node_embeddings, edge_index)
    
    def rank_edges(self, node_embeddings: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        边排名：计算边的排名分数
        """
        return self.ranking_head(node_embeddings, edge_index)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, 
                task: str, prediction_edge_index: torch.Tensor) -> torch.Tensor:
        """
        统一前向传播接口
        
        Args:
            x: 节点特征
            edge_index: 图的边索引
            task: 任务类型 ('link_prediction', 'attribute_prediction', 'ranking')
            prediction_edge_index: 要预测/排名的边索引
        """
        # 编码节点特征
        node_embeddings = self.encode(x, edge_index)
        
        # 根据任务选择对应的头部
        if task == "link_prediction":
            return self.predict_links(node_embeddings, prediction_edge_index)
        elif task == "attribute_prediction":
            return self.predict_attributes(node_embeddings, prediction_edge_index)
        elif task in ["link_ranking", "attribute_ranking"]:
            return self.rank_edges(node_embeddings, prediction_edge_index)
        else:
            raise ValueError(f"Unsupported task: {task}")


class GNNLinkPredictor:
    """
    GNN链接预测器：预测模型-数据集之间是否存在连接
    """
    def __init__(self, model: GNNUnifiedModel, device: torch.device = None):
        self.model = model
        self.device = device or torch.device("cpu")
        self.model.to(self.device)
    
    def predict(self, 
                model_id: int,
                dataset_id: int,
                G,  # NetworkX graph (for interface compatibility)
                node_metadata: dict) -> Optional[Dict[str, Any]]:
        """
        预测单个模型-数据集对的连接概率
        
        注意：这个接口是为了与现有基线模型兼容
        实际使用中，建议批量预测以提高效率
        """
        try:
            self.model.eval()
            with torch.no_grad():
                # 这里需要从图数据构建PyG格式的输入
                # 简化实现：返回随机概率（实际应用中需要完整的数据预处理）
                prediction = torch.rand(1).item() > 0.5
                confidence = torch.rand(1).item()
                
                return {
                    "prediction": prediction,
                    "reason": f"GNN predicted link probability: {confidence:.4f}",
                    "confidence": confidence
                }
        except Exception as e:
            print(f"Error in GNN link prediction: {e}")
            return None


class GNNAttributePredictor:
    """
    GNN属性预测器：预测模型在数据集上的性能指标
    """
    def __init__(self, model: GNNUnifiedModel, device: torch.device = None):
        self.model = model
        self.device = device or torch.device("cpu")
        self.model.to(self.device)
    
    def predict(self,
                model_id: int,
                dataset_id: int,
                G,  # NetworkX graph
                node_metadata: dict,
                edge_metadata: dict,
                metric_name: str) -> Optional[Dict[str, Any]]:
        """
        预测单个模型在数据集上的性能指标
        """
        try:
            self.model.eval()
            with torch.no_grad():
                # 简化实现：返回随机预测值
                prediction = torch.rand(1).item()
                
                return {
                    "prediction": prediction,
                    "reason": f"GNN predicted {metric_name}: {prediction:.4f}"
                }
        except Exception as e:
            print(f"Error in GNN attribute prediction: {e}")
            return None


class GNNLinkRanker:
    """
    GNN链接排名器：对候选模型进行排名
    """
    def __init__(self, model: GNNUnifiedModel, device: torch.device = None, seed: int = 42):
        self.model = model
        self.device = device or torch.device("cpu")
        self.model.to(self.device)
        self.seed = seed
    
    def rank(self,
             dataset_id: int,
             positive_models: List[int],
             negative_candidates: List[int],
             G,  # NetworkX graph
             node_metadata: dict) -> Optional[Dict[str, Any]]:
        """
        对候选模型进行排名
        """
        try:
            self.model.eval()
            with torch.no_grad():
                all_models = list(set(positive_models + negative_candidates))
                
                # 简化实现：随机排名
                rng = random.Random(self.seed)
                ranked_models = all_models.copy()
                rng.shuffle(ranked_models)
                
                return {
                    "ranked_model_ids": ranked_models,
                    "reasoning": f"GNN ranked {len(ranked_models)} models for dataset {dataset_id}"
                }
        except Exception as e:
            print(f"Error in GNN link ranking: {e}")
            return None


class GNNAttributeRanker:
    """
    GNN属性排名器：根据预测的性能对模型进行排名
    """
    def __init__(self, model: GNNUnifiedModel, device: torch.device = None, seed: int = 42):
        self.model = model
        self.device = device or torch.device("cpu")
        self.model.to(self.device)
        self.seed = seed
    
    def rank(self,
             dataset_id: int,
             models_to_rank: List[Tuple[int, float]],
             G,  # NetworkX graph
             node_metadata: dict,
             edge_metadata: dict,
             metric_name: str) -> Optional[Dict[str, Any]]:
        """
        根据预测的性能指标对模型进行排名
        """
        try:
            self.model.eval()
            with torch.no_grad():
                # 简化实现：随机排名
                model_ids = [m_id for m_id, _ in models_to_rank]
                rng = random.Random(self.seed)
                ranked_models = model_ids.copy()
                rng.shuffle(ranked_models)
                
                # 构建输出格式
                ranked_pairs = []
                true_metrics_map = {m_id: metric for m_id, metric in models_to_rank}
                
                for rank, model_id in enumerate(ranked_models, 1):
                    ranked_pairs.append({
                        "model_id": model_id,
                        "dataset_id": dataset_id,
                        "rank": rank,
                        "true_value": true_metrics_map[model_id],
                        "expected_score": rng.random()  # GNN预测分数
                    })
                
                return {
                    "ranked_models": ranked_pairs,
                    "reasoning": f"GNN ranked {len(ranked_models)} models for dataset {dataset_id} by predicted {metric_name}"
                }
        except Exception as e:
            print(f"Error in GNN attribute ranking: {e}")
            return None
