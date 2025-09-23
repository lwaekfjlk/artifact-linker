#!/usr/bin/env python3
"""
GNN链接排名器

使用统一的GNN架构对候选模型进行排名。
"""

from __future__ import annotations
import torch
from torch_geometric.data import Data
from typing import Dict, List, Optional, Tuple, Any
import networkx as nx
import random

try:
    from .gnn_unified_models import GNNUnifiedModel
    from .gnn_link_predictor import GNNLinkPredictor  # 重用数据转换逻辑
except ImportError:
    print("Warning: GNN unified models not available")
    GNNUnifiedModel = None
    GNNLinkPredictor = None


class GNNLinkRanker:
    """
    GNN链接排名器
    
    对候选模型与数据集的连接可能性进行排名
    """
    
    def __init__(self, 
                 model_path: Optional[str] = None,
                 hidden_feats: int = 256,
                 device: Optional[torch.device] = None,
                 seed: int = 42):
        """
        初始化GNN链接排名器
        """
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.hidden_feats = hidden_feats
        self.model = None
        self.model_path = model_path
        self.is_initialized = False
        self.seed = seed
        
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
    
    def rank(self,
             dataset_id: int,
             positive_models: List[int],
             negative_candidates: List[int],
             G: nx.Graph,
             node_metadata: dict) -> Optional[Dict[str, Any]]:
        """
        对候选模型进行排名
        
        Args:
            dataset_id: 数据集ID
            positive_models: 已知连接的模型ID列表
            negative_candidates: 候选模型ID列表
            G: NetworkX图
            node_metadata: 节点元数据
            
        Returns:
            排名结果字典
        """
        try:
            all_models = list(set(positive_models + negative_candidates))
            
            if not all_models:
                return {
                    "ranked_model_ids": [],
                    "reasoning": "No models to rank"
                }
            
            if not GNNUnifiedModel:
                # 如果GNN模型不可用，使用基线排名
                return self._baseline_rank(dataset_id, all_models, G, node_metadata)
            
            # 检查数据集是否存在
            if dataset_id not in G.nodes:
                return self._baseline_rank(dataset_id, all_models, G, node_metadata)
            
            # 转换图格式
            data = self._link_predictor._convert_nx_to_pyg(G, node_metadata)
            
            # 初始化模型
            if not self.is_initialized:
                self._initialize_model(data.x.size(1))
            
            # 获取数据集索引
            dataset_idx = data.node_to_idx[dataset_id]
            
            # 过滤有效的模型
            valid_models = [m for m in all_models if m in data.node_to_idx]
            if not valid_models:
                return self._baseline_rank(dataset_id, all_models, G, node_metadata)
            
            # 创建预测边：所有模型到目标数据集
            model_indices = [data.node_to_idx[m] for m in valid_models]
            dataset_indices = [dataset_idx] * len(model_indices)
            
            prediction_edges = torch.tensor([model_indices, dataset_indices], dtype=torch.long)
            
            # 模型预测
            self.model.eval()
            with torch.no_grad():
                data = data.to(self.device)
                prediction_edges = prediction_edges.to(self.device)
                
                # 计算排名分数
                scores = self.model(data.x, data.edge_index,
                                  task="link_ranking",
                                  prediction_edge_index=prediction_edges)
                
                scores = scores.cpu().numpy()
            
            # 根据分数排序（降序）
            model_score_pairs = list(zip(valid_models, scores))
            model_score_pairs.sort(key=lambda x: x[1], reverse=True)
            
            # 处理分数相同的情况：随机打乱
            ranked_models = []
            rng = random.Random(self.seed)
            
            i = 0
            while i < len(model_score_pairs):
                current_score = model_score_pairs[i][1]
                same_score_group = []
                
                # 收集所有相同分数的模型
                j = i
                while j < len(model_score_pairs) and abs(model_score_pairs[j][1] - current_score) < 1e-6:
                    same_score_group.append(model_score_pairs[j][0])
                    j += 1
                
                # 在相同分数组内随机排序
                rng.shuffle(same_score_group)
                ranked_models.extend(same_score_group)
                
                i = j
            
            # 添加任何在转换过程中丢失的模型（随机放在最后）
            missing_models = [m for m in all_models if m not in ranked_models]
            if missing_models:
                rng.shuffle(missing_models)
                ranked_models.extend(missing_models)
            
            dataset_name = node_metadata.get(dataset_id, {}).get("name", f"Dataset_{dataset_id}")
            
            return {
                "ranked_model_ids": ranked_models,
                "reasoning": f"GNN ranked {len(ranked_models)} candidate models for dataset '{dataset_name}' using learned embeddings"
            }
            
        except Exception as e:
            print(f"Error in GNN link ranking: {e}")
            # 使用基线排名作为备选
            return self._baseline_rank(dataset_id, all_models, G, node_metadata)
    
    def _baseline_rank(self, dataset_id: int, all_models: List[int], 
                      G: nx.Graph, node_metadata: dict) -> Dict[str, Any]:
        """
        基线排名方法：当GNN不可用时使用
        基于节点度数和下载量进行排名
        """
        try:
            models_with_scores = []
            
            for model_id in all_models:
                if model_id not in G.nodes:
                    score = 0.0
                else:
                    # 计算综合分数：度数 + 归一化下载量
                    degree = G.degree(model_id)
                    node_data = node_metadata.get(model_id, {})
                    downloads = node_data.get("downloads", 0)
                    downloads_norm = min(downloads / 100000.0, 1.0) if downloads > 0 else 0.0
                    score = degree + downloads_norm
                
                models_with_scores.append((model_id, score))
            
            # 按分数排序（降序）
            models_with_scores.sort(key=lambda x: x[1], reverse=True)
            
            # 处理相同分数的情况
            ranked_models = []
            rng = random.Random(self.seed)
            
            i = 0
            while i < len(models_with_scores):
                current_score = models_with_scores[i][1]
                same_score_group = []
                
                j = i
                while j < len(models_with_scores) and abs(models_with_scores[j][1] - current_score) < 1e-6:
                    same_score_group.append(models_with_scores[j][0])
                    j += 1
                
                rng.shuffle(same_score_group)
                ranked_models.extend(same_score_group)
                
                i = j
            
            dataset_name = node_metadata.get(dataset_id, {}).get("name", f"Dataset_{dataset_id}")
            
            return {
                "ranked_model_ids": ranked_models,
                "reasoning": f"Baseline ranked {len(ranked_models)} candidate models for dataset '{dataset_name}' by degree and downloads"
            }
            
        except Exception as e:
            print(f"Error in baseline ranking: {e}")
            # 最后的备选：随机排名
            rng = random.Random(self.seed)
            ranked_models = all_models.copy()
            rng.shuffle(ranked_models)
            
            return {
                "ranked_model_ids": ranked_models,
                "reasoning": f"Random ranking due to error: {str(e)}"
            }
