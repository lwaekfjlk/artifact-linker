#!/usr/bin/env python3
"""
GNN属性排名器

使用统一的GNN架构根据预测的性能指标对模型进行排名。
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
    from .gnn_attribute_predictor import GNNAttributePredictor  # 重用属性预测逻辑
except ImportError:
    print("Warning: GNN unified models not available")
    GNNUnifiedModel = None
    GNNLinkPredictor = None
    GNNAttributePredictor = None


class GNNAttributeRanker:
    """
    GNN属性排名器
    
    根据预测的性能指标对模型进行排名
    """
    
    def __init__(self, 
                 model_path: Optional[str] = None,
                 hidden_feats: int = 256,
                 device: Optional[torch.device] = None,
                 seed: int = 42):
        """
        初始化GNN属性排名器
        """
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.hidden_feats = hidden_feats
        self.model = None
        self.model_path = model_path
        self.is_initialized = False
        self.seed = seed
        
        # 重用其他组件的逻辑
        if GNNLinkPredictor:
            self._link_predictor = GNNLinkPredictor(device=device)
        if GNNAttributePredictor:
            self._attr_predictor = GNNAttributePredictor(model_path=model_path, device=device)
    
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
             models_to_rank: List[Tuple[int, float]],
             G: nx.Graph,
             node_metadata: dict,
             edge_metadata: dict,
             metric_name: str) -> Optional[Dict[str, Any]]:
        """
        根据预测的性能指标对模型进行排名
        
        Args:
            dataset_id: 数据集ID
            models_to_rank: 要排名的模型列表，每个元素为(model_id, true_metric_value)
            G: NetworkX图
            node_metadata: 节点元数据
            edge_metadata: 边元数据
            metric_name: 要预测的指标名称
            
        Returns:
            排名结果字典
        """
        try:
            if not models_to_rank:
                return {
                    "ranked_models": [],
                    "reasoning": "No models to rank"
                }
            
            model_ids = [m_id for m_id, _ in models_to_rank]
            
            if not GNNUnifiedModel:
                # 如果GNN模型不可用，使用基线排名
                return self._baseline_rank(dataset_id, models_to_rank, G, node_metadata, edge_metadata, metric_name)
            
            # 检查数据集是否存在
            if dataset_id not in G.nodes:
                return self._baseline_rank(dataset_id, models_to_rank, G, node_metadata, edge_metadata, metric_name)
            
            # 转换图格式
            data = self._link_predictor._convert_nx_to_pyg(G, node_metadata)
            
            # 初始化模型
            if not self.is_initialized:
                self._initialize_model(data.x.size(1))
            
            # 获取数据集索引
            dataset_idx = data.node_to_idx[dataset_id]
            
            # 过滤有效的模型
            valid_models = [(m_id, true_val) for m_id, true_val in models_to_rank if m_id in data.node_to_idx]
            if not valid_models:
                return self._baseline_rank(dataset_id, models_to_rank, G, node_metadata, edge_metadata, metric_name)
            
            # 创建预测边：所有模型到目标数据集
            model_indices = [data.node_to_idx[m_id] for m_id, _ in valid_models]
            dataset_indices = [dataset_idx] * len(model_indices)
            
            prediction_edges = torch.tensor([model_indices, dataset_indices], dtype=torch.long)
            
            # 模型预测
            self.model.eval()
            with torch.no_grad():
                data = data.to(self.device)
                prediction_edges = prediction_edges.to(self.device)
                
                # 使用属性排名任务预测分数
                scores = self.model(data.x, data.edge_index,
                                  task="attribute_ranking",
                                  prediction_edge_index=prediction_edges)
                
                scores = scores.cpu().numpy()
            
            # 根据预测分数排序（降序）
            model_score_pairs = [(valid_models[i][0], valid_models[i][1], scores[i]) 
                               for i in range(len(valid_models))]
            model_score_pairs.sort(key=lambda x: x[2], reverse=True)
            
            # 处理分数相同的情况：随机打乱
            ranked_models = []
            rng = random.Random(self.seed)
            
            i = 0
            while i < len(model_score_pairs):
                current_score = model_score_pairs[i][2]
                same_score_group = []
                
                # 收集所有相同分数的模型
                j = i
                while j < len(model_score_pairs) and abs(model_score_pairs[j][2] - current_score) < 1e-6:
                    same_score_group.append(model_score_pairs[j])
                    j += 1
                
                # 在相同分数组内随机排序
                rng.shuffle(same_score_group)
                ranked_models.extend(same_score_group)
                
                i = j
            
            # 构建输出格式
            ranked_pairs = []
            true_metrics_map = {m_id: metric for m_id, metric in models_to_rank}
            
            for rank, (model_id, true_value, predicted_score) in enumerate(ranked_models, 1):
                ranked_pairs.append({
                    "model_id": model_id,
                    "dataset_id": dataset_id,
                    "rank": rank,
                    "true_value": true_value,
                    "expected_score": float(predicted_score)
                })
            
            # 添加任何在转换过程中丢失的模型（随机放在最后）
            processed_model_ids = {r["model_id"] for r in ranked_pairs}
            missing_models = [(m_id, true_val) for m_id, true_val in models_to_rank 
                            if m_id not in processed_model_ids]
            
            if missing_models:
                rng.shuffle(missing_models)
                current_rank = len(ranked_pairs) + 1
                for model_id, true_value in missing_models:
                    ranked_pairs.append({
                        "model_id": model_id,
                        "dataset_id": dataset_id,
                        "rank": current_rank,
                        "true_value": true_value,
                        "expected_score": 0.0  # 默认分数
                    })
                    current_rank += 1
            
            dataset_name = node_metadata.get(dataset_id, {}).get("name", f"Dataset_{dataset_id}")
            
            return {
                "ranked_models": ranked_pairs,
                "reasoning": f"GNN ranked {len(ranked_pairs)} models for dataset '{dataset_name}' by predicted {metric_name} using learned embeddings"
            }
            
        except Exception as e:
            print(f"Error in GNN attribute ranking: {e}")
            # 使用基线排名作为备选
            return self._baseline_rank(dataset_id, models_to_rank, G, node_metadata, edge_metadata, metric_name)
    
    def _baseline_rank(self, dataset_id: int, models_to_rank: List[Tuple[int, float]], 
                      G: nx.Graph, node_metadata: dict, edge_metadata: dict, metric_name: str) -> Dict[str, Any]:
        """
        基线排名方法：当GNN不可用时使用
        """
        try:
            # 使用属性预测器获取预测值进行排名
            if GNNAttributePredictor and self._attr_predictor:
                models_with_predictions = []
                
                for model_id, true_value in models_to_rank:
                    prediction_result = self._attr_predictor.predict(
                        model_id=model_id,
                        dataset_id=dataset_id,
                        G=G,
                        node_metadata=node_metadata,
                        edge_metadata=edge_metadata,
                        metric_name=metric_name
                    )
                    
                    if prediction_result:
                        predicted_value = prediction_result["prediction"]
                    else:
                        predicted_value = 0.5  # 默认值
                    
                    models_with_predictions.append((model_id, true_value, predicted_value))
                
                # 按预测值排序（降序）
                models_with_predictions.sort(key=lambda x: x[2], reverse=True)
                
                # 处理相同预测值的情况
                ranked_models = []
                rng = random.Random(self.seed)
                
                i = 0
                while i < len(models_with_predictions):
                    current_pred = models_with_predictions[i][2]
                    same_pred_group = []
                    
                    j = i
                    while j < len(models_with_predictions) and abs(models_with_predictions[j][2] - current_pred) < 1e-6:
                        same_pred_group.append(models_with_predictions[j])
                        j += 1
                    
                    rng.shuffle(same_pred_group)
                    ranked_models.extend(same_pred_group)
                    
                    i = j
                
                # 构建输出格式
                ranked_pairs = []
                for rank, (model_id, true_value, predicted_value) in enumerate(ranked_models, 1):
                    ranked_pairs.append({
                        "model_id": model_id,
                        "dataset_id": dataset_id,
                        "rank": rank,
                        "true_value": true_value,
                        "expected_score": predicted_value
                    })
                
                dataset_name = node_metadata.get(dataset_id, {}).get("name", f"Dataset_{dataset_id}")
                
                return {
                    "ranked_models": ranked_pairs,
                    "reasoning": f"Baseline ranked {len(ranked_pairs)} models for dataset '{dataset_name}' by predicted {metric_name}"
                }
            
            else:
                # 最简单的基线：根据模型的图连接度排名
                models_with_scores = []
                
                for model_id, true_value in models_to_rank:
                    if model_id in G.nodes:
                        # 综合分数：度数 + 下载量
                        degree = G.degree(model_id)
                        node_data = node_metadata.get(model_id, {})
                        downloads = node_data.get("downloads", 0)
                        downloads_norm = min(downloads / 100000.0, 1.0) if downloads > 0 else 0.0
                        score = degree + downloads_norm
                    else:
                        score = 0.0
                    
                    models_with_scores.append((model_id, true_value, score))
                
                # 按分数排序（降序）
                models_with_scores.sort(key=lambda x: x[2], reverse=True)
                
                # 处理相同分数的情况
                ranked_models = []
                rng = random.Random(self.seed)
                
                i = 0
                while i < len(models_with_scores):
                    current_score = models_with_scores[i][2]
                    same_score_group = []
                    
                    j = i
                    while j < len(models_with_scores) and abs(models_with_scores[j][2] - current_score) < 1e-6:
                        same_score_group.append(models_with_scores[j])
                        j += 1
                    
                    rng.shuffle(same_score_group)
                    ranked_models.extend(same_score_group)
                    
                    i = j
                
                # 构建输出格式
                ranked_pairs = []
                for rank, (model_id, true_value, score) in enumerate(ranked_models, 1):
                    ranked_pairs.append({
                        "model_id": model_id,
                        "dataset_id": dataset_id,
                        "rank": rank,
                        "true_value": true_value,
                        "expected_score": score
                    })
                
                dataset_name = node_metadata.get(dataset_id, {}).get("name", f"Dataset_{dataset_id}")
                
                return {
                    "ranked_models": ranked_pairs,
                    "reasoning": f"Simple baseline ranked {len(ranked_pairs)} models for dataset '{dataset_name}' by connectivity and downloads"
                }
                
        except Exception as e:
            print(f"Error in baseline ranking: {e}")
            
            # 最后的备选：随机排名
            model_ids = [m_id for m_id, _ in models_to_rank]
            rng = random.Random(self.seed)
            rng.shuffle(model_ids)
            
            ranked_pairs = []
            true_metrics_map = {m_id: metric for m_id, metric in models_to_rank}
            
            for rank, model_id in enumerate(model_ids, 1):
                ranked_pairs.append({
                    "model_id": model_id,
                    "dataset_id": dataset_id,
                    "rank": rank,
                    "true_value": true_metrics_map[model_id],
                    "expected_score": rng.random()  # 随机分数
                })
            
            return {
                "ranked_models": ranked_pairs,
                "reasoning": f"Random ranking due to error: {str(e)}"
            }
