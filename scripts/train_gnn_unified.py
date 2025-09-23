#!/usr/bin/env python3
"""
统一的GNN模型训练脚本

支持四个任务的训练：
1. 链接预测 (Link Prediction)
2. 链接排名 (Link Ranking)
3. 属性预测 (Attribute Prediction) 
4. 属性排名 (Attribute Ranking)

可以单独训练各个任务，也可以多任务联合训练。
"""

import os
import sys
import json
import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error
import numpy as np

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from artifact_graph.models.gnn_unified_models import GNNUnifiedModel
from artifact_graph.utils.graph_builder import load_nx_graph, load_pyg_graph
from artifact_graph.utils.graph_utils import prepare_link_predictor_dataset, prepare_attribute_predictor_dataset


class GNNTrainer:
    """
    统一的GNN训练器
    """
    def __init__(self, 
                 model: GNNUnifiedModel,
                 device: torch.device,
                 learning_rate: float = 1e-3,
                 weight_decay: float = 1e-5):
        self.model = model.to(device)
        self.device = device
        
        self.optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=10, verbose=True)
        
        # 任务特定的损失函数
        self.link_criterion = nn.BCELoss()
        self.attribute_criterion = nn.MSELoss()
        self.ranking_criterion = nn.MarginRankingLoss(margin=1.0)
        
        # 训练历史
        self.train_history = {
            'link_prediction': [],
            'attribute_prediction': [],
            'link_ranking': [],
            'attribute_ranking': []
        }
    
    def train_link_prediction(self, 
                            data: torch.geometric.data.Data,
                            train_edges: torch.Tensor,
                            train_labels: torch.Tensor,
                            val_edges: torch.Tensor = None,
                            val_labels: torch.Tensor = None,
                            epochs: int = 100,
                            batch_size: int = 512) -> Dict[str, List[float]]:
        """
        训练链接预测任务
        """
        print("开始训练链接预测任务...")
        
        train_losses = []
        val_losses = []
        val_accuracies = []
        
        for epoch in range(epochs):
            # 训练阶段
            self.model.train()
            total_train_loss = 0
            num_batches = 0
            
            # 批量训练
            indices = torch.randperm(train_edges.size(1))
            for i in range(0, len(indices), batch_size):
                batch_indices = indices[i:i+batch_size]
                batch_edges = train_edges[:, batch_indices].to(self.device)
                batch_labels = train_labels[batch_indices].to(self.device)
                
                self.optimizer.zero_grad()
                
                # 前向传播
                predictions = self.model(data.x.to(self.device), 
                                       data.edge_index.to(self.device),
                                       task="link_prediction",
                                       prediction_edge_index=batch_edges)
                
                # 计算损失
                loss = self.link_criterion(predictions, batch_labels.float())
                
                # 反向传播
                loss.backward()
                self.optimizer.step()
                
                total_train_loss += loss.item()
                num_batches += 1
            
            avg_train_loss = total_train_loss / num_batches
            train_losses.append(avg_train_loss)
            
            # 验证阶段
            if val_edges is not None and val_labels is not None:
                val_loss, val_acc = self.evaluate_link_prediction(data, val_edges, val_labels)
                val_losses.append(val_loss)
                val_accuracies.append(val_acc)
                
                self.scheduler.step(val_loss)
                
                if epoch % 10 == 0:
                    print(f"Epoch {epoch:03d} | Train Loss: {avg_train_loss:.4f} | "
                          f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
            else:
                if epoch % 10 == 0:
                    print(f"Epoch {epoch:03d} | Train Loss: {avg_train_loss:.4f}")
        
        history = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'val_accuracies': val_accuracies
        }
        
        self.train_history['link_prediction'] = history
        return history
    
    def train_attribute_prediction(self,
                                 data: torch.geometric.data.Data,
                                 train_edges: torch.Tensor,
                                 train_attributes: torch.Tensor,
                                 val_edges: torch.Tensor = None,
                                 val_attributes: torch.Tensor = None,
                                 epochs: int = 100,
                                 batch_size: int = 512) -> Dict[str, List[float]]:
        """
        训练属性预测任务
        """
        print("开始训练属性预测任务...")
        
        train_losses = []
        val_losses = []
        val_mses = []
        
        for epoch in range(epochs):
            # 训练阶段
            self.model.train()
            total_train_loss = 0
            num_batches = 0
            
            # 批量训练
            indices = torch.randperm(train_edges.size(1))
            for i in range(0, len(indices), batch_size):
                batch_indices = indices[i:i+batch_size]
                batch_edges = train_edges[:, batch_indices].to(self.device)
                batch_attributes = train_attributes[batch_indices].to(self.device)
                
                self.optimizer.zero_grad()
                
                # 前向传播
                predictions = self.model(data.x.to(self.device),
                                       data.edge_index.to(self.device),
                                       task="attribute_prediction",
                                       prediction_edge_index=batch_edges)
                
                # 计算损失
                loss = self.attribute_criterion(predictions, batch_attributes.float())
                
                # 反向传播
                loss.backward()
                self.optimizer.step()
                
                total_train_loss += loss.item()
                num_batches += 1
            
            avg_train_loss = total_train_loss / num_batches
            train_losses.append(avg_train_loss)
            
            # 验证阶段
            if val_edges is not None and val_attributes is not None:
                val_loss, val_mse = self.evaluate_attribute_prediction(data, val_edges, val_attributes)
                val_losses.append(val_loss)
                val_mses.append(val_mse)
                
                self.scheduler.step(val_loss)
                
                if epoch % 10 == 0:
                    print(f"Epoch {epoch:03d} | Train Loss: {avg_train_loss:.4f} | "
                          f"Val Loss: {val_loss:.4f} | Val MSE: {val_mse:.4f}")
            else:
                if epoch % 10 == 0:
                    print(f"Epoch {epoch:03d} | Train Loss: {avg_train_loss:.4f}")
        
        history = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'val_mses': val_mses
        }
        
        self.train_history['attribute_prediction'] = history
        return history
    
    def train_ranking(self,
                     data: torch.geometric.data.Data,
                     ranking_data: List[Tuple[torch.Tensor, torch.Tensor]],  # (positive_edges, negative_edges) pairs
                     task_type: str = "link_ranking",
                     epochs: int = 100,
                     batch_size: int = 256) -> Dict[str, List[float]]:
        """
        训练排名任务（链接排名或属性排名）
        """
        print(f"开始训练{task_type}任务...")
        
        train_losses = []
        
        for epoch in range(epochs):
            self.model.train()
            total_train_loss = 0
            num_batches = 0
            
            # 随机打乱排名数据
            random.shuffle(ranking_data)
            
            for pos_edges, neg_edges in ranking_data:
                if pos_edges.size(1) == 0 or neg_edges.size(1) == 0:
                    continue
                
                # 确保正负样本数量相等
                min_size = min(pos_edges.size(1), neg_edges.size(1))
                pos_edges = pos_edges[:, :min_size]
                neg_edges = neg_edges[:, :min_size]
                
                # 批量处理
                for i in range(0, min_size, batch_size):
                    end_idx = min(i + batch_size, min_size)
                    batch_pos = pos_edges[:, i:end_idx].to(self.device)
                    batch_neg = neg_edges[:, i:end_idx].to(self.device)
                    
                    self.optimizer.zero_grad()
                    
                    # 计算正负样本的分数
                    pos_scores = self.model(data.x.to(self.device),
                                          data.edge_index.to(self.device),
                                          task=task_type,
                                          prediction_edge_index=batch_pos)
                    
                    neg_scores = self.model(data.x.to(self.device),
                                          data.edge_index.to(self.device),
                                          task=task_type,
                                          prediction_edge_index=batch_neg)
                    
                    # 排名损失：正样本分数应该高于负样本
                    target = torch.ones(pos_scores.size(0)).to(self.device)
                    loss = self.ranking_criterion(pos_scores, neg_scores, target)
                    
                    # 反向传播
                    loss.backward()
                    self.optimizer.step()
                    
                    total_train_loss += loss.item()
                    num_batches += 1
            
            if num_batches > 0:
                avg_train_loss = total_train_loss / num_batches
                train_losses.append(avg_train_loss)
                
                if epoch % 10 == 0:
                    print(f"Epoch {epoch:03d} | Train Loss: {avg_train_loss:.4f}")
        
        history = {'train_losses': train_losses}
        self.train_history[task_type] = history
        return history
    
    def evaluate_link_prediction(self, 
                                data: torch.geometric.data.Data,
                                edges: torch.Tensor,
                                labels: torch.Tensor) -> Tuple[float, float]:
        """
        评估链接预测性能
        """
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(data.x.to(self.device),
                                   data.edge_index.to(self.device),
                                   task="link_prediction",
                                   prediction_edge_index=edges.to(self.device))
            
            loss = self.link_criterion(predictions, labels.float().to(self.device)).item()
            
            # 计算准确率
            pred_binary = (predictions > 0.5).cpu().numpy()
            accuracy = accuracy_score(labels.numpy(), pred_binary)
            
            return loss, accuracy
    
    def evaluate_attribute_prediction(self,
                                    data: torch.geometric.data.Data,
                                    edges: torch.Tensor,
                                    attributes: torch.Tensor) -> Tuple[float, float]:
        """
        评估属性预测性能
        """
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(data.x.to(self.device),
                                   data.edge_index.to(self.device),
                                   task="attribute_prediction",
                                   prediction_edge_index=edges.to(self.device))
            
            loss = self.attribute_criterion(predictions, attributes.float().to(self.device)).item()
            
            # 计算MSE
            mse = mean_squared_error(attributes.numpy(), predictions.cpu().numpy())
            
            return loss, mse
    
    def save_model(self, path: str):
        """
        保存模型
        """
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_history': self.train_history
        }, path)
        print(f"模型已保存到: {path}")
    
    def load_model(self, path: str):
        """
        加载模型
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_history = checkpoint.get('train_history', {})
        print(f"模型已从{path}加载")


def prepare_training_data(G, metric_name: str = "accuracy") -> Dict[str, Any]:
    """
    准备训练数据
    """
    print("准备训练数据...")
    
    # 准备链接预测数据
    link_edges, link_labels = prepare_link_predictor_dataset(G, seed=42, balance_ratio=1.0)
    
    # 准备属性预测数据
    attr_edges, attr_values, attr_names = prepare_attribute_predictor_dataset(G, metric_name)
    
    # 转换为张量
    link_edges_tensor = torch.tensor(link_edges, dtype=torch.long).t()
    link_labels_tensor = torch.tensor(link_labels, dtype=torch.float)
    
    if attr_edges:
        attr_edges_tensor = torch.tensor(attr_edges, dtype=torch.long).t()
        attr_values_tensor = torch.tensor(attr_values, dtype=torch.float)
    else:
        attr_edges_tensor = torch.empty((2, 0), dtype=torch.long)
        attr_values_tensor = torch.empty(0, dtype=torch.float)
    
    print(f"链接预测数据: {link_edges_tensor.size(1)} 条边")
    print(f"属性预测数据: {attr_edges_tensor.size(1)} 条边")
    
    return {
        'link_edges': link_edges_tensor,
        'link_labels': link_labels_tensor,
        'attr_edges': attr_edges_tensor,
        'attr_values': attr_values_tensor
    }


def split_data(edges: torch.Tensor, 
               labels: torch.Tensor,
               train_ratio: float = 0.7,
               val_ratio: float = 0.15,
               seed: int = 42) -> Dict[str, torch.Tensor]:
    """
    分割数据为训练/验证/测试集
    """
    torch.manual_seed(seed)
    num_edges = edges.size(1)
    indices = torch.randperm(num_edges)
    
    train_size = int(train_ratio * num_edges)
    val_size = int(val_ratio * num_edges)
    
    train_idx = indices[:train_size]
    val_idx = indices[train_size:train_size + val_size]
    test_idx = indices[train_size + val_size:]
    
    return {
        'train_edges': edges[:, train_idx],
        'train_labels': labels[train_idx],
        'val_edges': edges[:, val_idx],
        'val_labels': labels[val_idx],
        'test_edges': edges[:, test_idx],
        'test_labels': labels[test_idx]
    }


def main():
    parser = argparse.ArgumentParser(description="训练统一GNN模型")
    parser.add_argument("--data_dir", type=str, default="scripts/output/artifact_graph_data",
                       help="图数据目录")
    parser.add_argument("--hidden_feats", type=int, default=256, help="隐藏层维度")
    parser.add_argument("--num_layers", type=int, default=3, help="GNN层数")
    parser.add_argument("--conv_type", type=str, default="gcn", 
                       choices=["gcn", "gat", "sage", "general"], help="图卷积类型")
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=512, help="批大小")
    parser.add_argument("--learning_rate", type=float, default=1e-3, help="学习率")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="权重衰减")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout率")
    parser.add_argument("--metric_name", type=str, default="accuracy", help="预测的指标名称")
    parser.add_argument("--tasks", type=str, nargs="+", 
                       default=["link_prediction", "attribute_prediction"],
                       choices=["link_prediction", "attribute_prediction", "link_ranking", "attribute_ranking"],
                       help="要训练的任务")
    parser.add_argument("--output_dir", type=str, default="scripts/output/gnn_models",
                       help="模型输出目录")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        # 加载图数据
        print("加载图数据...")
        G, node_metadata, edge_metadata = load_nx_graph(args.data_dir)
        pyg_data, _ = load_pyg_graph(args.data_dir, args.metric_name)
        
        # 准备训练数据
        training_data = prepare_training_data(G, args.metric_name)
        
        # 创建模型
        model = GNNUnifiedModel(
            in_feats=pyg_data.x.size(1),
            hidden_feats=args.hidden_feats,
            num_layers=args.num_layers,
            conv_type=args.conv_type,
            dropout=args.dropout
        )
        
        print(f"模型参数数量: {sum(p.numel() for p in model.parameters())}")
        
        # 创建训练器
        trainer = GNNTrainer(
            model=model,
            device=device,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay
        )
        
        # 训练各个任务
        results = {}
        
        if "link_prediction" in args.tasks and training_data['link_edges'].size(1) > 0:
            # 分割链接预测数据
            link_split = split_data(training_data['link_edges'], training_data['link_labels'])
            
            # 训练链接预测
            link_history = trainer.train_link_prediction(
                data=pyg_data,
                train_edges=link_split['train_edges'],
                train_labels=link_split['train_labels'],
                val_edges=link_split['val_edges'],
                val_labels=link_split['val_labels'],
                epochs=args.epochs,
                batch_size=args.batch_size
            )
            results['link_prediction'] = link_history
        
        if "attribute_prediction" in args.tasks and training_data['attr_edges'].size(1) > 0:
            # 分割属性预测数据
            attr_split = split_data(training_data['attr_edges'], training_data['attr_values'])
            
            # 训练属性预测
            attr_history = trainer.train_attribute_prediction(
                data=pyg_data,
                train_edges=attr_split['train_edges'],
                train_attributes=attr_split['train_labels'],
                val_edges=attr_split['val_edges'],
                val_attributes=attr_split['val_labels'],
                epochs=args.epochs,
                batch_size=args.batch_size
            )
            results['attribute_prediction'] = attr_history
        
        # 保存模型和结果
        model_path = os.path.join(args.output_dir, "gnn_unified_model.pth")
        trainer.save_model(model_path)
        
        # 保存训练历史
        history_path = os.path.join(args.output_dir, "training_history.json")
        with open(history_path, 'w') as f:
            # 转换numpy数组为列表以便JSON序列化
            serializable_results = {}
            for task, history in results.items():
                serializable_results[task] = {}
                for key, values in history.items():
                    if isinstance(values, list):
                        serializable_results[task][key] = values
                    else:
                        serializable_results[task][key] = str(values)
            
            json.dump(serializable_results, f, indent=2)
        
        print(f"训练完成！模型保存到: {model_path}")
        print(f"训练历史保存到: {history_path}")
        
    except Exception as e:
        print(f"训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
