#!/usr/bin/env bash
# Run all GNN attribute prediction & ranking experiments with different models.
CUDA_VISIBLE_DEVICES=3
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJ_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$SCRIPT_DIR"

LOGDIR="$PROJ_ROOT/data/logs"
SPLIT_TRANS="$PROJ_ROOT/data/artifact_graph_splits_v2_1125_transductive"
SPLIT_INDUC="$PROJ_ROOT/data/artifact_graph_splits_v2_1125_inductive_support"
RESULTS="$PROJ_ROOT/data/final_results"
mkdir -p "$LOGDIR"

# Shared hyperparameters
HIDDEN=128
LAYERS=3
HEADS=8
EPOCHS=2000
COMMON="--hidden $HIDDEN --num-layers $LAYERS --heads $HEADS --epochs $EPOCHS"

# ==================== Attribute Prediction ====================

# -- Transductive --
for MODEL in gatv2 gcn ncn ncnc neognn buddy; do
  for EMB in random embedding; do
    CUDA_VISIBLE_DEVICES=3 python predict_attribute_gnn.py --split-dir "$SPLIT_TRANS" --gnn-model $MODEL --embedding-mode $EMB $COMMON 2>&1 | tee "$LOGDIR/attr_pred_trans_${MODEL}_${EMB/embedding/emb}.log"
  done
done

# -- Inductive --
for MODEL in gatv2 gcn ncn ncnc neognn buddy; do
  for EMB in random embedding; do
    CUDA_VISIBLE_DEVICES=3 python predict_attribute_gnn.py --split-dir "$SPLIT_INDUC" --gnn-model $MODEL --embedding-mode $EMB $COMMON 2>&1 | tee "$LOGDIR/attr_pred_induc_${MODEL}_${EMB/embedding/emb}.log"
  done
done

# ==================== Attribute Ranking ====================

# -- Transductive --
for MODEL in gatv2 gcn ncn ncnc neognn buddy; do
  for EMB in random emb; do
    CUDA_VISIBLE_DEVICES=3 python rank_attribute_gnn.py --split-dir "$SPLIT_TRANS" --model-path "$RESULTS/trans_gnn_${MODEL}_attribute_prediction_model_${EMB}.pth" --gnn-model $MODEL --embedding-mode ${EMB/emb/embedding} 2>&1 | tee "$LOGDIR/attr_rank_trans_${MODEL}_${EMB}.log"
  done
done

# -- Inductive --
for MODEL in gatv2 gcn ncn ncnc neognn buddy; do
  for EMB in random emb; do
    CUDA_VISIBLE_DEVICES=3 python rank_attribute_gnn.py --split-dir "$SPLIT_INDUC" --model-path "$RESULTS/induc_gnn_${MODEL}_attribute_prediction_model_${EMB}.pth" --gnn-model $MODEL --embedding-mode ${EMB/emb/embedding} 2>&1 | tee "$LOGDIR/attr_rank_induc_${MODEL}_${EMB}.log"
  done
done

echo "All attribute experiments done. Logs saved to $LOGDIR/"
