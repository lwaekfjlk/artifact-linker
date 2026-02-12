#!/usr/bin/env bash
# Run all LLM experiments line by line, each saving its log.
# Variables: model (gpt-5.2, o3), split (transductive, inductive), hops (0, 1)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJ_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$SCRIPT_DIR"

LOGDIR="$PROJ_ROOT/data/logs"
mkdir -p "$LOGDIR"

DATA_DIR="$PROJ_ROOT/data/artifact_graph_data_v2_1125"
SPLIT_TRANS="$PROJ_ROOT/data/artifact_graph_splits_v2_1125_transductive"
SPLIT_INDUC="$PROJ_ROOT/data/artifact_graph_splits_v2_1125_inductive"
OUTPUT_DIR="$PROJ_ROOT/data/final_results"

# ==================== Link Prediction ====================

# -- Transductive --
python predict_link_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --model openai/gpt-5.2 --hops 0 --workers 4 --use-rag --rag-top-k 10  2>&1 | tee "$LOGDIR/link_pred_trans_llm_gpt52_hops0_rag.log"
python predict_link_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --model openai/gpt-5.2 --hops 1 --workers 4 --use-rag --rag-top-k 10  2>&1 | tee "$LOGDIR/link_pred_trans_llm_gpt52_hops1_rag.log"
python predict_link_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --model openai/o3      --hops 0 --workers 4 --use-rag --rag-top-k 10  2>&1 | tee "$LOGDIR/link_pred_trans_llm_o3_hops0_rag.log"
python predict_link_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --model openai/o3      --hops 1 --workers 4 --use-rag --rag-top-k 10  2>&1 | tee "$LOGDIR/link_pred_trans_llm_o3_hops1_rag.log"

# -- Inductive --
python predict_link_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --model openai/gpt-5.2 --hops 0 --workers 4 --use-rag --rag-top-k 10  2>&1 | tee "$LOGDIR/link_pred_induc_llm_gpt52_hops0_rag.log"
python predict_link_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --model openai/gpt-5.2 --hops 1 --workers 4 --use-rag --rag-top-k 10  2>&1 | tee "$LOGDIR/link_pred_induc_llm_gpt52_hops1_rag.log"
python predict_link_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --model openai/o3      --hops 0 --workers 4 --use-rag --rag-top-k 10  2>&1 | tee "$LOGDIR/link_pred_induc_llm_o3_hops0_rag.log"
python predict_link_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --model openai/o3      --hops 1 --workers 4 --use-rag --rag-top-k 10  2>&1 | tee "$LOGDIR/link_pred_induc_llm_o3_hops1_rag.log"

# ==================== Link Ranking ====================

# -- Transductive --
python rank_link_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --model openai/gpt-5.2 --hops 0 --workers 4 --use-rag --rag-top-k 10  2>&1 | tee "$LOGDIR/link_rank_trans_llm_gpt52_hops0_rag.log"
python rank_link_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --model openai/gpt-5.2 --hops 1 --workers 4 --use-rag --rag-top-k 10  2>&1 | tee "$LOGDIR/link_rank_trans_llm_gpt52_hops1_rag.log"
python rank_link_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --model openai/o3      --hops 0 --workers 4 --use-rag --rag-top-k 10  2>&1 | tee "$LOGDIR/link_rank_trans_llm_o3_hops0_rag.log"
python rank_link_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --model openai/o3      --hops 1 --workers 4 --use-rag --rag-top-k 10  2>&1 | tee "$LOGDIR/link_rank_trans_llm_o3_hops1_rag.log"

# -- Inductive --
python rank_link_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --model openai/gpt-5.2 --hops 0 --workers 4 --use-rag --rag-top-k 10  2>&1 | tee "$LOGDIR/link_rank_induc_llm_gpt52_hops0_rag.log"
python rank_link_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --model openai/gpt-5.2 --hops 1 --workers 4 --use-rag --rag-top-k 10  2>&1 | tee "$LOGDIR/link_rank_induc_llm_gpt52_hops1_rag.log"
python rank_link_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --model openai/o3      --hops 0 --workers 4 --use-rag --rag-top-k 10  2>&1 | tee "$LOGDIR/link_rank_induc_llm_o3_hops0_rag.log"
python rank_link_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --model openai/o3      --hops 1 --workers 4 --use-rag --rag-top-k 10  2>&1 | tee "$LOGDIR/link_rank_induc_llm_o3_hops1_rag.log"

# ==================== Attribute Prediction ====================

# -- Transductive --
python predict_attribute_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --model openai/gpt-5.2 --hops 0 --workers 4  2>&1 | tee "$LOGDIR/attr_pred_trans_llm_gpt52_hops0.log"
python predict_attribute_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --model openai/gpt-5.2 --hops 1 --workers 4  2>&1 | tee "$LOGDIR/attr_pred_trans_llm_gpt52_hops1.log"
python predict_attribute_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --model openai/o3      --hops 0 --workers 4  2>&1 | tee "$LOGDIR/attr_pred_trans_llm_o3_hops0.log"
python predict_attribute_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --model openai/o3      --hops 1 --workers 4  2>&1 | tee "$LOGDIR/attr_pred_trans_llm_o3_hops1.log"

# -- Inductive --
python predict_attribute_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --model openai/gpt-5.2 --hops 0 --workers 4  2>&1 | tee "$LOGDIR/attr_pred_induc_llm_gpt52_hops0.log"
python predict_attribute_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --model openai/gpt-5.2 --hops 1 --workers 4  2>&1 | tee "$LOGDIR/attr_pred_induc_llm_gpt52_hops1.log"
python predict_attribute_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --model openai/o3      --hops 0 --workers 4  2>&1 | tee "$LOGDIR/attr_pred_induc_llm_o3_hops0.log"
python predict_attribute_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --model openai/o3      --hops 1 --workers 4  2>&1 | tee "$LOGDIR/attr_pred_induc_llm_o3_hops1.log"

# ==================== Attribute Ranking ====================kan a

# -- Transductive --
python rank_attribute_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --model openai/gpt-5.2 --hops 0 --workers 4  2>&1 | tee "$LOGDIR/attr_rank_trans_llm_gpt52_hops0.log"
python rank_attribute_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --model openai/gpt-5.2 --hops 1 --workers 4  2>&1 | tee "$LOGDIR/attr_rank_trans_llm_gpt52_hops1.log"
python rank_attribute_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --model openai/o3      --hops 0 --workers 4  2>&1 | tee "$LOGDIR/attr_rank_trans_llm_o3_hops0.log"
python rank_attribute_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --model openai/o3      --hops 1 --workers 4  2>&1 | tee "$LOGDIR/attr_rank_trans_llm_o3_hops1.log"

# -- Inductive --
python rank_attribute_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --model openai/gpt-5.2 --hops 0 --workers 4  2>&1 | tee "$LOGDIR/attr_rank_induc_llm_gpt52_hops0.log"
python rank_attribute_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --model openai/gpt-5.2 --hops 1 --workers 4  2>&1 | tee "$LOGDIR/attr_rank_induc_llm_gpt52_hops1.log"
python rank_attribute_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --model openai/o3      --hops 0 --workers 4  2>&1 | tee "$LOGDIR/attr_rank_induc_llm_o3_hops0.log"
python rank_attribute_llm.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --model openai/o3      --hops 1 --workers 4  2>&1 | tee "$LOGDIR/attr_rank_induc_llm_o3_hops1.log"

echo "All LLM experiments done. Logs saved to $LOGDIR/"
