#!/usr/bin/env bash
# Run all LLM link prediction experiments.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJ_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$SCRIPT_DIR"

LOGDIR="$PROJ_ROOT/data/logs"
mkdir -p "$LOGDIR"

DATA_DIR="$PROJ_ROOT/data/artifact_graph_data_v2_1125"
SPLIT_TRANS="$PROJ_ROOT/data/artifact_graph_splits_v2_1125_transductive"
SPLIT_INDUC="$PROJ_ROOT/data/artifact_graph_splits_v2_1125_inductive_support"
OUTPUT_DIR="$PROJ_ROOT/data/final_results"

COMMON="--data-dir $DATA_DIR --output-dir $OUTPUT_DIR --workers 4 --use-rag --rag-top-k 10"

# -- Transductive --
for MODEL in "openai/gpt-5.2" "openai/o3"; do
  TAG=$(echo "$MODEL" | sed 's|openai/||; s|[-.]||g')
  for HOPS in 0 1; do
    python predict_link_llm.py --split-dir "$SPLIT_TRANS" --model "$MODEL" --hops $HOPS $COMMON 2>&1 | tee "$LOGDIR/link_pred_trans_llm_${TAG}_hops${HOPS}_rag.log"
  done
done

# -- Inductive --
for MODEL in "openai/gpt-5.2" "openai/o3"; do
  TAG=$(echo "$MODEL" | sed 's|openai/||; s|[-.]||g')
  for HOPS in 0 1; do
    python predict_link_llm.py --split-dir "$SPLIT_INDUC" --model "$MODEL" --hops $HOPS $COMMON 2>&1 | tee "$LOGDIR/link_pred_induc_llm_${TAG}_hops${HOPS}_rag.log"
  done
done

echo "LLM link prediction done. Logs saved to $LOGDIR/"
