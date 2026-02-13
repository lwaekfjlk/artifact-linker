#!/usr/bin/env bash
# Run all LLM experiments by calling sub-scripts.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "========== LLM Link Prediction =========="
bash "$SCRIPT_DIR/run_llm_link_pred.sh"

echo "========== LLM Link Ranking =========="
bash "$SCRIPT_DIR/run_llm_link_rank.sh"

echo "========== LLM Attribute Prediction =========="
bash "$SCRIPT_DIR/run_llm_attr_pred.sh"

echo "========== LLM Attribute Ranking =========="
bash "$SCRIPT_DIR/run_llm_attr_rank.sh"

echo "All LLM experiments done."
