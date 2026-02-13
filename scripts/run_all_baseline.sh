#!/usr/bin/env bash
# Run all Baseline experiments line by line, each saving its log.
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

# ==================== Link Prediction ====================

# -- Transductive --
python predict_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode downloads              2>&1 | tee "$LOGDIR/link_pred_trans_baseline_downloads.log"
python predict_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode random                  2>&1 | tee "$LOGDIR/link_pred_trans_baseline_random.log"
python predict_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode connectivity             2>&1 | tee "$LOGDIR/link_pred_trans_baseline_connectivity.log"
python predict_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode common_neighbors         2>&1 | tee "$LOGDIR/link_pred_trans_baseline_common_neighbors.log"
python predict_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode jaccard                  2>&1 | tee "$LOGDIR/link_pred_trans_baseline_jaccard.log"
python predict_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode adamic_adar              2>&1 | tee "$LOGDIR/link_pred_trans_baseline_adamic_adar.log"
python predict_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode preferential_attachment   2>&1 | tee "$LOGDIR/link_pred_trans_baseline_preferential_attachment.log"
python predict_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode resource_allocation       2>&1 | tee "$LOGDIR/link_pred_trans_baseline_resource_allocation.log"
python predict_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode katz                     2>&1 | tee "$LOGDIR/link_pred_trans_baseline_katz.log"
python predict_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode matrix_factorization   2>&1 | tee "$LOGDIR/link_pred_trans_baseline_matrix_factorization.log"

# -- Inductive --
python predict_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode downloads              2>&1 | tee "$LOGDIR/link_pred_induc_baseline_downloads.log"
python predict_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode random                  2>&1 | tee "$LOGDIR/link_pred_induc_baseline_random.log"
python predict_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode connectivity             2>&1 | tee "$LOGDIR/link_pred_induc_baseline_connectivity.log"
python predict_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode common_neighbors         2>&1 | tee "$LOGDIR/link_pred_induc_baseline_common_neighbors.log"
python predict_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode jaccard                  2>&1 | tee "$LOGDIR/link_pred_induc_baseline_jaccard.log"
python predict_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode adamic_adar              2>&1 | tee "$LOGDIR/link_pred_induc_baseline_adamic_adar.log"
python predict_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode preferential_attachment   2>&1 | tee "$LOGDIR/link_pred_induc_baseline_preferential_attachment.log"
python predict_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode resource_allocation       2>&1 | tee "$LOGDIR/link_pred_induc_baseline_resource_allocation.log"
python predict_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode katz                     2>&1 | tee "$LOGDIR/link_pred_induc_baseline_katz.log"
python predict_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode matrix_factorization   2>&1 | tee "$LOGDIR/link_pred_induc_baseline_matrix_factorization.log"

# ==================== Link Ranking ====================

# -- Transductive --
python rank_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode downloads              2>&1 | tee "$LOGDIR/link_rank_trans_baseline_downloads.log"
python rank_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode random                  2>&1 | tee "$LOGDIR/link_rank_trans_baseline_random.log"
python rank_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode connectivity             2>&1 | tee "$LOGDIR/link_rank_trans_baseline_connectivity.log"
python rank_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode common_neighbors         2>&1 | tee "$LOGDIR/link_rank_trans_baseline_common_neighbors.log"
python rank_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode jaccard                  2>&1 | tee "$LOGDIR/link_rank_trans_baseline_jaccard.log"
python rank_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode adamic_adar              2>&1 | tee "$LOGDIR/link_rank_trans_baseline_adamic_adar.log"
python rank_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode preferential_attachment   2>&1 | tee "$LOGDIR/link_rank_trans_baseline_preferential_attachment.log"
python rank_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode resource_allocation       2>&1 | tee "$LOGDIR/link_rank_trans_baseline_resource_allocation.log"
python rank_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode katz                     2>&1 | tee "$LOGDIR/link_rank_trans_baseline_katz.log"
python rank_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode matrix_factorization   2>&1 | tee "$LOGDIR/link_rank_trans_baseline_matrix_factorization.log"

# -- Inductive --
python rank_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode downloads              2>&1 | tee "$LOGDIR/link_rank_induc_baseline_downloads.log"
python rank_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode random                  2>&1 | tee "$LOGDIR/link_rank_induc_baseline_random.log"
python rank_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode connectivity             2>&1 | tee "$LOGDIR/link_rank_induc_baseline_connectivity.log"
python rank_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode common_neighbors         2>&1 | tee "$LOGDIR/link_rank_induc_baseline_common_neighbors.log"
python rank_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode jaccard                  2>&1 | tee "$LOGDIR/link_rank_induc_baseline_jaccard.log"
python rank_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode adamic_adar              2>&1 | tee "$LOGDIR/link_rank_induc_baseline_adamic_adar.log"
python rank_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode preferential_attachment   2>&1 | tee "$LOGDIR/link_rank_induc_baseline_preferential_attachment.log"
python rank_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode resource_allocation       2>&1 | tee "$LOGDIR/link_rank_induc_baseline_resource_allocation.log"
python rank_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode katz                     2>&1 | tee "$LOGDIR/link_rank_induc_baseline_katz.log"
python rank_link_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode matrix_factorization   2>&1 | tee "$LOGDIR/link_rank_induc_baseline_matrix_factorization.log"

# ==================== Attribute Prediction ====================

# -- Transductive --
python predict_attribute_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode dataset_average 2>&1 | tee "$LOGDIR/attr_pred_trans_baseline_dataset_average.log"
python predict_attribute_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode model_average   2>&1 | tee "$LOGDIR/attr_pred_trans_baseline_model_average.log"
python predict_attribute_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode global_average  2>&1 | tee "$LOGDIR/attr_pred_trans_baseline_global_average.log"

# -- Inductive --
python predict_attribute_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode dataset_average 2>&1 | tee "$LOGDIR/attr_pred_induc_baseline_dataset_average.log"
python predict_attribute_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode model_average   2>&1 | tee "$LOGDIR/attr_pred_induc_baseline_model_average.log"
python predict_attribute_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode global_average  2>&1 | tee "$LOGDIR/attr_pred_induc_baseline_global_average.log"

# ==================== Attribute Ranking ====================

# -- Transductive --
python rank_attribute_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode dataset_average 2>&1 | tee "$LOGDIR/attr_rank_trans_baseline_dataset_average.log"
python rank_attribute_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode model_average   2>&1 | tee "$LOGDIR/attr_rank_trans_baseline_model_average.log"
python rank_attribute_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_TRANS" --output-dir "$OUTPUT_DIR" --mode global_average  2>&1 | tee "$LOGDIR/attr_rank_trans_baseline_global_average.log"

# -- Inductive --
python rank_attribute_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode dataset_average 2>&1 | tee "$LOGDIR/attr_rank_induc_baseline_dataset_average.log"
python rank_attribute_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode model_average   2>&1 | tee "$LOGDIR/attr_rank_induc_baseline_model_average.log"
python rank_attribute_baseline.py --data-dir "$DATA_DIR" --split-dir "$SPLIT_INDUC" --output-dir "$OUTPUT_DIR" --mode global_average  2>&1 | tee "$LOGDIR/attr_rank_induc_baseline_global_average.log"

echo "All baseline experiments done. Logs saved to $LOGDIR/"
