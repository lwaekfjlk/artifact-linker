#!/usr/bin/env bash
# Run all GNN experiments (link + attribute).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "========== GNN Link Experiments =========="
bash "$SCRIPT_DIR/run_gnn_link.sh"

echo "========== GNN Attribute Experiments =========="
bash "$SCRIPT_DIR/run_gnn_attribute.sh"

echo "All GNN experiments done."
