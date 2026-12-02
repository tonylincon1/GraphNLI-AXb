#!/bin/bash
# Machine B: waits for the base-size queue (queue_B_base.sh, PID given), then runs the Albertina-100M
# ablation (added 2026-12-02). Run inside screen.
cd ~/GraphNLI-AXb
export PATH=$HOME/.local/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PID=$1
echo "$(date) waiting for PID $PID"
while kill -0 "$PID" 2>/dev/null; do sleep 300; done
poetry run graphnli-pipeline configs/experiment_0014.yaml --only inferbr_pt_base_ablation \
  2>&1 | tee -a logs/experiment_0014_B_baseabl.log
