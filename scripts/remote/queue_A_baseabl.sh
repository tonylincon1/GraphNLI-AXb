#!/bin/bash
# Machine A: waits for the cross-lingual lexicon queue (queue_A_xllex.sh, PID given), then runs the
# RoBERTa-base ablation (added 2026-12-02). Run inside tmux.
cd ~/GraphNLI-AXb
export PATH=$HOME/.local/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PID=$1
echo "$(date) waiting for PID $PID"
while kill -0 "$PID" 2>/dev/null; do sleep 300; done
poetry run graphnli-pipeline configs/experiment_0014.yaml --only sick_en_base_ablation \
  2>&1 | tee -a logs/experiment_0014_A_baseabl.log
