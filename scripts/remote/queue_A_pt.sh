#!/bin/bash
# Machine A: everything machine B had pending (B down since 2026-12-05; moved 2026-12-07).
# Waits for queue_A_enbase.sh (PID given). Portuguese base-size runs first, then the last two KGNLI seeds
# with Albertina-900M (peak memory close to the 11 GB of the GTX 1080 Ti). Run inside tmux.
cd ~/GraphNLI-AXb
export PATH=$HOME/.local/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PID=$1
echo "$(date) waiting for PID $PID"
while kill -0 "$PID" 2>/dev/null; do sleep 300; done
poetry run graphnli-pipeline configs/experiment_0014.yaml \
  --only inferbr_pt_base,inferbr_pt_base_graph_baselines \
  2>&1 | tee -a logs/experiment_0014_A_pt.log
poetry run graphnli-pipeline configs/experiment_0014.yaml \
  --only inferbr_pt_base_ablation,inferbr_pt_base_lex_ptlkb,inferbr_pt_base_lex_wiktionary \
  2>&1 | tee -a logs/experiment_0014_A_pt.log
poetry run graphnli-pipeline configs/experiment_0014.yaml \
  --only inferbr_pt_large_graph_baselines \
  2>&1 | tee -a logs/experiment_0014_A_pt.log
