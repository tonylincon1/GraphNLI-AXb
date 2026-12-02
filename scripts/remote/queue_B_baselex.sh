#!/bin/bash
# Machine B: waits for queue_B_baseabl.sh (PID given), then runs the Albertina-100M lexicon-source
# ablation (added 2026-12-02). Run inside screen.
cd ~/GraphNLI-AXb
export PATH=$HOME/.local/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PID=$1
echo "$(date) waiting for PID $PID"
while kill -0 "$PID" 2>/dev/null; do sleep 300; done
poetry run graphnli-pipeline configs/experiment_0014.yaml \
  --only inferbr_pt_base_lex_ptlkb,inferbr_pt_base_lex_wiktionary \
  2>&1 | tee -a logs/experiment_0014_B_baselex.log
