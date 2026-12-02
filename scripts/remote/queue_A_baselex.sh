#!/bin/bash
# Machine A: waits for queue_A_baseabl.sh (PID given), then runs the base-size lexicon-source ablation
# (RoBERTa-base and XLM-R-base; added 2026-12-02). Run inside tmux.
cd ~/GraphNLI-AXb
export PATH=$HOME/.local/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PID=$1
echo "$(date) waiting for PID $PID"
while kill -0 "$PID" 2>/dev/null; do sleep 300; done
poetry run graphnli-pipeline configs/experiment_0014.yaml \
  --only sick_en_base_lex_wordnet,sick_en_base_lex_wiktionary,xling_base_en_to_pt_lex_no_wiktionary,xling_base_en_to_pt_lex_no_wordnet_ptlkb,xling_base_pt_to_en_lex_no_wiktionary,xling_base_pt_to_en_lex_no_wordnet_ptlkb \
  2>&1 | tee -a logs/experiment_0014_A_baselex.log
