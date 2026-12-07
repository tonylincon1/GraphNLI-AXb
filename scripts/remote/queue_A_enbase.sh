#!/bin/bash
# Machine A: English base-size runs moved from machine B (B down since 2026-12-05; added 2026-12-07).
# RoBERTa-base [CLS] and COVER first (reference of sick_en_base_ablation), then the graph baselines.
# Run inside tmux. When B comes back, drop these pipelines from queue_B_base.sh.
cd ~/GraphNLI-AXb
export PATH=$HOME/.local/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
poetry run graphnli-pipeline configs/experiment_0014.yaml \
  --only sick_en_base,sick_en_base_graph_baselines,sick_en_base_kbert \
  2>&1 | tee -a logs/experiment_0014_A_enbase.log
