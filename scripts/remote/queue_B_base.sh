#!/bin/bash
# Machine B: wait for the Albertina-900M queue (exp14_B2), then the base-size encoders:
# roberta-base (SICK) and Albertina 100M (InferBR), [CLS], COVER and the three graph baselines.
cd ~/GraphNLI-AXb
export PATH=$HOME/.local/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PID=$1
while kill -0 "$PID" 2>/dev/null; do sleep 300; done
poetry run graphnli-pipeline configs/experiment_0014.yaml \
  --only sick_en_base,inferbr_pt_base,sick_en_base_graph_baselines,sick_en_base_kbert,inferbr_pt_base_graph_baselines \
  2>&1 | tee -a logs/experiment_0014_B_base.log
