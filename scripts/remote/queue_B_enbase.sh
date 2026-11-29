#!/bin/bash
# Machine B: wait for the Albertina queue (exp14_B2), then train roberta-base on SICK ([CLS] and COVER).
cd ~/GraphNLI-AXb
export PATH=$HOME/.local/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PID=$1
while kill -0 "$PID" 2>/dev/null; do sleep 300; done
poetry run graphnli-pipeline configs/experiment_0014.yaml --only sick_en_base 2>&1 | tee -a logs/experiment_0014_B_enbase.log
