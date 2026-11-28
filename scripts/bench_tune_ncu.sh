#!/bin/bash
# Nsight Compute (--set full, source counters) on the INT8 attention kernels for the shapes of
# scripts/bench_tune_ncu.py. Usage: bash scripts/bench_tune_ncu.sh <tag> (KVQ_CUDA_SRC picks a version).
# The test container cannot lock clocks: --clock-control none. The report parsers are ncu-report-skill's helpers, copied to
# scripts/_prev_kernel/ncu_helpers/ (not in git); scripts/bench_tune_ncu_table.py tabulates their output.
TAG=${1:-base}
NCU=$(ls /opt/nvidia/nsight-compute/*/ncu /usr/local/cuda/bin/ncu 2>/dev/null | head -1)
$NCU --version
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem,memory.total --format=csv
mkdir -p $OUT/reports $OUT/analysis
$NCU --clock-control none --profile-from-start off --set full --import-source yes \
  -k "regex:int8_decode|split_reduce" -o $OUT/reports/full_$TAG -f python3 scripts/bench_tune_ncu.py
$NCU --import $OUT/reports/full_$TAG.ncu-rep --page details > $OUT/analysis/details_$TAG.txt
$NCU --import $OUT/reports/full_$TAG.ncu-rep --page raw --csv > $OUT/analysis/raw_$TAG.csv
PYTHONPATH=$(dirname $(readlink -f $NCU))/extras/python python3 scripts/_prev_kernel/ncu_helpers/analyze_reports.py \
  --run-dir $OUT --report $OUT/reports/full_$TAG.ncu-rep --tag $TAG || true
PYTHONPATH=$(dirname $(readlink -f $NCU))/extras/python python3 scripts/_prev_kernel/ncu_helpers/extract_stall_hotspots.py \
  --run-dir $OUT --report $OUT/reports/full_$TAG.ncu-rep --tag $TAG || true
