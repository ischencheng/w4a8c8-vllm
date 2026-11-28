#!/bin/bash
# Nsight Compute on the prefill attention kernels (the test container cannot lock clocks -> --clock-control none).
set -x
NCU=$(ls /opt/nvidia/nsight-compute/*/ncu /usr/local/cuda/bin/ncu 2>/dev/null | head -1)
cd scripts
$NCU --clock-control none --profile-from-start off --target-processes all \
  --kernel-name regex:"flash|int8_prefill" \
  --section SpeedOfLight --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis \
  --section Occupancy --section LaunchStats --section WarpStateStats --section InstructionStats \
  --metrics sm__inst_executed_pipe_tensor_op_imma.sum,sm__inst_executed_pipe_tensor_op_hmma.sum,sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,sm__pipe_tensor_op_imma_cycles_active.avg.pct_of_peak_sustained_active,smsp__inst_executed_pipe_alu.sum,smsp__inst_executed_pipe_fma.sum,smsp__inst_executed_pipe_xu.sum,smsp__inst_executed_pipe_lsu.sum,sm__cycles_elapsed.avg \
  -o $OUT/prefill -f python3 ncu_prefill.py ${1:-8192}
$NCU --import $OUT/prefill.ncu-rep --csv --page raw > $OUT/prefill_raw.csv
$NCU --import $OUT/prefill.ncu-rep --page details > $OUT/prefill_details.txt
