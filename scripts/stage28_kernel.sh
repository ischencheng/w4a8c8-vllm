#!/bin/bash
# Prefill kernel iteration: compile (ptxas register / spill report), tests, kernel benchmark, ncu.
#   KVQ_STAGE="compile tests bench ncu" selects the steps; BENCH_ARGS goes to bench_prefill.py.
set -x
export KVQ_PTXAS_V=1
STEPS=${KVQ_STAGE:-"compile tests bench ncu"}
for s in $STEPS; do
  case $s in
    compile) python -c "from kvq import cuda_kernels as ck; ck.prefill_ext()" > $OUT/compile.log 2>&1
             grep -E "Compiling entry|registers|spill" $OUT/compile.log | sed 's/ptxas info    : //' ;;
    tests) python -m pytest -q --tb=line tests/test_prefill_kernel.py 2>&1 | tail -15 ;;
    alltests) python -m pytest -q --tb=line tests/test_prefill_kernel.py tests/test_cuda_kernels.py tests/test_cudagraph.py 2>&1 | tail -15 ;;
    bench) python scripts/bench_prefill.py $BENCH_ARGS ;;
    ncu) bash scripts/ncu_prefill.sh 8192 > $OUT/ncu.log 2>&1
         grep -E "int8_prefill_kernel|flash_fwd|Duration|Compute \(SM\) Throughput|Registers Per|Achieved Occupancy|Theoretical Occupancy|Issue Slots Busy|Executed Ipc A" $OUT/prefill_details.txt | head -60
         NCU=$(ls /opt/nvidia/nsight-compute/*/ncu /usr/local/cuda/bin/ncu 2>/dev/null | head -1)
         $NCU --import $OUT/prefill.ncu-rep --page raw --csv --print-metric-instances details \
           --metrics sass__inst_executed_per_opcode > $OUT/opcodes.csv 2>&1
         python3 scripts/ncu_opmix.py $OUT/opcodes.csv ;;
  esac
done
