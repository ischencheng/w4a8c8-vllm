#!/bin/bash
# H100: SM90 tests (quick), kernel microbenchmark under CUDA graphs (variants x split threshold), ncu.
# CFGS / MINCH override the variant and threshold lists.
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.max.mem --format=csv
python - <<'PY'
import inspect, vllm.v1.attention.backends.triton_attn as t
src = inspect.getsource(t)
print("vllm triton_attn NUM_PAR_SOFTMAX_SEGMENTS", t.NUM_PAR_SOFTMAX_SEGMENTS, "64-segment path:", "max_seqs_64_segments" in src)
PY
cd tests && python -m pytest -q -x test_sm90.py 2>&1 | tail -3 && cd ..
cd scripts
python bench_sm90.py --cfgs ${CFGS:-0,100,200,400,1,2} --min-ch ${MINCH:-8,4} 2>&1 | grep -v Warning
cd ..
CFGS=0,200,2 bash scripts/ext_sm90_ncu.sh 128 32768 8 2>&1 | tail -2
CFGS=0,200,2 bash scripts/ext_sm90_ncu.sh 32 4096 4 2>&1 | tail -2
