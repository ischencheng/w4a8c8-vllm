#!/bin/bash
# H100: tests, kernel bench (CUDA graphs), then pure-decode TPOT (scripts/ext_sm90_e2e.sh).
nvidia-smi --query-gpu=name --format=csv,noheader
cd tests && python -m pytest -q -x test_sm90.py 2>&1 | tail -2
python -m pytest -q test_cuda_kernels.py test_cudagraph.py -k "not real_dumps" 2>&1 | tail -2 && cd ..
cd scripts && python bench_sm90.py --cfgs ${CFGS:-0,100,200} --min-ch ${MINCH:-4} 2>&1 | grep -v Warning && cd ..
CFG=100 MINCH=4 bash scripts/ext_sm90_e2e.sh 2>&1 | grep -E "^\+ python|tpot|TPOT|Error|error" | grep -v Warning | tail -40
ls $OUT
