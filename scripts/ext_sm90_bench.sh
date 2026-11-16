#!/bin/bash
# H100: SM90 tests (quick), kernel microbenchmark (variants x split threshold), ncu at two decode points.
# CFGS / MINCH override the variant and threshold lists.
cd tests && python -m pytest -q -x test_sm90.py 2>&1 | tail -3 && cd ..
cd scripts
python bench_sm90.py --cfgs ${CFGS:-0,3,10,20,1,2} --min-ch ${MINCH:-8,16} 2>&1 | grep -v Warning
cd ..
bash scripts/ext_sm90_ncu.sh 128 32768 8 2>&1 | tail -2
bash scripts/ext_sm90_ncu.sh 32 4096 16 2>&1 | tail -2
