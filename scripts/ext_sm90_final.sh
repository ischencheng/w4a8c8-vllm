#!/bin/bash
# H100: variant 4 / carveout tests, small-batch sweep (dispatch threshold), carveout A/B at the main points,
# ncu at 1 x 1k (fixed per-CTA cost) and 128 x 32k.
nvidia-smi --query-gpu=name --format=csv,noheader
cd tests && python -m pytest -q -x test_sm90.py -k "4 or 100" 2>&1 | tail -2 && cd ..
cd scripts
SMALL_BATCH=1 python bench_sm90.py --cfgs 100,1100,104 --min-ch 4 --tag _small 2>&1 | grep -v Warning
python bench_sm90.py --cfgs 100,1100,104 --min-ch 4 --tag _ab 2>&1 | grep -v Warning
cd ..
CFGS=100,1100,104 bash scripts/ext_sm90_ncu.sh 1 1024 4 2>&1 | tail -1
CFGS=100,1100,104 bash scripts/ext_sm90_ncu.sh 128 32768 4 2>&1 | tail -1
