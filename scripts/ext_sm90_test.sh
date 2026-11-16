#!/bin/bash
# Hopper kernel tests on H100: the SM90 tests, then the existing CUDA kernel and CUDA graph tests
# (which dispatch to the SM90 kernel on capability 9.0). Usage: bash scripts/ext_sm90_test.sh [pytest args]
cd tests
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"
python -m pytest -q -x test_sm90.py "$@" 2>&1 | tail -40
python -m pytest -q test_cuda_kernels.py test_cudagraph.py -k "not real_dumps" 2>&1 | tail -15
cp -f metrics*.jsonl $OUT/ 2>/dev/null; ls $OUT
