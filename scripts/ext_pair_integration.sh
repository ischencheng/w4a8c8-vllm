#!/bin/bash
# RoPE-pair scales in the project: tests, the config-derived layout against vLLM's RotaryEmbedding for
# seven models, the integrated variant against the file eval_long_kv.py wrote, and a fresh calibration.
set -x
python3 -m pytest tests/test_rope_pair.py tests/test_scales_merge.py -q -p no:cacheprovider
python3 scripts/check_rope_layout.py
python3 scripts/check_pair_repro.py --tag r1-distill-qwen-7b --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
python3 scripts/calibrate.py --model Qwen/Qwen2.5-7B-Instruct --tag qwen2.5-7b-recal --calib math
python3 scripts/check_pair_repro.py --tag qwen2.5-7b --model Qwen/Qwen2.5-7B-Instruct --other-tag qwen2.5-7b-recal
