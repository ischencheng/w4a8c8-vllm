#!/bin/bash
# One GPU, the same text prompts with a 4096-token step budget instead of 8192: different batches and
# chunk boundaries, no change of layout. Sizes the scale differences that batching alone causes.
set -x
D=/cache/mla/dsv2-lite
python3 scripts/mla_capture.py --calib text --max-num-batched-tokens 4096
python3 scripts/compare_scales.py $D/scales_text.safetensors $D/scales_text_mnbt4096.safetensors text_mnbt4096
python3 scripts/compare_scales.py $D/scales_text_smooth.safetensors $D/scales_text_mnbt4096_smooth.safetensors text_mnbt4096_smooth
