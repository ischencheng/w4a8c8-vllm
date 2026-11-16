#!/bin/bash
# MLA (DeepSeek-V2-Lite-Chat) distributed calibration, 2 x A100: every rank records its own latent cache,
# scales.merge_mla_ranks combines. Text calibration (prefill only, the same tokens under every layout)
# checks the merge; math calibration (answers decoded under the layout) shows the data drift.
set -x
D=/cache/mla/dsv2-lite
ls -la $D
# keep the scales of the first (single-GPU, pre-refactor) run for the comparison below
for f in scales scales_smooth; do [ -f $D/${f}_orig.safetensors ] || cp $D/$f.safetensors $D/${f}_orig.safetensors; done
python3 scripts/mla_capture.py --calib math                    # new code, same run as results/12-mla
python3 scripts/compare_scales.py $D/scales_orig.safetensors $D/scales.safetensors math_refactor
python3 scripts/compare_scales.py $D/scales_smooth_orig.safetensors $D/scales_smooth.safetensors math_refactor_smooth
python3 scripts/mla_capture.py --calib text
python3 scripts/mla_capture.py --calib text --tp 2
python3 scripts/mla_capture.py --calib text --pp 2
python3 scripts/mla_capture.py --calib text --dp 2 --ep
python3 scripts/mla_capture.py --calib math --tp 2
for v in text_tp2 text_pp2 text_dp2_ep; do
  python3 scripts/compare_scales.py $D/scales_text.safetensors $D/scales_$v.safetensors $v
  python3 scripts/compare_scales.py $D/scales_text_smooth.safetensors $D/scales_${v}_smooth.safetensors ${v}_smooth
done
python3 scripts/compare_scales.py $D/scales.safetensors $D/scales_math_tp2.safetensors math_tp2
python3 scripts/compare_scales.py $D/scales_smooth.safetensors $D/scales_math_tp2_smooth.safetensors math_tp2_smooth
python3 scripts/compare_scales.py $D/scales_text.safetensors $D/scales.safetensors text_vs_math
