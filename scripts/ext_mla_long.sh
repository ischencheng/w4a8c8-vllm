#!/bin/bash
# MLA at long context (DeepSeek-V2-Lite-Chat, one A100): the single-GPU GSM8K scales (answers up to ~1.2k
# tokens) against a 16k-token wikitext sequence. Per-position quantization error of kv_c and k_pe, then
# teacher-forced NLL per position bucket with the cache fake-quantized.
set -x
D=/cache/mla/dsv2-lite
T="timeout -k 30 1500"
python3 -c "
from safetensors.torch import load_file, save_file
from kvq import mla
for f in ('scales', 'scales_smooth'):
    save_file(mla.with_rope_pair_scales(load_file('$D/%s.safetensors' % f)), '$D/%s_kpe_pair.safetensors' % f)
"
$T python3 scripts/mla_long.py capture
fq() { echo "--env KVQ_MLA=fakequant --env KVQ_MLA_SCALES=$D/$1.safetensors --env KVQ_MLA_ROPE=$2"; }
$T python3 scripts/mla_long.py nll --label bf16
$T python3 scripts/mla_long.py nll --label c_plain $(fq scales 0)
$T python3 scripts/mla_long.py nll --label c_smooth $(fq scales_smooth 0)
$T python3 scripts/mla_long.py nll --label all_kpe_per_channel $(fq scales 1)
$T python3 scripts/mla_long.py nll --label all_kpe_pair $(fq scales_kpe_pair 1)
