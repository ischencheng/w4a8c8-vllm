# Step 4 performance on A100: BF16, C8 only, W4A8 only, W4A8C8 (QDA recipe, per-channel W4, Humming).
# Pure-decode TPOT at a grid of (context, batch) and the capacity-bound throughput of project 4
# (512 requests of 6144 + 1024 tokens), plus a short-prompt throughput (500 x 1024 + 256).
set -x
export KVQ_THINKING=0 KVQ_KERNEL=cuda KVQ_CFG=B_channel_qgroup32
W=/wq/ckpt/qda_w4pc_w4a8
H='"linear_backend": "humming"'
C8='"kv_cache_dtype": "int8_static", "attention_config": {"backend": "CUSTOM"}'
BF=/cache/scales/qwen3-8b/math_per_channel_rope_pair.safetensors
OWN=/cache/scales/qwen3-8b-qda-w4a8/math_per_channel_rope_pair.safetensors
PTS="1024:1,16,64;4096:1,16,64,128;16384:16,32"
run() {  # label model scales llm-json
  local label=$1 model=$2 sc=$3 llm=$4
  KVQ_SCALES=$sc python3 scripts/bench_e2e.py --model $model --label ${label} --pure --points "$PTS" --llm "$llm"
  KVQ_SCALES=$sc python3 scripts/bench_e2e.py --model $model --label ${label}_cap --points "1024:1" --throughput 512 --llm "$llm"
  KVQ_SCALES=$sc python3 scripts/bench_e2e.py --model $model --label ${label}_short --points "1024:1" --throughput 500 --tp-ctx 1024 --tp-out 256 --llm "$llm"
}
K='"kernel_config": {"linear_backend_per_quant": {"mixed_precision": "humming"}}'
D=/wq/ckpt/qda_w4pc_down8_w4a8
for arm in ${ARMS:-bf16 c8 w4a8 w4a8c8}; do
  case $arm in
    bf16) run bf16 Qwen/Qwen3-8B $BF '{}' ;;
    c8) run c8 Qwen/Qwen3-8B $BF "{$C8}" ;;
    w4a8) run w4a8 $W $OWN "{$H}" ;;
    w4a8c8) run w4a8c8 $W $OWN "{$H, $C8}" ;;
    down8_w4a8) run down8_w4a8 $D $OWN "{$K}" ;;           # fallback tier: down_proj INT8 W8A8 on CUTLASS
    down8_w4a8c8) run down8_w4a8c8 $D $OWN "{$K, $C8}" ;;
  esac
done
