#!/bin/bash
# PD disaggregation with a real KV transfer: prefill instance on GPU 0, decode instance on GPU 1,
# KV pages over NCCL (kvq/pd_nccl.py); bf16 vs static INT8 KV; plus the colocated (PD mixed) run of
# the same requests on one GPU. Usage: ext_pd_nccl.sh [workload n max_tokens] (default gsm8k 500 1024).
set -x
W=${1:-gsm8k}; N=${2:-500}; MT=${3:-1024}
S=/cache/scales/qwen2.5-7b/math_per_channel_max_smooth.safetensors
INT8_ENV="--env KVQ_SCALES=$S --env KVQ_CFG=B_channel_smooth --env KVQ_KERNEL=cuda"
INT8_LLM='{"kv_cache_dtype":"int8_static","attention_config":{"backend":"CUSTOM"}}'
nvidia-smi topo -m
nvidia-smi nvlink -s | head -20
if [ "$W" = gsm8k ]; then
  NCCL_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1 python3 scripts/pd_nccl.py --role bw --rank 0 --port 29600 &
  NCCL_DEBUG=INFO CUDA_VISIBLE_DEVICES=1,0 python3 scripts/pd_nccl.py --role bw --rank 1 --port 29600
  wait
fi
port=29611
for kv in bf16 int8; do
  if [ $kv = int8 ]; then E="$INT8_ENV"; L="$INT8_LLM"; else E=""; L='{}'; fi
  rm -rf /tmp/pd_sync
  NCCL_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1 python3 scripts/pd_nccl.py --role producer --label $kv --workload $W \
    --n $N --max-tokens $MT --port $port $E --llm "$L" > /tmp/out/producer_${kv}_${W/:/}.log 2>&1 &
  P=$!
  CUDA_VISIBLE_DEVICES=1,0 python3 scripts/pd_nccl.py --role consumer --label $kv --workload $W --n $N \
    --max-tokens $MT --port $port $E --llm "$L"
  echo "consumer exit=$?"
  wait $P; echo "producer exit=$?"
  tail -5 /tmp/out/producer_${kv}_${W/:/}.log
  grep -m3 "via P2P\|via SHM\|NET/\|Channel 00" /tmp/out/producer_${kv}_${W/:/}.log
  port=$((port + 1))
  CUDA_VISIBLE_DEVICES=0 python3 scripts/pd_nccl.py --role colocated --label $kv --workload $W --n $N \
    --max-tokens $MT $E --llm "$L"
done
