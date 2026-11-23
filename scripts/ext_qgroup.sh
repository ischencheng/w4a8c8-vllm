#!/bin/bash
# q quantized per 32-channel group instead of per (token, head) (KVQ_CFG=B_channel_qgroup32, q_group=32 in the
# kernels): where the default configuration's NLL delta goes (docs/ext/qgroup.md).
#   bash scripts/ext_qgroup.sh <suite> [args]
#   ref <cfg...>  teacher-forced NLL (GSM8K / AIME24 refs) on the PyTorch implementation B with every row on
#                 the INT8 arithmetic (KVQ_KERNEL=torch, KVQ_TORCH_SHORT_Q), RoPE-pair scales, one run per
#                 KVQ_CFG name (B_channel = one q scale per row, B_channel_qgroup<n> = one per n channels);
#                 "fa2" in the list runs the bf16 baseline
#   test <paths>  ptxas registers / spills of the kernels, then pytest on <paths> (Hopper kernel on sm_90)
#   nll           CUDA kernels, Qwen2.5-7B: short teacher-forced NLL, bf16 / pair / pair + q groups (default
#                 routing: answers go through the prefill kernel), and pair + q groups with every row on the
#                 decode kernel (KVQ_SHORT_Q=1000000)
#   long          the 32k-token teacher-forced NLL of pair + q groups, against bf16 and pair (from
#                 /cache/refs/long-nll when there, else computed here and saved there)
#   acc           pair + q groups: GSM8K 1319 (CUDA graphs), HumanEval, MMLU, GPQA x 8
#   r1            pair + q groups: DeepSeek-R1-Distill-Qwen-7B AIME24 / AIME25 x 8 (seeds 0..7)
#   bench         A100: decode kernel A/B (q_group 0 / 32), prefill kernel (i8 / i8g / FA2), end to end:
#                 pure-decode TPOT 4k x 128 (3 interleaved rounds), prefill points, capacity-bound throughput
#   bench90       H100: the Hopper and sm_80 decode kernels with and without q groups, then the TPOT rounds
set -x
SUITE=$1
shift
source scripts/kvq_env.sh                 # S, CFG, OURS, INT8: the default (pair scales, q groups)
PAIR="$OURS --env KVQ_CFG=B_channel"           # one q scale per row (later --env wins)
G32="$OURS --env KVQ_CFG=B_channel_qgroup32"
R=/cache/refs/qwen2.5-7b
REFS="$R/eval_fa2_gsm8k.jsonl $R/eval_fa2_aime24.jsonl"

if [ "$SUITE" = ref ]; then
  for c in "$@"; do
    if [ "$c" = fa2 ]; then
      python3 scripts/eval_nll.py --refs $REFS --label fa2
      continue
    fi
    python3 scripts/eval_nll.py --refs $REFS --label torch_$c --env KVQ_SCALES=$S --env KVQ_KERNEL=torch \
      --env KVQ_CFG=$c --env KVQ_TORCH_SHORT_Q=1000000 --llm "{$INT8,\"enforce_eager\":true}"
  done
fi

if [ "$SUITE" = test ]; then
  SRCS="kvq/cuda/int8_kv.cu kvq/cuda/int8_prefill.cu"
  python3 -c "import torch,sys; sys.exit(torch.cuda.get_device_capability() != (9, 0))" && SRCS="$SRCS kvq/cuda/int8_sm90.cu"
  for f in $SRCS; do
    KVQ_CUDA_SRC=$f python3 scripts/bench_tune_ptxas.py > $OUT/ptxas_$(basename $f .cu).txt 2>&1
  done
  python3 -m pytest -q -p no:cacheprovider "$@" 2>&1 | tail -40
fi

if [ "$SUITE" = nll ]; then
  python3 scripts/eval_nll.py --refs $REFS --label fa2
  python3 scripts/eval_nll.py --refs $REFS --label pair $PAIR --llm "{$INT8}"
  python3 scripts/eval_nll.py --refs $REFS --label pair_g32 $G32 --llm "{$INT8}"
  python3 scripts/eval_nll.py --refs $REFS --label pair_g32_allshort $G32 --env KVQ_SHORT_Q=1000000 \
    --llm "{$INT8,\"enforce_eager\":true}"
fi

if [ "$SUITE" = long ]; then
  L=/cache/refs/long-nll
  mkdir -p $L
  cp $L/long_nll_bf16.pt $L/long_nll_pair.pt $OUT/ 2>/dev/null
  [ -f $OUT/long_nll_bf16.pt ] || python3 scripts/eval_long_nll.py --label bf16
  [ -f $OUT/long_nll_pair.pt ] || python3 scripts/eval_long_nll.py --label pair $PAIR --llm "{$INT8}"
  python3 scripts/eval_long_nll.py --label pair_g32 $G32 --llm "{$INT8}"
  python3 scripts/eval_long_nll.py --compare bf16 pair pair_g32
  cp $OUT/long_nll_bf16.pt $OUT/long_nll_pair.pt $OUT/long_nll_pair_g32.pt $L/
fi

if [ "$SUITE" = acc ]; then
  python3 scripts/run_eval.py --label qwen_pair_g32 --task gsm8k --max-tokens 1024 $G32 --llm "{$INT8}"
  python3 scripts/compare_runs.py $R/eval_fa2_gsm8k.jsonl $OUT/eval_qwen_pair_g32_gsm8k.jsonl > $OUT/compare_fa2_qwen_pair_g32_gsm8k.json
  python3 scripts/run_eval.py --label qwen_pair_g32 --task humaneval --max-tokens 1024 $G32 --llm "{$INT8}"
  python3 scripts/run_eval.py --label qwen_pair_g32 --task mmlu --max-tokens 1024 $G32 --llm "{$INT8}"
  python3 scripts/run_eval.py --label qwen_pair_g32_k8 --task gpqa --max-tokens 2048 --temperature 0.6 --samples 8 \
    $G32 --llm "{$INT8}"
fi

if [ "$SUITE" = r1 ]; then
  M=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
  P=$(KVQ_TAG=r1-distill-qwen-7b bash -c 'source scripts/kvq_env.sh; echo $OURS')
  for task in aime24 aime25; do
    python3 scripts/run_eval.py --model $M --label r1_pair_g32 --task $task --temperature 0.6 --samples 8 \
      --max-tokens 32768 --max-model-len 34816 $P --env KVQ_CFG=B_channel_qgroup32 --llm "{$INT8}"
  done
fi

#   noise         GSM8K greedy flip noise of bf16 itself: FA2 with the prompts shuffled (--order-seed 1) vs the refs
if [ "$SUITE" = noise ]; then
  python3 scripts/run_eval.py --label fa2_order1 --task gsm8k --max-tokens 1024 --order-seed 1
  python3 scripts/compare_runs.py $R/eval_fa2_gsm8k.jsonl $OUT/eval_fa2_order1_gsm8k.jsonl > $OUT/compare_fa2_fa2_order1_gsm8k.json
fi

tpot_rounds() {
  for r in 1 2 3; do
    python3 scripts/bench_e2e.py --label fa2_bf16_r$r --pure --repeat 1 --points "4096:128"
    python3 scripts/bench_e2e.py --label pair_r$r --pure --repeat 1 --points "4096:128" $PAIR --llm "{$INT8}"
    python3 scripts/bench_e2e.py --label pair_g32_r$r --pure --repeat 1 --points "4096:128" $G32 --llm "{$INT8}"
  done
}

if [ "$SUITE" = bench ]; then
  (cd scripts && KVQ_AB_G32=1 KVQ_AB_ROUNDS=5 python3 bench_tune_ab.py 2>&1 | grep -v Warning | tee $OUT/decode_ab.jsonl)
  python3 scripts/bench_prefill.py --label qg --methods i8_nw8_mt2,i8g_nw8_mt2,fa2_bf16 \
    --points "4096:4096,16384:16384,32768:32768,8192:16384,2048:2048x8"
  tpot_rounds
  PTS="4096:64,128;16384:16,32"
  python3 scripts/bench_e2e.py --label pair_prefill --points "$PTS" --out-len 16 $PAIR --llm "{$INT8}"
  python3 scripts/bench_e2e.py --label pair_g32_prefill --points "$PTS" --out-len 16 $G32 --llm "{$INT8}"
  python3 scripts/bench_e2e.py --label pair_tput --throughput 512 $PAIR --llm "{$INT8,\"max_num_seqs\":512}"
  python3 scripts/bench_e2e.py --label pair_g32_tput --throughput 512 $G32 --llm "{$INT8,\"max_num_seqs\":512}"
fi

#   prefill       A100: prefill kernel ptxas + tests, then kernel times of i8 / i8g (this file) / i8g of the exact
#                 two-op version (scripts/_prev_kernel/int8_prefill_qg_exact.cu) / FA2 bf16 in one process
if [ "$SUITE" = prefill ]; then
  KVQ_CUDA_SRC=kvq/cuda/int8_prefill.cu python3 scripts/bench_tune_ptxas.py > $OUT/ptxas_int8_prefill.txt 2>&1
  python3 -m pytest -q -p no:cacheprovider tests/test_prefill_kernel.py tests/test_cuda_kernels.py -k "prefill or mixed" 2>&1 | tail -5
  KVQ_PREFILL_ALT_SRC=/root/repo/scripts/_prev_kernel/int8_prefill_qg_exact.cu python3 scripts/bench_prefill.py --label abel \
    --methods i8_nw8_mt2,i8g_nw8_mt2,alt0-i8g_nw8_mt2,f16_nw8_mt2,fa2_bf16 \
    --points "1024:1024,4096:4096,16384:16384,32768:32768,8192:16384,2048:2048x8"
fi

#   e2e           A100, one container: prefill points and capacity-bound throughput for FA2 bf16, pair (one q scale
#                 per row) and pair + q groups
if [ "$SUITE" = e2e ]; then
  PTS="4096:64,128;16384:16,32"
  python3 scripts/bench_e2e.py --label fa2_bf16 --points "$PTS" --out-len 16
  python3 scripts/bench_e2e.py --label pair_prefill --points "$PTS" --out-len 16 $PAIR --llm "{$INT8}"
  python3 scripts/bench_e2e.py --label pair_g32_prefill --points "$PTS" --out-len 16 $G32 --llm "{$INT8}"
  python3 scripts/bench_e2e.py --label fa2_bf16_tput --throughput 512 --llm '{"max_num_seqs":512}'
  python3 scripts/bench_e2e.py --label pair_tput --throughput 512 $PAIR --llm "{$INT8,\"max_num_seqs\":512}"
  python3 scripts/bench_e2e.py --label pair_g32_tput --throughput 512 $G32 --llm "{$INT8,\"max_num_seqs\":512}"
fi

if [ "$SUITE" = bench90 ]; then
  (cd scripts && KVQ_BENCH_QG=1 python3 bench_sm90.py --cfgs 100 --min-ch 4 --tag _qg 2>&1 | grep -v Warning)
  (cd scripts && SMALL_BATCH=1 KVQ_BENCH_QG=1 python3 bench_sm90.py --cfgs 100 --min-ch 4 --tag _qg_small 2>&1 | grep -v Warning)
  tpot_rounds
fi
