"""MMLU 5-shot scored like lm-eval, without lm-eval's full-vocabulary prompt logprobs.

lm-eval asks vLLM for prompt_logprobs of context+continuation for each of the 4 choices,
which makes vLLM compute log_softmax over the 152k vocabulary at every prompt position:
56k requests, about 54 minutes per model on an H100. Every MMLU continuation (" A".." D")
is a single token, so its loglikelihood is just the next-token logprob at the end of the
context. We build the exact lm-eval contexts (its task objects, its _encode_pair
tokenization), then ask vLLM for the logprobs of those 4 token ids at one position
(SamplingParams.logprob_token_ids). Raw logprobs, so acc is lm-eval's acc.
"""
from collections import defaultdict


def _leaves(d):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _leaves(v)
        else:
            yield k, v


def _encode_pair(tok, context, continuation):
    """lm-eval TemplateLM._encode_pair (trailing spaces move to the continuation)."""
    n = len(context) - len(context.rstrip())
    if n > 0:
        continuation = context[-n:] + continuation
        context = context[:-n]
    whole = tok(context + continuation, add_special_tokens=False).input_ids
    ctx = tok(context, add_special_tokens=False).input_ids
    return ctx, whole[len(ctx):], whole[: len(ctx)] == ctx


def build(tok, limit=None, num_fewshot=5):
    from lm_eval.tasks import TaskManager, get_task_dict

    td = get_task_dict(["mmlu"], TaskManager())
    items = []
    for name, task in _leaves(td):
        name = getattr(name, "group_name", name) if not isinstance(name, str) else name
        task.set_config(key="num_fewshot", value=num_fewshot)
        task.set_fewshot_seed(seed=1234)
        task.build_all_requests(limit=limit, rank=0, world_size=1)
        by_doc = defaultdict(list)
        for inst in task.instances:
            by_doc[inst.doc_id].append(inst)
        for doc_id, insts in sorted(by_doc.items()):
            insts.sort(key=lambda i: i.idx)
            ctx = insts[0].args[0]
            encs = [_encode_pair(tok, ctx, i.args[1]) for i in insts]
            ctx_ids = encs[0][0]
            ids = []
            for c, cont, ok in encs:
                assert ok and c == ctx_ids and len(cont) == 1, (name, doc_id, cont)
                ids.append(cont[0])
            gold = task.doc_to_target(insts[0].doc)
            items.append({"task": str(task.config.task), "doc_id": doc_id, "ctx": ctx_ids,
                          "choices": ids, "gold": int(gold)})
    return items


def run(llm, tok, limit=None, num_fewshot=5, max_len=4096):
    from vllm import SamplingParams, TokensPrompt

    items = build(tok, limit, num_fewshot)
    prompts, sps = [], []
    for it in items:
        ctx = it["ctx"][-(max_len - 1):]
        prompts.append(TokensPrompt(prompt_token_ids=ctx))
        sps.append(SamplingParams(max_tokens=1, temperature=0, logprob_token_ids=it["choices"]))
    outs = llm.generate(prompts, sps, use_tqdm=False)
    per_task = defaultdict(list)
    preds = []
    for it, o in zip(items, outs):
        lp = o.outputs[0].logprobs[0]
        scores = [lp[t].logprob for t in it["choices"]]
        pred = max(range(4), key=lambda i: scores[i])
        per_task[it["task"]].append(pred == it["gold"])
        preds.append([it["task"], it["doc_id"], pred, it["gold"]])
    n = sum(len(v) for v in per_task.values())
    acc = sum(sum(v) for v in per_task.values()) / n
    return {"acc": acc, "n": n, "per_task": {k: sum(v) / len(v) for k, v in sorted(per_task.items())},
            "preds": preds}
