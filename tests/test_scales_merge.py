"""Extension 3.5(a), distributed calibration: every rank records only what it writes into its own KV
cache, and scales.merge_ranks must give back what one process over everything would have recorded.

Simulated ranks (CPU): TP = a slice of the kv heads (or one replicated head when kv heads < TP),
PP = the layers of one stage, DP = a contiguous share of the tokens (other requests).
"""
import itertools

import pytest
import torch

from kvq import capture, scales

H, D, LAYERS = 4, 16, ["model.layers.%d.self_attn.attn" % i for i in range(4)]


@pytest.fixture
def kv():
    g = torch.Generator().manual_seed(0)
    # [tokens, H, D], with a per-channel offset like K's outlier channels
    return {name: (torch.randn(300, H, D, generator=g) * 3 + torch.randn(H, D, generator=g) * 20,
                   torch.randn(300, H, D, generator=g)) for name in LAYERS}


def record(kv, layers, tokens, heads, **ranks):
    """What one rank records: capture's own code on its layers / tokens / kv heads."""
    capture.STATE.update(stats={}, samples={}, dumps={})
    for name in layers:
        k, v = kv[name]
        capture._record(name, k[tokens][:, heads], v[tokens][:, heads])
    return {**capture.snapshot(), **ranks}


def assert_same(merged, full):
    stats, samples = merged
    fs, fsmp = full
    assert stats.keys() == fs.keys()
    for name in fs:
        assert stats[name]["tokens"] == fs[name]["tokens"]
        for k in fs[name]:
            if k == "tokens":
                continue
            if k.endswith("_sum"):  # float64 sums in another order
                torch.testing.assert_close(stats[name][k], fs[name][k], rtol=1e-12, atol=1e-9)
            else:
                assert torch.equal(stats[name][k], fs[name][k]), (name, k)
        for side in "kv":
            assert torch.equal(samples[name][side], fsmp[name][side])


@pytest.fixture(autouse=True)
def keep_all_rows(monkeypatch):
    monkeypatch.setattr(capture, "MAX_SAMPLE_TOKENS", 10 ** 9)  # no random subsampling: rows comparable


def full_record(kv):
    r = record(kv, LAYERS, slice(None), slice(None))
    return r["stats"], r["samples"]


@pytest.mark.parametrize("tp,pp,dp", [(1, 1, 1), (2, 1, 1), (8, 1, 1), (1, 2, 1), (1, 1, 2), (2, 2, 2),
                                      (8, 2, 3)])
def test_merge_equals_one_pass(kv, tp, pp, dp):
    n = next(iter(kv.values()))[0].shape[0]
    records = []
    for d, p, t in itertools.product(range(dp), range(pp), range(tp)):
        layers = LAYERS[p * len(LAYERS) // pp:(p + 1) * len(LAYERS) // pp]
        tokens = slice(d * n // dp, (d + 1) * n // dp)
        if tp <= H:
            heads = slice(t * H // tp, (t + 1) * H // tp)
        else:  # vLLM replicates each kv head on tp / H ranks
            h = t * H // tp
            heads = slice(h, h + 1)
        records.append(record(kv, layers, tokens, heads, tp_rank=t, tp_size=tp, pp_rank=p, pp_size=pp,
                              dp_rank=d, dp_size=dp))
    assert_same(scales.merge_ranks(records, H), full_record(kv))


def test_scales_from_merged_stats(kv):
    """The scales (incl. smooth-K's mean) of 2 DP x 2 TP ranks equal the single-process ones."""
    n = next(iter(kv.values()))[0].shape[0]
    records = [record(kv, LAYERS, slice(d * n // 2, (d + 1) * n // 2), slice(t * 2, t * 2 + 2), tp_rank=t, dp_rank=d)
               for d in range(2) for t in range(2)]
    stats, samples = scales.merge_ranks(records, H)
    fs, fsmp = full_record(kv)
    for name in LAYERS:
        a = scales.from_stats(stats[name], samples[name], "per_channel", "max", True)
        b = scales.from_stats(fs[name], fsmp[name], "per_channel", "max", True)
        for k in b:
            torch.testing.assert_close(a[k], b[k], rtol=1e-6, atol=0)


def test_layer_on_two_stages_is_an_error(kv):
    records = [record(kv, LAYERS[:3], slice(None), slice(None), pp_rank=0),
               record(kv, LAYERS[2:], slice(None), slice(None), pp_rank=1)]
    with pytest.raises(AssertionError, match="two pipeline stages"):
        scales.merge_ranks(records, H)


def test_dummy_batch_records_nothing(kv):
    """A DP rank with no requests runs dummy batches under EP; their KV slots are padding, so capture sees
    zero rows and must neither fail nor count them."""
    k, v = kv[LAYERS[0]]
    capture.STATE.update(stats={}, samples={}, dumps={})
    capture._record(LAYERS[0], k[:0], v[:0])
    assert capture.STATE["stats"] == {}
    capture._record(LAYERS[0], k, v)
    capture._record(LAYERS[0], k[:0], v[:0])
    assert capture.STATE["stats"][LAYERS[0]]["tokens"] == k.shape[0]
