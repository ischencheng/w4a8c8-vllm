"""Draw the README figures from the raw results, as light and dark SVGs (no third-party packages).

    python3 scripts/readme_figures.py      # writes docs/assets/*.svg

- q30-w4a8c8-{light,dark}.svg: Qwen3-30B-A3B on one A100-80GB, BF16 against whole-model W4A8C8 (plain GPTQ
  channelwise weights, the configuration the speed runs used; the README caption gives the protocol). Weights from vLLM's "Model loading took" line, KV
  capacity and per-batch TPOT / prefill from results/44-v033-speed4, each the mean of the two interleaved rounds.
- q30-k-error-{light,dark}.svg: relative error of K after the INT8 round trip, by position, on a 32k-token wikitext
  document (results/57-q30-kvstudy/long_kv_wikitext.json, mean over the captured layers), for per-channel max
  scales, per-channel max with smooth-K and RoPE-pair scales, all calibrated on short gsm8k text.

Colors are the dataviz reference palette's first three categorical slots, checked with its validator on GitHub's
light (#ffffff) and dark (#0d1117) page colors. The backgrounds are transparent so the page color shows through.
"""
import json
import re
from pathlib import Path

R = Path("results")
OUT = Path("docs/assets")
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
THEMES = {
    "light": {"text": "#0b0b0b", "text2": "#52514e", "muted": "#6b6a65", "grid": "#e1e0d9", "axis": "#c3c2b7",
              "s1": "#2a78d6", "s2": "#eb6834", "s3": "#1baf7a", "page": "#ffffff"},
    "dark": {"text": "#f0efec", "text2": "#c3c2b7", "muted": "#9a9890", "grid": "#2c2c2a", "axis": "#4a4a46",
             "s1": "#3987e5", "s2": "#d95926", "s3": "#199e70", "page": "#0d1117"},
}


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=12, fill="text", weight=400, anchor="start"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{{{fill}}}" '
            f'text-anchor="{anchor}">{esc(s)}</text>')


def bar(x, y_base, w, h, fill):
    """Bar anchored at the baseline with 4px rounded top corners."""
    r = min(4.0, w / 2, h)
    top = y_base - h
    return (f'<path d="M{x:.1f},{y_base:.1f} V{top + r:.1f} Q{x:.1f},{top:.1f} {x + r:.1f},{top:.1f} '
            f'H{x + w - r:.1f} Q{x + w:.1f},{top:.1f} {x + w:.1f},{top + r:.1f} V{y_base:.1f} Z" fill="{{{fill}}}"/>')


def svg(width, height, body, title, theme):
    t = THEMES[theme]
    s = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
         f'font-family="{FONT}" role="img" aria-label="{esc(title)}"><title>{esc(title)}</title>' + "".join(body)
         + "</svg>\n")
    return re.sub(r"\{(\w+)\}", lambda m: t[m.group(1)], s)


def legend(x, y, items):
    out, cx = [], x
    for name, fill in items:
        out.append(f'<rect x="{cx:.1f}" y="{y - 9:.1f}" width="10" height="10" rx="2" fill="{{{fill}}}"/>')
        out.append(text(cx + 15, y, name, 12, "text2"))
        cx += 15 + 7.2 * len(name) + 18
    return out


# ---------------------------------------------------------------- figure 1: 30B W4A8C8 against BF16
def speed_data():
    def runs(arm):
        return [json.loads((R / f"44-v033-speed4/e2e_{arm}_r{r}.json").read_text()) for r in (1, 2)]

    def weights(arm):
        m = re.search(r"Model loading took ([0-9.]+) GiB", (R / f"44-v033-speed4/bench_{arm}_r1.log").read_text())
        return float(m.group(1))

    out = {}
    for name, arm in (("bf16", "bf16"), ("w4a8c8", "w4ch_a8_c8")):
        rs = runs(arm)
        by = lambda key, b: sum(t[key] for r in rs for t in r["tpot"] if t["batch"] == b) / len(rs)  # noqa: E731
        out[name] = {"weights": weights(arm), "kv": sum(r["kv_capacity_tokens"] for r in rs) / len(rs),
                     "tpot": [by("tpot_ms", b) for b in (1, 16, 64)], "prefill": [by("prefill_s", b) for b in (64, 256)]}
    return out


def pct(a, b):
    return f"{100 * (b - a) / a:+.0f}%".replace("-", "−")


def fig_w4a8c8(theme):
    d = speed_data()
    b, q = d["bf16"], d["w4a8c8"]
    W, H, base, top = 880, 300, 268, 112
    body = [text(24, 30, "Qwen3-30B-A3B on one A100-80GB, vLLM 0.33", 16, "text", 600),
            text(24, 50, "BF16 against whole-model W4A8C8: INT4 weights, INT8 activations, INT8 KV cache", 12, "text2")]
    body += legend(W - 190, 31, [("BF16", "s2"), ("W4A8C8", "s1")])
    panels = [
        ("Weights", "GiB, " + pct(b["weights"], q["weights"]), [""], [b["weights"]], [q["weights"]],
         lambda v: f"{v:.2f}", 130),
        ("KV cache capacity", f"tokens, {q['kv'] / b['kv']:.2f}x", [""], [b["kv"] / 1e3], [q["kv"] / 1e3],
         lambda v: f"{v:,.0f}k", 130),
        ("Decode step (TPOT)", "ms, " + " / ".join(pct(x, y) for x, y in zip(b["tpot"], q["tpot"])),
         ["batch 1", "batch 16", "batch 64"], b["tpot"], q["tpot"], lambda v: f"{v:.2f}", 270),
        ("Prefill", "s, " + " / ".join(pct(x, y) for x, y in zip(b["prefill"], q["prefill"])),
         ["64 prompts", "256 prompts"], b["prefill"], q["prefill"], lambda v: f"{v:.2f}", 190),
    ]
    x0 = 24
    for title, sub, cats, vb, vq, fmt, pw in panels:
        body.append(text(x0, 84, title, 13, "text", 600))
        body.append(text(x0, 101, sub, 12, "muted"))
        vmax = max(vb + vq) * 1.18
        scale = (base - top) / vmax
        bw = 36 if len(cats) > 1 else 44
        group = 2 * bw + 2
        step = pw / len(cats)
        for i, cat in enumerate(cats):
            gx = x0 + i * step + (step - group) / 2
            for j, (v, fill) in enumerate(((vb[i], "s2"), (vq[i], "s1"))):
                bx = gx + j * (bw + 2)
                h = v * scale
                body.append(bar(bx, base, bw, h, fill))
                body.append(text(bx + bw / 2, base - h - 6, fmt(v), 11, "text2", 400, "middle"))
            label = cat or ""
            if not cat:  # single-category panels name the two bars instead
                body.append(text(gx + bw / 2, base + 18, "BF16", 11, "muted", 400, "middle"))
                body.append(text(gx + bw + 2 + bw / 2, base + 18, "W4A8C8", 11, "muted", 400, "middle"))
            else:
                body.append(text(gx + group / 2, base + 18, label, 11, "muted", 400, "middle"))
        body.append(f'<line x1="{x0:.1f}" y1="{base}" x2="{x0 + pw:.1f}" y2="{base}" stroke="{{axis}}" stroke-width="1"/>')
        x0 += pw + 32
    return svg(W, H, body, "Qwen3-30B-A3B, BF16 against W4A8C8 on one A100-80GB", theme), d


# ---------------------------------------------------------------- figure 2: K error by position
def fig_k_error(theme):
    d = json.loads((R / "57-q30-kvstudy/long_kv_wikitext.json").read_text())["variants"]
    series = [("per-channel max + smooth-K", "max_smooth", "s3"), ("per-channel max", "max", "s2"),
              ("RoPE-pair (default)", "rope_pair", "s1")]
    buckets = [b["bucket"] for b in d["max"]["k"]]
    names = []
    for bk in buckets:
        lo, hi = (int(v) for v in bk.split("-"))
        f = lambda v: f"{v // 1024}k" if v >= 1024 else str(v)  # noqa: E731
        names.append(f"{f(lo)}–{f(hi)}")
    W, H, left, right, top, base = 880, 372, 64, 610, 96, 300
    body = [text(24, 30, "K error by position: why the K scales are shared within each RoPE pair", 16, "text", 600),
            text(24, 50, "Qwen3-30B-A3B, one 32k-token wikitext document; static scales calibrated on short gsm8k "
                 "text; INT8 round-trip error of K, mean over layers", 12, "text2")]
    body += legend(24, 74, [(n, c) for n, _, c in series])
    ymax = 35.0
    sy = (base - top) / ymax
    for g in (0, 10, 20, 30):
        y = base - g * sy
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" '
                    f'stroke="{{{"axis" if g == 0 else "grid"}}}" stroke-width="1"/>')
        body.append(text(left - 8, y + 4, f"{g}%", 11, "muted", 400, "end"))
    sx = (right - left) / (len(buckets) - 1)
    for i, n in enumerate(names):
        body.append(text(left + i * sx, base + 20, n, 11, "muted", 400, "middle"))
    body.append(text((left + right) / 2, base + 40, "token position", 11, "muted", 400, "middle"))
    values = {}
    for name, key, fill in series:
        ys = [100 * b["rel_err_mean"] for b in d[key]["k"]]
        values[key] = ys
        pts = " ".join(f"{left + i * sx:.1f},{base - v * sy:.1f}" for i, v in enumerate(ys))
        body.append(f'<polyline points="{pts}" fill="none" stroke="{{{fill}}}" stroke-width="2" '
                    f'stroke-linejoin="round" stroke-linecap="round"/>')
        for i, v in enumerate(ys):
            body.append(f'<circle cx="{left + i * sx:.1f}" cy="{base - v * sy:.1f}" r="4" fill="{{{fill}}}" '
                        f'stroke="{{page}}" stroke-width="2"/>')
        end_y = base - ys[-1] * sy
        body.append(text(right + 12, end_y + 4, f"{ys[-1]:.2f}%  {name}", 12, "text2"))
    body.append(text(24, 364, "results/57-q30-kvstudy/long_kv_wikitext.json; the same at 24k–32k on an R1 "
                     "reasoning chain: 25.44% against 0.91%.", 11, "muted"))
    return svg(W, H, body, "K INT8 error by token position for three static scale variants", theme), values


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        s, d = fig_w4a8c8(theme)
        (OUT / f"q30-w4a8c8-{theme}.svg").write_text(s)
        s, v = fig_k_error(theme)
        (OUT / f"q30-k-error-{theme}.svg").write_text(s)
    print(json.dumps({"speed": d, "k_error": v}, indent=1))


if __name__ == "__main__":
    main()
