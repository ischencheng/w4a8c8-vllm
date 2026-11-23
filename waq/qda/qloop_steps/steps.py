"""GPTQ with each output row's scale chosen inside the solve.

`gptq` fixes every row's scale before the solve, from a search that prices round-to-nearest on the original
weights with the Hessian's diagonal (`clip: hmse`). The solve then rewrites the weights it rounds (error
feedback), so that scale was fitted to a tensor the solve does not round. This step runs the same solve once
per candidate scale, the clip's scale times each of `ratios`, and keeps for every output row the candidate whose
solved row has the lowest calibration error ``e H e^T`` (``e``: the row's weight minus its served weight, ``H``:
the undamped input Hessian). GPTQ solves the rows of a unit independently of each other against one Hessian
factor and one column order, so a row taken from one run is that run's own solution for that row.
"""

from __future__ import annotations

import torch
from pydantic import Field, PrivateAttr

from qda_quant.arch import ModelGraph
from qda_quant.clips import CLIPS
from qda_quant.format import Format
from qda_quant.solve import solve
from qda_quant.solve.units import BoundUnit
from qda_quant.step import Refused
from qda_quant.steps.gptq import GPTQ
from qda_quant.target import KernelPlan


class GPTQRowScale(GPTQ):
    """GPTQ solved once per candidate row scale; each output row keeps its lowest-error candidate.

    Reproducibility: as `gptq` (no gradients, no random numbers).

    Attributes:
        ratios: multipliers on the scale the clip search chose; the first is the incumbent a tie keeps. Every
            ratio costs one more solve of each unit.
    """

    name = "gptq_row_scale"
    ratios: list[float] = Field(default_factory=lambda: [1.0, 0.85, 1.15], min_length=1)
    #: rows that took each ratio so far, per projection name; only the build log's diagnostic line reads it
    _picked: dict[str, list[int]] = PrivateAttr(default_factory=dict)

    def check(self, graph: ModelGraph, fmt: Format, plan: KernelPlan) -> None:
        """Refuse what the row-wise choice does not cover, before calibration starts."""
        super().check(graph, fmt, plan)
        if fmt.group_size != -1 or not fmt.symmetric:
            raise Refused(f"{self.name}: one symmetric scale per output row only (a -sym-pc format), not {fmt.name}")
        if any(r <= 0 for r in self.ratios):
            raise Refused(f"{self.name} ratios={self.ratios}: every ratio must be positive")
        if any(layer.banks for layer in graph.layers):
            raise Refused(f"{self.name}: dense groups only; this model has routed experts")

    def dense_workspace(self, rows: int, cols: int) -> int:
        """`gptq`'s workspace plus a Hessian copy per solve and the kept codes, error and product."""
        return super().dense_workspace(rows, cols) + 4 * (cols * cols + 4 * rows * cols)

    def _solve(
        self, u: BoundUnit, dev: torch.device, experts: slice | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """`gptq`'s solve per candidate scale; per row, the codes and scale of the lowest ``e H e^T``."""
        q = u.quantizer
        w = u.weight(experts).to(dev).float()
        h_raw, n = u.hessian(experts)
        h = solve.prepare_hessian(h_raw.to(dev), n)
        w = self._target(u, w, h, n)
        hd = torch.diagonal(h, dim1=-2, dim2=-1).clone()
        clip = self.clip_for(q.grid.name) or CLIPS[self.clip]
        s0, z = clip.choose(q, w, hd, grid_k=self.grid_k)
        if z is not None or s0.shape[-1] != 1:
            raise ValueError(f"{self.name}: expected one symmetric scale per row, got {tuple(s0.shape)}")
        codes = scale = loss = first = choice = None
        for i, ratio in enumerate(self.ratios):
            s_i = q.usable(s0 * ratio)
            c_i = solve.gptq(
                w,
                h.clone(),  # the solve damps and factors its Hessian in place
                q,
                s_i,
                None,
                damp=self.damp,
                actorder=self.actorder,
                block=self.block,
                impl=self.impl,
                fused_grid=self.fused_grid,
                label=u.key,
            )
            err = w - q.dequant(c_i, s_i, None)
            l_i = (torch.matmul(err, h) * err).sum(-1)  # [E, R]; a dead column has a zero Hessian row
            if loss is None:
                codes, scale, loss, first = c_i, s_i, l_i, l_i
                choice = torch.zeros_like(l_i, dtype=torch.long)
                continue
            better = l_i < loss
            codes = torch.where(better.unsqueeze(-1), c_i, codes)
            scale = torch.where(better.unsqueeze(-1), s_i, scale)
            choice = torch.where(better, torch.full_like(choice, i), choice)
            loss = torch.minimum(l_i, loss)
        assert codes is not None and scale is not None and choice is not None
        self._report(u.key, choice, float(loss.sum() / first.sum().clamp_min(1e-30)))
        return codes, scale, None

    def _report(self, key: str, choice: torch.Tensor, kept: float) -> None:
        """One build-log line per unit: the rows that took each ratio, here and so far for this projection."""
        counts = torch.bincount(choice.flatten(), minlength=len(self.ratios)).tolist()
        name = key.rpartition(".")[2]
        total = self._picked.setdefault(name, [0] * len(self.ratios))
        for i, c in enumerate(counts):
            total[i] += c
        print(
            f"{self.name} {key}: rows per ratio {self.ratios} = {counts}; solved error {kept:.4f} of the "
            f"first ratio's; {name} so far {total}",
            flush=True,
        )
