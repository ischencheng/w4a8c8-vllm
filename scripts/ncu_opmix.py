"""Per-kernel SASS opcode counts from an Nsight Compute raw export (sass__inst_executed_per_opcode),
normalized per tensor-core instruction, for scripts/stage28_kernel.sh."""
import csv
import re
import sys

rows = list(csv.reader(open(sys.argv[1])))
hdr = next(r for r in rows if "Kernel Name" in r)
ik = hdr.index("Kernel Name")
io = [k for k, h in enumerate(hdr) if h == "sass__inst_executed_per_opcode"][0]
for r in rows[rows.index(hdr) + 2:]:
    if len(r) <= io:
        continue
    m = re.match(r"\s*([\d.]+)\s*\((.*)\)", r[io])
    if not m:
        continue
    total = float(m.group(1))
    ops = {k.strip(): float(v) for k, v in (x.split(":") for x in m.group(2).split(";"))}
    mma = ops.get("HMMA", 0) + ops.get("IMMA", 0)
    print(f"== {r[ik][:70]}  total {total / 1e6:.0f}M, per mma {total / mma:.2f}")
    print("  " + ", ".join(f"{k} {v / 1e6:.1f}M" for k, v in sorted(ops.items(), key=lambda x: -x[1])[:24]))
