"""Build kvq/cuda/int8_kv.cu (or KVQ_CUDA_SRC: also int8_prefill.cu, int8_sm90.cu) with ptxas -v and print
registers / spills / smem per attention kernel (demangled). KVQ_PTXAS_FLAGS adds -D switches (e.g. "-DKVQ_RING3=1")."""
import os
import re
import shutil
import subprocess
import sys

import torch

major, minor = torch.cuda.get_device_capability()
src = os.environ.get("KVQ_CUDA_SRC", "kvq/cuda/int8_kv.cu")
from torch.utils import cpp_extension as ce  # noqa: E402

inc = " ".join(f"-I{p}" for p in ce.include_paths(device_type="cuda"))
py = subprocess.run([sys.executable, "-c", "import sysconfig;print(sysconfig.get_paths()['include'])"],
                    capture_output=True, text=True).stdout.strip()
arch = "sm_90a" if "sm90" in src else f"sm_{major}{minor}"  # wgmma needs the arch-specific target
cmd = (f"nvcc -std=c++17 -O3 -arch={arch} -Xptxas -v -c {src} -o /tmp/k.o {inc} -I{py} "
       f"-DTORCH_EXTENSION_NAME=kvq_ptxas -D_GLIBCXX_USE_CXX11_ABI=1 --expt-relaxed-constexpr "
       f"{os.environ.get('KVQ_PTXAS_FLAGS', '')}")
r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
fn, rows = None, []
for line in r.stderr.splitlines():
    m = re.search(r"Compiling entry function '(\S+)'", line)
    if m:
        fn = m.group(1)
    if ("registers" in line or "spill" in line) and fn and re.search(r"attn|prefill|quant_q", fn):
        rows.append((fn, line.strip()))
filt = next((f for f in ("cu++filt", "/usr/local/cuda/bin/cu++filt", "c++filt") if shutil.which(f)), None)
names = (subprocess.run([filt], input="\n".join(f for f, _ in rows), capture_output=True, text=True).stdout.split("\n")
         if filt else [f for f, _ in rows])
for (fn, line), name in zip(rows, names):
    name = re.sub(r"^void |\(.*$", "", name.replace("(anonymous namespace)::", "")) or fn[:60]
    print(name, "|", line)
print("rc", r.returncode, r.stderr[-2000:] if r.returncode else "")
