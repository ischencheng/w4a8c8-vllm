"""Build kvq/cuda/int8_kv.cu (or KVQ_CUDA_SRC) with ptxas -v and print registers / spills / smem per kernel."""
import os
import re
import subprocess
import sys

import torch

major, minor = torch.cuda.get_device_capability()
src = os.environ.get("KVQ_CUDA_SRC", "kvq/cuda/int8_kv.cu")
from torch.utils import cpp_extension as ce  # noqa: E402

inc = " ".join(f"-I{p}" for p in ce.include_paths(device_type="cuda"))
py = subprocess.run([sys.executable, "-c", "import sysconfig;print(sysconfig.get_paths()['include'])"],
                    capture_output=True, text=True).stdout.strip()
cmd = (f"nvcc -std=c++17 -O3 -arch=sm_{major}{minor} -Xptxas -v -c {src} -o /tmp/k.o {inc} -I{py} "
       f"-DTORCH_EXTENSION_NAME=kvq_ptxas -D_GLIBCXX_USE_CXX11_ABI=1 --expt-relaxed-constexpr")
r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
fn = None
for line in r.stderr.splitlines():
    m = re.search(r"Compiling entry function '(\S+)'", line)
    if m:
        fn = m.group(1)
    if "registers" in line or "spill" in line:
        if fn and ("attn" in fn or "quant_q" in fn):
            print(re.sub(r"_Z\w*?(int8_decode_attn_kernel|quant_q_kernel)\w*", r"\1", fn)[:90], "|", line.strip())
print("rc", r.returncode, r.stderr[-2000:] if r.returncode else "")
