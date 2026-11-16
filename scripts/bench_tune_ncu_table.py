"""Key metrics of a scripts/bench_tune_ncu.sh run as one table: python3 scripts/bench_tune_ncu_table.py results/30-ncu-base base"""
import json, glob, re, sys
run = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else 'base'
shapes = [l.split('profiled ')[1].split(' kv_bytes')[0] for l in open(f'{run}/output.log') if l.startswith('profiled')]
files = sorted(glob.glob(f'{run}/analysis/metrics_all_{tag}.*_int8_decode_attn_kernel.json'),
               key=lambda f: int(re.search(r'\.(\d+)_int8', f).group(1)))
STALLS = ['long_scoreboard', 'short_scoreboard', 'barrier', 'wait', 'math_pipe_throttle', 'mio_throttle', 'lg_throttle',
          'not_selected', 'selected', 'no_instruction', 'dispatch_stall', 'membar', 'branch_resolving', 'drain', 'tex_throttle', 'imc_miss', 'sleeping', 'misc']
print(f"{'shape':38s} {'us':>8s} {'dram%':>6s} {'GB/s':>6s} {'occT':>5s} {'occA':>5s} {'regs':>4s} {'smemKB':>6s} {'lim r/s':>7s} {'issue%':>6s} {'bankcf':>7s}  top stalls (% of samples)")
for f, shp in zip(files, shapes):
    m = {x['name']: x['value'] for x in json.load(open(f))}
    g = lambda k: m.get(k)
    def num(k):
        v = g(k)
        try: return float(str(v).replace(',', ''))
        except: return float('nan')
    st = {s: num(f'smsp__pcsamp_warps_issue_stalled_{s}') for s in STALLS}
    tot = sum(v for v in st.values() if v == v)
    top = sorted(st.items(), key=lambda kv: -(kv[1] if kv[1] == kv[1] else 0))[:4]
    dur = num('gpu__time_duration.sum') / 1e3  # ns -> us
    print(f"{shp:38s} {dur:8.1f} {num('gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed'):6.1f} {num('dram__bytes_read.sum.per_second') / 1e9:6.0f} "
          f"{num('sm__maximum_warps_per_active_cycle_pct'):5.1f} {num('sm__warps_active.avg.pct_of_peak_sustained_active'):5.1f} {num('launch__registers_per_thread'):4.0f} "
          f"{num('launch__shared_mem_per_block_dynamic') / 1024:6.1f} "
          f"{num('launch__occupancy_limit_registers'):3.0f}/{num('launch__occupancy_limit_shared_mem'):3.0f} {num('smsp__issue_active.avg.pct_of_peak_sustained_active'):6.1f} "
          f"{num('l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum'):7.0f}  " + ", ".join(f"{k} {100*v/tot:.0f}" for k, v in top))
