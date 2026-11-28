#!/bin/bash
# Nsight Compute on the decode kernels at "$@" (batch ctx [min_ch]); clocks not lockable in the test container.
NCU=$(ls /opt/nvidia/nsight-compute/*/ncu /usr/local/cuda/bin/ncu 2>/dev/null | head -1)
cd scripts
python -c "from kvq import cuda_kernels as ck; ck.ext(); ck.ext_sm90()"
$NCU --clock-control none --profile-from-start off --target-processes all \
  --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --section LaunchStats \
  --section WarpStateStats --section SchedulerStats \
  --metrics dram__bytes_read.sum,dram__bytes_read.sum.per_second,dram__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum \
  -o $OUT/ncu_$1_$2 -f python3 ncu_sm90.py "$@"
$NCU --import $OUT/ncu_$1_$2.ncu-rep --page details > $OUT/ncu_$1_$2_details.txt
$NCU --import $OUT/ncu_$1_$2.ncu-rep --csv --page raw --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_read.sum.per_second,dram__throughput.avg.pct_of_peak_sustained_elapsed,launch__grid_size,launch__occupancy_limit_shared_mem,sm__warps_active.avg.pct_of_peak_sustained_active > $OUT/ncu_$1_$2_raw.csv
