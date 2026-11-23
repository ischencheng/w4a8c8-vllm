// Hopper (sm_90a) INT8 attention for short queries (decode, spec-decode verification), same cache
// layout, scales and numerics (implementation B) as int8_kv.cu's int8_decode_attn_kernel.
//
// What changes on Hopper:
//  * TMA: one warp (the producer) copies each 32-token chunk of K and V into a shared-memory ring with
//    cp.async.bulk.tensor (four 16-token boxes, one per page half, from a 4-D tensor map over the paged
//    cache) and signals an mbarrier; the consumer warps never issue loads or compute addresses.
//    The boxes land 128B-swizzled (64B for head_dim 64): rows are dense, so swizzling replaces the
//    16-byte row padding of the sm_80 kernel.
//  * warp specialization and a deeper ring: NST stages for NC consumer warps, empty/full mbarriers.
//  * all m tiles of a request share the CTA's stages (verification batches: the K/V of a chunk is
//    read once for every row instead of once per 16-row tile); MT = m tiles per CTA, the NC consumer
//    warps are MT tiles x CW chunk-parallel groups.
//  * the split count is chosen per request on the device (at least min_ch chunks per split, at most
//    the segments of the scratch buffers), so short contexts do not pay for 16 segments + a reduce.
//  * operand reads are 128-bit: q and K channels are permuted consistently (QK contracts over them)
//    so a thread's B fragments are 32 contiguous bytes of a K row; PV output channels are permuted
//    so a thread's V bytes are 16 contiguous channels; and the token order within a chunk is permuted
//    (phys) so that, under the swizzle, both K and V reads are free of bank conflicts.
//  * optional (WG = true): QK with wgmma.m64nNk32 for a warpgroup (4 warps = one 64-row tile) reading
//    q and K straight from the swizzled shared memory through matrix descriptors.
//  * QG = true: q quantized per (row, 32-channel group), as in int8_kv.cu. A group has to be one k-step of
//    the QK mma, so the q/K channel permutation above is replaced by the natural one (k-step s = channels
//    32 s .. 32 s + 31, a thread's B fragments two 32-bit reads per step, conflict-free under the swizzle)
//    and each step's exact partial sum is scaled by its group's scale (QG_MAGIC). mma.sync variants only.
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <tuple>
#include <type_traits>

namespace {

constexpr int CHUNK = 32;  // tokens per stage (= k of the PV mma)
constexpr int MAX_SEGMENTS = 64;

// ---------------------------------------------------------------- small helpers (as in int8_kv.cu)
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int8_t sat_i8(float x) {
  int v = __float2int_rn(x);
  return static_cast<int8_t>(max(-127, min(127, v)));
}
__device__ __forceinline__ uint32_t pack4(int a, int b, int c, int d) {
  return (a & 0xff) | ((b & 0xff) << 8) | ((c & 0xff) << 16) | (static_cast<uint32_t>(d & 0xff) << 24);
}
// QG: QK accumulators start at QG_MAGIC (the C operand of the first k-step's mma); after k-step s their bits are
// the exact float F_s = M + (sum so far), M = 1.5 * 2^23 (|sum| <= D * 127 * 127 < 2^22). The score
// sum_s r_s (F_s - F_{s-1}) is regrouped (Abel summation, see int8_kv.cu) into one FFMA per group.
constexpr int QG_MAGIC = 0x4B400000;
constexpr float QG_MAGIC_F = 12582912.f;
// D = A * B + C with C in other registers (QG: the first k-step adds the QG_MAGIC offset, no init moves)
__device__ __forceinline__ void mma_s8_c(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                         const int (&c)[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%10,%11,%12,%13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

// PV A-fragment slot of the QK accumulator column tau (see int8_kv.cu: P stays in its registers).
__device__ __forceinline__ int slot_of_token(int tau) {
  int j = tau >> 3, r = tau & 7, t = r >> 1, e = r & 1;
  return (j >= 2 ? 16 : 0) + 4 * t + 2 * (j & 1) + e;
}
// Shared-memory row (= token within the chunk) that holds A slot k (mma.sync path). Flipping bit 1 of
// the slots 8-15 / 24-31 spreads the rows a quarter-warp reads over 8 swizzle phases.
__device__ __forceinline__ int phys(int k) { return k ^ (((k >> 3) & 1) << 1); }

// Byte offset of (row, col) in a TMA box region with D-byte rows, 1024-byte aligned, as the 128B
// (D 128) or 64B (D 64) swizzle stores it.
template <int D>
__device__ __forceinline__ int swz(int row, int col) {
  const int off = row * D + col;
  if constexpr (D == 128) return off ^ (((off >> 7) & 7) << 4);
  else return off ^ (((off >> 7) & 3) << 4);
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, int parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT;\n}\n" ::"r"(smem_u32(b)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void tma_load4(void* dst, const CUtensorMap* map, int c0, int c1, int c2, int c3,
                                          uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], "
      "[%6];\n" ::"r"(smem_u32(dst)),
      "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(smem_u32(bar))
      : "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n)); }

// ---------------------------------------------------------------- wgmma (QK for a 64-row tile)
// K-major operand in swizzled shared memory: start address, leading byte offset (unused for swizzled
// K-major), stride byte offset = 8 rows, swizzle mode in bits 62-63 (1 = 128B, 2 = 64B).
template <int D>
__device__ __forceinline__ uint64_t make_desc(const void* p) {
  const uint64_t a = smem_u32(p);
  const uint64_t sbo = (8 * D) >> 4;
  const uint64_t mode = D == 128 ? 1 : 2;
  return ((a & 0x3FFFF) >> 4) | (1ull << 16) | (sbo << 32) | (mode << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
// S[64 x 32] (+)= A[64 x 32] . B[32 x 32]^T, s8 x s8 -> s32; 16 accumulators per thread.
__device__ __forceinline__ void wgmma_m64n32k32(int (&d)[16], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k32.s32.s8.s8 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "l"(da), "l"(db), "r"(scale_d));
}

// ---------------------------------------------------------------- geometry
template <int D, int NC, int NST>
struct Geo {
  static constexpr int KSTEPS = D / 32, NTILES = D / 8, CPT = D / 8;
  static constexpr int BOX = 16 * D;     // one TMA box: 16 tokens of one kv head
  static constexpr int STAGE = 4 * BOX;  // K (two boxes) + V (two boxes) of a 32-token chunk
  static constexpr int ACC_ROW = D + 4;
  static constexpr int RING_RAW = std::max(NST * STAGE, NC * 16 * ACC_ROW * 4);
  static constexpr int RING = (RING_RAW + 1023) / 1024 * 1024;
  static constexpr int QBYTES = NC * 16 * D;  // swizzled q rows (1024-aligned, after the ring)
  static constexpr int QSC = KSTEPS * NC * 16;  // q scales: row scale at [row], QG: group s at [s * NC * 16 + row]
  static constexpr size_t SMEM = 1024 + RING + QBYTES + (QSC + 2 * NC * 16) * 4 + 2 * NST * 8;
};

struct Params {
  const __nv_bfloat16* q;
  __nv_bfloat16* out;
  float* segm_out;
  float* segm_max;
  float* segm_sum;
  const int* cu_q;
  const int* seq_lens;
  const int* block_table;
  const float* ks;
  const float* vs;
  float sm_scale_log2;
  int64_t q_st, q_sh, o_st, o_sh, seg_st, seg_sh;
  int bt_stride, block_size, lbs, G, Smax, qmax, MT, min_ch, s_cap;
};

// Splits of a request with nch chunks: at least min_ch chunks each, at most the scratch's segments and
// s_cap (set on the host so the grid is a few waves: every extra CTA pays a pipeline ramp and drain).
__device__ __forceinline__ int num_splits(int nch, int Smax, int min_ch, int s_cap) {
  return max(1, min(min(Smax, s_cap), nch / min_ch));
}

// ---------------------------------------------------------------- attention kernel
// Grid (num_seqs, num_kv_heads, Smax x m groups); NC consumer warps + 1 producer warp.
template <int D, int NC, int NST, bool PC_K, bool PC_V, bool WG, int MINB, bool QG>
__global__ void __launch_bounds__((NC + 1) * 32, MINB)
    sm90_attn_kernel(const __grid_constant__ CUtensorMap tk, const __grid_constant__ CUtensorMap tv, const Params p) {
  using Gm = Geo<D, NC, NST>;
  static_assert(!(WG && QG), "q groups: mma.sync variants only");
  constexpr int KSTEPS = Gm::KSTEPS, NTILES = Gm::NTILES, CPT = Gm::CPT, BOX = Gm::BOX, STAGE = Gm::STAGE;
  constexpr int ACC_ROW = Gm::ACC_ROW;
  extern __shared__ char smem_raw[];
  char* base = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  int8_t* ring = reinterpret_cast<int8_t*>(base);
  int8_t* s_q = ring + Gm::RING;
  float* s_qscale = reinterpret_cast<float*>(s_q + Gm::QBYTES);
  float* s_m = s_qscale + Gm::QSC;
  float* s_l = s_m + NC * 16;
  uint64_t* full = reinterpret_cast<uint64_t*>(s_l + NC * 16);
  uint64_t* empty = full + NST;
  float* s_acc = reinterpret_cast<float*>(ring);  // after the main loop

  const int seq = blockIdx.x, kvh = blockIdx.y, split = blockIdx.z % p.Smax, mg = blockIdx.z / p.Smax;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int tok = p.cu_q[seq], qlen = p.cu_q[seq + 1] - tok;
  if (qlen == 0 || qlen > p.qmax) return;  // padding request, or long query (FlashAttention path)
  const int G = p.G, nrows = qlen * G, row0 = mg * p.MT * 16;
  if (row0 >= nrows) return;
  const int L = p.seq_lens[seq];
  const int nch_all = (L + CHUNK - 1) / CHUNK;
  const int S = num_splits(nch_all, p.Smax, p.min_ch, p.s_cap);
  if (split >= S) return;
  const int per = (nch_all + S - 1) / S;
  const int c0 = split * per, nch = max(0, min(nch_all, c0 + per) - c0);
  const int MT = p.MT, CW = NC / MT;
  const int mt_act = min(MT, (nrows - row0 + 15) / 16);  // m tiles of this CTA that hold rows
  // Consumers of a chunk: the mt_act warps of its chunk group (mma.sync), or the whole warpgroup (wgmma).
  const int consumers = WG ? 4 : mt_act;

  if (threadIdx.x == 0) {
    for (int s = 0; s < NST; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], consumers);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  // ------------------------------------------------------------ producer warp
  if (warp == NC) {
    if (lane == 0) {
      asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&tk)) : "memory");
      asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&tv)) : "memory");
    }
    const int* bt = p.block_table + static_cast<int64_t>(seq) * p.bt_stride;
    int pa = 0, pb = 0;
    for (int i = 0; i < nch; ++i) {
      if ((i & 31) == 0 && i + lane < nch) {  // page ids of the next 32 chunks, one per lane
        const int n0 = (c0 + i + lane) * CHUNK;
        pa = bt[n0 >> p.lbs];
        pb = (n0 + 16 < L) ? bt[(n0 + 16) >> p.lbs] : pa;
      }
      const int a = __shfl_sync(0xffffffff, pa, i & 31), b = __shfl_sync(0xffffffff, pb, i & 31);
      if (lane == 0) {
        const int s = i % NST;
        mbar_wait(&empty[s], ((i / NST) & 1) ^ 1);
        mbar_expect_tx(&full[s], STAGE);
        const int n0 = (c0 + i) * CHUNK;
        const int oa = n0 & (p.block_size - 1), ob = (n0 + 16) & (p.block_size - 1);
        int8_t* st = ring + s * STAGE;
        tma_load4(st, &tk, 0, kvh, oa, a, &full[s]);
        tma_load4(st + BOX, &tk, 0, kvh, ob, b, &full[s]);
        tma_load4(st + 2 * BOX, &tv, 0, kvh, oa, a, &full[s]);
        tma_load4(st + 3 * BOX, &tv, 0, kvh, ob, b, &full[s]);
      }
      __syncwarp();
    }
    return;
  }

  // ------------------------------------------------------------ consumers: q prologue
  // Fold s_k into q, quantize per row (8 threads per row); rows stored swizzled like a K box
  // (row-major D bytes), which both the mma.sync A fragments and the wgmma descriptor read.
  for (int idx = threadIdx.x; idx < MT * 16 * 8; idx += NC * 32) {
    const int row = idx >> 3, part = idx & 7, d0 = part * CPT;
    const int R = row0 + row, rt = R / G, rh = R % G;
    float x[CPT], amax = 0.f;
#pragma unroll
    for (int e = 0; e < CPT; ++e) {
      x[e] = 0.f;
      if (rt < qlen) {
        x[e] = __bfloat162float(p.q[(tok + rt) * p.q_st + (kvh * G + rh) * p.q_sh + d0 + e]);
        if (PC_K) x[e] *= p.ks[kvh * D + d0 + e];
      }
      amax = fmaxf(amax, fabsf(x[e]));
    }
    // QG: the 32 channels of a group are the CPT-channel pieces of 32 / CPT neighbouring threads
    constexpr int TPG = 32 / CPT;
#pragma unroll
    for (int o = 1; o < (QG ? TPG : 8); o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    const float s = fmaxf(amax / 127.f, 1e-8f);
#pragma unroll
    for (int k = 0; k < CPT / 4; ++k)
      *reinterpret_cast<uint32_t*>(&s_q[swz<D>(row, d0 + 4 * k)]) =
          pack4(sat_i8(__fdiv_rn(x[4 * k], s)), sat_i8(__fdiv_rn(x[4 * k + 1], s)),
                sat_i8(__fdiv_rn(x[4 * k + 2], s)), sat_i8(__fdiv_rn(x[4 * k + 3], s)));
    if constexpr (QG) {
      if ((part & (TPG - 1)) == 0) s_qscale[(d0 / 32) * (NC * 16) + row] = s * p.sm_scale_log2;
    } else if (part == 0) {
      s_qscale[row] = s * (PC_K ? 1.f : p.ks[kvh]) * p.sm_scale_log2;
    }
  }
  if constexpr (WG) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // q for the wgmma reads
  named_sync(1, NC * 32);

  const int mt_l = WG ? (warp & 3) : warp % MT, cw = WG ? (warp >> 2) : warp / MT;
  const int ngroups = WG ? NC / 4 : CW;
  // Rows of this warp's 16-row tile that exist (wgmma: warps of a warpgroup past the last row skip the
  // softmax and PV but still take part in the wgmma).
  const bool has_rows = mt_l < mt_act;
  const bool active = WG ? true : (has_rows && cw < CW);
  const int lrow = mt_l * 16;  // first local row of this warp's tile

  // A fragments (mma.sync path). Channel order: k slot 4t+i of step s is channel t*D/4 + 8s + i, slot
  // 16+4t+i is t*D/4 + 8s + 4 + i, so a thread's K bytes for all steps are D/4 contiguous bytes.
  // QG: natural order instead, k slot 4t+i of step s is channel 32s + 4t + i, slot 16+4t+i is 32s + 16 + 4t + i.
  uint32_t a[KSTEPS][4];
  if constexpr (QG) {
#pragma unroll
    for (int s = 0; s < KSTEPS; ++s) {
      const int c = 32 * s + 4 * t;
      a[s][0] = *reinterpret_cast<const uint32_t*>(&s_q[swz<D>(lrow + g, c)]);
      a[s][1] = *reinterpret_cast<const uint32_t*>(&s_q[swz<D>(lrow + g + 8, c)]);
      a[s][2] = *reinterpret_cast<const uint32_t*>(&s_q[swz<D>(lrow + g, c + 16)]);
      a[s][3] = *reinterpret_cast<const uint32_t*>(&s_q[swz<D>(lrow + g + 8, c + 16)]);
    }
  } else if constexpr (!WG) {
#pragma unroll
    for (int s = 0; s < KSTEPS; ++s) {
      const int c = t * (D / 4) + 8 * s;
      a[s][0] = *reinterpret_cast<const uint32_t*>(&s_q[swz<D>(lrow + g, c)]);
      a[s][1] = *reinterpret_cast<const uint32_t*>(&s_q[swz<D>(lrow + g + 8, c)]);
      a[s][2] = *reinterpret_cast<const uint32_t*>(&s_q[swz<D>(lrow + g, c + 4)]);
      a[s][3] = *reinterpret_cast<const uint32_t*>(&s_q[swz<D>(lrow + g + 8, c + 4)]);
    }
  }
  const float rs0 = s_qscale[lrow + g], rs1 = s_qscale[lrow + g + 8];
  // QG: Abel coefficients r_s - r_{s+1} (the last one r_{K-1}) and -r_0 M of this thread's two rows
  float gc0[QG ? KSTEPS : 1], gc1[QG ? KSTEPS : 1], gb0 = 0.f, gb1 = 0.f;
  if constexpr (QG) {
    constexpr int QS = NC * 16;
#pragma unroll
    for (int s = 0; s < KSTEPS; ++s) {
      gc0[s] = s_qscale[s * QS + lrow + g] - (s + 1 < KSTEPS ? s_qscale[(s + 1) * QS + lrow + g] : 0.f);
      gc1[s] = s_qscale[s * QS + lrow + g + 8] - (s + 1 < KSTEPS ? s_qscale[(s + 1) * QS + lrow + g + 8] : 0.f);
    }
    gb0 = -s_qscale[lrow + g] * QG_MAGIC_F;
    gb1 = -s_qscale[lrow + g + 8] * QG_MAGIC_F;
  }
  auto row_lim = [&](int r) {
    const int rt = (row0 + lrow + r) / G;
    return rt < qlen ? L - qlen + 1 + rt : L;
  };
  const int lim0 = row_lim(g), lim1 = row_lim(g + 8);
  int krow[4];  // mma.sync: K row read for QK n-tile j (column g)
#pragma unroll
  for (int j = 0; j < 4; ++j) krow[j] = phys(slot_of_token(8 * j + g));
  // Token (row of the chunk) behind A slot k: phys(k) on the mma.sync path; on the wgmma path column tau
  // of S holds token tau and slot_of_token(tau) = k, so the token is the inverse permutation.
  auto token_of_slot = [&](int k) {
    if constexpr (WG) {
      const int hi = k >> 4, r = k & 15, tt = r >> 2, jb = (r >> 1) & 1, e = r & 1;
      return 8 * (2 * hi + jb) + 2 * tt + e;
    } else {
      return phys(k);
    }
  };
  int vrow[2][4];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int i = 0; i < 4; ++i) vrow[h][i] = token_of_slot(16 * h + 4 * t + i);

  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  float acc[NTILES][4];
#pragma unroll
  for (int j = 0; j < NTILES; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

  if (active) {
    for (int i = cw; i < nch; i += ngroups) {
      const int s = i % NST;
      mbar_wait(&full[s], (i / NST) & 1);
      const int8_t* sk = ring + s * STAGE;
      const int8_t* sv = sk + 2 * BOX;
      const int c = c0 + i;

      // ---- QK: accumulator (j, e) of thread (g, t) is A slot (j >= 2 ? 16 : 0) + 4t + 2(j & 1) + e
      int sacc[4][4];
      float sg[QG ? 4 : 1][4];  // QG: the scaled scores
      if constexpr (QG) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          constexpr int magic[4] = {QG_MAGIC, QG_MAGIC, QG_MAGIC, QG_MAGIC};
          int acc4[4];
#pragma unroll
          for (int s2 = 0; s2 < KSTEPS; ++s2) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sk[swz<D>(krow[j], 32 * s2 + 4 * t)]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sk[swz<D>(krow[j], 32 * s2 + 16 + 4 * t)]);
            if (s2 == 0) mma_s8_c(acc4, a[0], b0, b1, magic);
            else mma_s8(acc4, a[s2], b0, b1);
#pragma unroll
            for (int e = 0; e < 4; ++e)
              sg[j][e] = fmaf(__int_as_float(acc4[e]), e < 2 ? gc0[s2] : gc1[s2],
                              s2 == 0 ? (e < 2 ? gb0 : gb1) : sg[j][e]);
          }
        }
      } else if constexpr (WG) {
        int d[16];
        const uint64_t da = make_desc<D>(s_q), db = make_desc<D>(sk);
        wg_fence();
#pragma unroll
        for (int s2 = 0; s2 < KSTEPS; ++s2)  // advance 32 bytes along K inside the swizzle atom
          wgmma_m64n32k32(d, da + (2 * s2), db + (2 * s2), s2);
        wg_commit();
        wg_wait0();
        // m64n32 accumulator: d[4j + 0..1] row g cols 8j + 2t + e, d[4j + 2..3] row g + 8.
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          sacc[j][0] = d[4 * j];
          sacc[j][1] = d[4 * j + 1];
          sacc[j][2] = d[4 * j + 2];
          sacc[j][3] = d[4 * j + 3];
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          sacc[j][0] = sacc[j][1] = sacc[j][2] = sacc[j][3] = 0;
          uint32_t kb[2 * KSTEPS];
#pragma unroll
          for (int h = 0; h < KSTEPS / 2; ++h) {
            const uint4 w = *reinterpret_cast<const uint4*>(&sk[swz<D>(krow[j], t * (D / 4) + 16 * h)]);
            kb[4 * h] = w.x;
            kb[4 * h + 1] = w.y;
            kb[4 * h + 2] = w.z;
            kb[4 * h + 3] = w.w;
          }
#pragma unroll
          for (int s2 = 0; s2 < KSTEPS; ++s2) mma_s8(sacc[j], a[s2], kb[2 * s2], kb[2 * s2 + 1]);
        }
      }
      if (has_rows) {
        float s0[8], s1[8], mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int slot = (j >= 2 ? 16 : 0) + 4 * t + 2 * (j & 1) + e;
            const int n = c * CHUNK + token_of_slot(slot);
            if constexpr (QG) {
              s0[2 * j + e] = n < lim0 ? sg[j][e] : -INFINITY;
              s1[2 * j + e] = n < lim1 ? sg[j][2 + e] : -INFINITY;
            } else {
              s0[2 * j + e] = n < lim0 ? sacc[j][e] * rs0 : -INFINITY;
              s1[2 * j + e] = n < lim1 ? sacc[j][2 + e] * rs1 : -INFINITY;
            }
            mx0 = fmaxf(mx0, s0[2 * j + e]);
            mx1 = fmaxf(mx1, s1[2 * j + e]);
          }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = exp2f(m0 - mn0), al1 = exp2f(m1 - mn1);
        float pm0 = 0.f, pm1 = 0.f;
#pragma unroll
        for (int i2 = 0; i2 < 8; ++i2) {
          s0[i2] = exp2f(s0[i2] - mn0);
          s1[i2] = exp2f(s1[i2] - mn1);
          pm0 = fmaxf(pm0, s0[i2]);
          pm1 = fmaxf(pm1, s1[i2]);
        }
        pm0 = fmaxf(pm0, __shfl_xor_sync(0xffffffff, pm0, 1));
        pm0 = fmaxf(pm0, __shfl_xor_sync(0xffffffff, pm0, 2));
        pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffff, pm1, 1));
        pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffff, pm1, 2));
        const float ps0 = fmaxf(pm0 / 127.f, 1e-30f), ps1 = fmaxf(pm1 / 127.f, 1e-30f);
        const float ri0 = 1.f / ps0, ri1 = 1.f / ps1;
        int q0[8], q1[8], qs0 = 0, qs1 = 0;
#pragma unroll
        for (int i2 = 0; i2 < 8; ++i2) {
          q0[i2] = min(__float2int_rn(s0[i2] * ri0), 127);
          q1[i2] = min(__float2int_rn(s1[i2] * ri1), 127);
          qs0 += q0[i2];
          qs1 += q1[i2];
        }
        qs0 += __shfl_xor_sync(0xffffffff, qs0, 1);
        qs0 += __shfl_xor_sync(0xffffffff, qs0, 2);
        qs1 += __shfl_xor_sync(0xffffffff, qs1, 1);
        qs1 += __shfl_xor_sync(0xffffffff, qs1, 2);
        l0 = l0 * al0 + qs0 * ps0;
        l1 = l1 * al1 + qs1 * ps1;
        const uint32_t pa[4] = {pack4(q0[0], q0[1], q0[2], q0[3]), pack4(q1[0], q1[1], q1[2], q1[3]),
                                pack4(q0[4], q0[5], q0[6], q0[7]), pack4(q1[4], q1[5], q1[6], q1[7])};
        // ---- PV: PV column n of tile j is channel (D/8) n + j, so thread g reads the D/8 contiguous
        // channels (D/8) g .. of the 8 token rows behind its slots, then 4x4 byte transposes.
        uint32_t vw[2][4][CPT / 4];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int i2 = 0; i2 < 4; ++i2) {
            const int8_t* vp = &sv[swz<D>(vrow[h][i2], g * (D / 8))];
            if constexpr (CPT == 16) {
              const uint4 w = *reinterpret_cast<const uint4*>(vp);
              vw[h][i2][0] = w.x;
              vw[h][i2][1] = w.y;
              vw[h][i2][2] = w.z;
              vw[h][i2][3] = w.w;
            } else {
              const uint2 w = *reinterpret_cast<const uint2*>(vp);
              vw[h][i2][0] = w.x;
              vw[h][i2][1] = w.y;
            }
          }
#pragma unroll
        for (int wa = 0; wa < CPT / 4; ++wa) {
          uint32_t b[2][4];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t lo01 = __byte_perm(vw[h][0][wa], vw[h][1][wa], 0x5140);
            const uint32_t hi01 = __byte_perm(vw[h][0][wa], vw[h][1][wa], 0x7362);
            const uint32_t lo23 = __byte_perm(vw[h][2][wa], vw[h][3][wa], 0x5140);
            const uint32_t hi23 = __byte_perm(vw[h][2][wa], vw[h][3][wa], 0x7362);
            b[h][0] = __byte_perm(lo01, lo23, 0x5410);
            b[h][1] = __byte_perm(lo01, lo23, 0x7632);
            b[h][2] = __byte_perm(hi01, hi23, 0x5410);
            b[h][3] = __byte_perm(hi01, hi23, 0x7632);
          }
#pragma unroll
          for (int cc = 0; cc < 4; ++cc) {
            const int j = 4 * wa + cc;
            int pacc[4] = {0, 0, 0, 0};
            mma_s8(pacc, pa, b[0][cc], b[1][cc]);
            acc[j][0] = acc[j][0] * al0 + pacc[0] * ps0;
            acc[j][1] = acc[j][1] * al0 + pacc[1] * ps0;
            acc[j][2] = acc[j][2] * al1 + pacc[2] * ps1;
            acc[j][3] = acc[j][3] * al1 + pacc[3] * ps1;
          }
        }
        m0 = mn0;
        m1 = mn1;
      }
      __syncwarp();
      if (WG) {
        if (lane == 0) mbar_arrive(&empty[s]);  // 4 arrivals: every warp of the warpgroup
      } else if (lane == 0) {
        mbar_arrive(&empty[s]);
      }
    }
  }

  // ------------------------------------------------------------ combine the chunk groups of each tile
  named_sync(1, NC * 32);  // every stage consumed: the ring is free for s_acc
  const bool wrote = active && has_rows;
  if (wrote) {
    if (t == 0) {
      s_m[warp * 16 + g] = m0;
      s_m[warp * 16 + g + 8] = m1;
      s_l[warp * 16 + g] = l0;
      s_l[warp * 16 + g + 8] = l1;
    }
#pragma unroll
    for (int j = 0; j < NTILES; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int ch = (D / 8) * (2 * t + e) + j;
        s_acc[(warp * 16 + g) * ACC_ROW + ch] = acc[j][e];
        s_acc[(warp * 16 + g + 8) * ACC_ROW + ch] = acc[j][2 + e];
      }
  }
  named_sync(1, NC * 32);

  // ------------------------------------------------------------ epilogue: 8 threads per row
  for (int idx = threadIdx.x; idx < mt_act * 16 * 8; idx += NC * 32) {
    const int row = idx >> 3, d0 = (idx & 7) * CPT, tl = row >> 4, r = row & 15;
    const int R = row0 + row, rt = R / G;
    if (rt >= qlen) continue;
    // warps of tile tl: group gi is warp gi * MT + tl (mma.sync) or gi * 4 + tl (wgmma)
    const int stride = WG ? 4 : MT;
    float Mr = -1e30f;
    for (int gi = 0; gi < ngroups; ++gi) Mr = fmaxf(Mr, s_m[(gi * stride + tl) * 16 + r]);
    float Lr = 0.f, wgt[NC];
    for (int gi = 0; gi < ngroups; ++gi) {
      wgt[gi] = exp2f(s_m[(gi * stride + tl) * 16 + r] - Mr);
      Lr += s_l[(gi * stride + tl) * 16 + r] * wgt[gi];
    }
    const int qt = tok + rt, head = kvh * G + R % G;
    float o[CPT];
#pragma unroll
    for (int e = 0; e < CPT; ++e) {
      float x = 0.f;
      for (int gi = 0; gi < ngroups; ++gi) x += wgt[gi] * s_acc[((gi * stride + tl) * 16 + r) * ACC_ROW + d0 + e];
      o[e] = x * (PC_V ? p.vs[kvh * D + d0 + e] : p.vs[kvh]);
    }
    if (S == 1) {
      const float inv = 1.f / fmaxf(Lr, 1e-30f);
      uint32_t w[CPT / 2];
#pragma unroll
      for (int e = 0; e < CPT / 2; ++e) {
        const __nv_bfloat162 h2 = __floats2bfloat162_rn(o[2 * e] * inv, o[2 * e + 1] * inv);
        w[e] = *reinterpret_cast<const uint32_t*>(&h2);
      }
#pragma unroll
      for (int u = 0; u < CPT / 8; ++u)
        *reinterpret_cast<uint4*>(p.out + qt * p.o_st + head * p.o_sh + d0 + 8 * u) =
            make_uint4(w[4 * u], w[4 * u + 1], w[4 * u + 2], w[4 * u + 3]);
    } else {
      const int64_t sidx = qt * p.seg_st + head * p.seg_sh + split;
      if ((idx & 7) == 0) {
        p.segm_max[sidx] = Mr;
        p.segm_sum[sidx] = Lr;
      }
#pragma unroll
      for (int e = 0; e < CPT; ++e) p.segm_out[sidx * D + d0 + e] = o[e];
    }
  }
}

// Merge the split-KV partials of the requests that were split (same split count as the attention
// kernel, from the GPU lengths). One block per (request, q head, query token).
template <int D>
__global__ void sm90_split_reduce_kernel(__nv_bfloat16* __restrict__ out, const float* __restrict__ segm_out,
                                         const float* __restrict__ segm_max, const float* __restrict__ segm_sum,
                                         const int* __restrict__ cu_q, const int* __restrict__ seq_lens,
                                         int64_t o_st, int64_t o_sh, int64_t seg_st, int64_t seg_sh, int Smax,
                                         int qmax, int min_ch, int s_cap) {
  __shared__ float s_w[MAX_SEGMENTS];
  __shared__ float s_inv;
  const int seq = blockIdx.x, h = blockIdx.y, r = blockIdx.z, d = threadIdx.x;
  const int tok = cu_q[seq], qlen = cu_q[seq + 1] - tok;
  if (qlen > qmax || r >= qlen) return;
  const int S = num_splits((seq_lens[seq] + CHUNK - 1) / CHUNK, Smax, min_ch, s_cap);
  if (S == 1) return;  // written by the attention kernel
  const int64_t base = (tok + r) * seg_st + h * seg_sh;
  if (d < 32) {
    float M = -1e30f;
    for (int s = d; s < S; s += 32) M = fmaxf(M, segm_max[base + s]);
#pragma unroll
    for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, o));
    float den = 0.f;
    for (int s = d; s < S; s += 32) {
      const float w = exp2f(segm_max[base + s] - M);
      s_w[s] = w;
      den += w * segm_sum[base + s];
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) den += __shfl_xor_sync(0xffffffff, den, o);
    if (d == 0) s_inv = 1.f / fmaxf(den, 1e-30f);
  }
  __syncthreads();
  float num = 0.f;
#pragma unroll 8
  for (int s = 0; s < S; ++s) num += s_w[s] * segm_out[(base + s) * D + d];
  out[(tok + r) * o_st + h * o_sh + d] = __float2bfloat16(num * s_inv);
}

// ---------------------------------------------------------------- host side
PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void* f = nullptr;
    cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &q);
#else
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &f, cudaEnableDefault, &q);
#endif
    TORCH_CHECK(f != nullptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled not available");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(f);
  }
  return fn;
}

// 4-D map over a [num_blocks, block, H, D] int8 view (any strides, D contiguous); a box is 16 tokens
// of one head. Cached per (pointer, shape, strides): one per layer and K/V in a vLLM run.
// L2 promotion: a box row is 128 bytes of one head, rows 512+ bytes apart (one token of all kv heads, or
// K and V interleaved), so the 256B promotion fetched lines another CTA may never use (ncu: +33% DRAM bytes).
const CUtensorMap& tensor_map(const torch::Tensor& c, int l2) {
  using Key = std::tuple<uintptr_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int>;
  static std::map<Key, CUtensorMap> cache;
  const Key key{reinterpret_cast<uintptr_t>(c.data_ptr()), c.size(0), c.size(1), c.size(2), c.size(3),
                c.stride(0), c.stride(1), c.stride(2), l2};
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  const int D = c.size(3);
  CUtensorMap m;
  cuuint64_t dims[4] = {static_cast<cuuint64_t>(D), static_cast<cuuint64_t>(c.size(2)),
                        static_cast<cuuint64_t>(c.size(1)), static_cast<cuuint64_t>(c.size(0))};
  cuuint64_t strides[3] = {static_cast<cuuint64_t>(c.stride(2)), static_cast<cuuint64_t>(c.stride(1)),
                           static_cast<cuuint64_t>(c.stride(0))};
  cuuint32_t box[4] = {static_cast<cuuint32_t>(D), 1, 16, 1};
  cuuint32_t estr[4] = {1, 1, 1, 1};
  const CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4, c.data_ptr(), dims, strides, box, estr,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE,
                                 D == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B,
                                 l2 == 1   ? CU_TENSOR_MAP_L2_PROMOTION_NONE
                                 : l2 == 2 ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B
                                           : CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(r), " (strides ", c.stride(0),
              ", ", c.stride(1), ", ", c.stride(2), ")");
  return cache.emplace(key, m).first->second;
}

template <int D, int NC, int NST, bool WG, int MINB>
void launch_cfg(const Params& prm, const CUtensorMap& tk, const CUtensorMap& tv, dim3 grid, bool pk, bool pv,
                bool carve, bool qg, cudaStream_t stream) {
  constexpr size_t smem = Geo<D, NC, NST>::SMEM;
  auto go = [&](auto kernel) {
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    // the default carveout is 168 KB: two 12-stage CTAs (~107 KB each) need the full 228 KB
    if (carve) cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    kernel<<<grid, (NC + 1) * 32, smem, stream>>>(tk, tv, prm);
  };
  if (qg) {
    TORCH_CHECK(!WG && pk && pv, "q groups: mma.sync variants with per-channel K and V scales only");
    if constexpr (!WG) go(sm90_attn_kernel<D, NC, NST, true, true, false, MINB, true>);
  } else if (pk && pv) go(sm90_attn_kernel<D, NC, NST, true, true, WG, MINB, false>);
  else if (pk) go(sm90_attn_kernel<D, NC, NST, true, false, WG, MINB, false>);
  else if (pv) go(sm90_attn_kernel<D, NC, NST, false, true, WG, MINB, false>);
  else go(sm90_attn_kernel<D, NC, NST, false, false, WG, MINB, false>);
}

}  // namespace

// cfg = variant + 10 * l2. variant: 0 = 4 consumer warps x 8 stages (2 CTAs/SM by registers), 1 = 8 x 16,
// 2 = wgmma QK (8 warps, 16 stages), 3 = as 0 with registers capped for 3 CTAs/SM, 4 = as 0 with 12 stages
// (3 per consumer warp). l2: TMA L2 promotion, 0 = 128B, 1 = none, 2 = 256B. waves (hundreds): split cap, 0 = none.
// thousands digit 1: full shared-memory carveout (always on for variant 4).
void int8_decode_attention_sm90(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor out,
                                torch::Tensor cu_q, torch::Tensor seq_lens, torch::Tensor block_table,
                                torch::Tensor ks, torch::Tensor vs, double softmax_scale,
                                c10::optional<torch::Tensor> segm_out, c10::optional<torch::Tensor> segm_max,
                                c10::optional<torch::Tensor> segm_sum, int64_t max_query_len, int64_t qmax,
                                int64_t cfg, int64_t min_ch, int64_t q_group) {
  const int num_seqs = cu_q.size(0) - 1, Hq = q.size(1), Hkv = kc.size(2), G = Hq / Hkv, D = q.size(2);
  TORCH_CHECK(D == kc.size(3) && kc.stride(3) == 1 && vc.stride(3) == 1 && q.stride(2) == 1, "layout");
  TORCH_CHECK(D == 128 || D == 64, "head_dim must be 64 or 128");
  TORCH_CHECK(q_group == 0 || q_group == 32, "q_group: 0 (one q scale per row) or 32");
  const bool qg = q_group == 32;
  const int bs = kc.size(1);
  TORCH_CHECK(bs >= 16 && (bs & (bs - 1)) == 0, "block_size must be a power of two >= 16");
  if (num_seqs == 0) return;
  int lbs = 0;
  while ((1 << lbs) < bs) ++lbs;
  const bool split = segm_max.has_value();
  const int Smax = split ? segm_max->size(2) : 1;
  TORCH_CHECK(Smax <= MAX_SEGMENTS, "at most ", MAX_SEGMENTS, " split-KV segments");
  const int qm = static_cast<int>(std::min(max_query_len, qmax));
  const int mtiles = (G * qm + 15) / 16;
  const int variant = cfg % 10, l2 = cfg / 10 % 10, waves = cfg / 100 % 10;
  const bool carve = cfg / 1000 % 10 == 1 || variant == 4;
  const bool wg = variant == 2;
  const int NC = (variant == 0 || variant == 3 || variant == 4) ? 4 : 8;
  static const int num_sms = [] {
    int dev = 0, n = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    return n;
  }();
  int MT;
  if (wg) {
    MT = 4;  // one warpgroup = one 64-row tile
  } else {
    // Share the stages among as many m tiles as possible (each chunk is read once for all of them),
    // but not below ~2 CTAs per SM: a small batch needs the parallelism more than the reuse.
    MT = 1;
    while (MT < mtiles && MT < NC) MT <<= 1;
    while (MT > 1 && static_cast<int64_t>(num_seqs) * Hkv * Smax * ((mtiles + MT - 1) / MT) < 2 * num_sms) MT >>= 1;
  }
  const int mgroups = (mtiles + MT - 1) / MT;
  Params prm;
  prm.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
  prm.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  prm.segm_out = split ? segm_out->data_ptr<float>() : nullptr;
  prm.segm_max = split ? segm_max->data_ptr<float>() : nullptr;
  prm.segm_sum = split ? segm_sum->data_ptr<float>() : nullptr;
  prm.cu_q = cu_q.data_ptr<int>();
  prm.seq_lens = seq_lens.data_ptr<int>();
  prm.block_table = block_table.data_ptr<int>();
  prm.ks = ks.data_ptr<float>();
  prm.vs = vs.data_ptr<float>();
  prm.sm_scale_log2 = static_cast<float>(softmax_scale * 1.4426950408889634);
  prm.q_st = q.stride(0);
  prm.q_sh = q.stride(1);
  prm.o_st = out.stride(0);
  prm.o_sh = out.stride(1);
  prm.seg_st = split ? segm_max->stride(0) : 0;
  prm.seg_sh = split ? segm_max->stride(1) : 0;
  prm.bt_stride = block_table.stride(0);
  prm.block_size = bs;
  prm.lbs = lbs;
  prm.G = G;
  prm.Smax = Smax;
  prm.qmax = static_cast<int>(qmax);
  prm.MT = MT;
  prm.min_ch = static_cast<int>(std::max<int64_t>(1, min_ch));
  // waves > 0: the most splits that keep the grid within waves x (2 CTAs per SM, the register limit),
  // so the last wave is not a mostly idle partial one (ncu at 32 x 4k: 2.4 waves ran as 3)
  const int64_t base_ctas = static_cast<int64_t>(num_seqs) * Hkv * mgroups;
  prm.s_cap = waves == 0 ? MAX_SEGMENTS : static_cast<int>(std::max<int64_t>(1, waves * 2 * num_sms / base_ctas));
  const CUtensorMap& tk = tensor_map(kc, l2);
  const CUtensorMap& tv = tensor_map(vc, l2);
  const bool pk = ks.size(-1) > 1, pv = vs.size(-1) > 1;
  auto stream = c10::cuda::getCurrentCUDAStream();
  dim3 grid(num_seqs, Hkv, Smax * mgroups);
  if (D == 128) {
    if (variant == 0) launch_cfg<128, 4, 8, false, 2>(prm, tk, tv, grid, pk, pv, carve, qg, stream);
    else if (variant == 1) launch_cfg<128, 8, 16, false, 1>(prm, tk, tv, grid, pk, pv, carve, qg, stream);
    else if (variant == 2) launch_cfg<128, 8, 16, true, 1>(prm, tk, tv, grid, pk, pv, carve, qg, stream);
    else if (variant == 3) launch_cfg<128, 4, 8, false, 3>(prm, tk, tv, grid, pk, pv, carve, qg, stream);
    else launch_cfg<128, 4, 12, false, 2>(prm, tk, tv, grid, pk, pv, carve, qg, stream);
  } else {
    if (variant == 0) launch_cfg<64, 4, 8, false, 2>(prm, tk, tv, grid, pk, pv, carve, qg, stream);
    else if (variant == 1) launch_cfg<64, 8, 16, false, 1>(prm, tk, tv, grid, pk, pv, carve, qg, stream);
    else if (variant == 2) launch_cfg<64, 8, 16, true, 1>(prm, tk, tv, grid, pk, pv, carve, qg, stream);
    else if (variant == 3) launch_cfg<64, 4, 8, false, 3>(prm, tk, tv, grid, pk, pv, carve, qg, stream);
    else launch_cfg<64, 4, 12, false, 2>(prm, tk, tv, grid, pk, pv, carve, qg, stream);
  }
  if (split) {
    auto red = D == 128 ? sm90_split_reduce_kernel<128> : sm90_split_reduce_kernel<64>;
    red<<<dim3(num_seqs, Hq, qm), D, 0, stream>>>(prm.out, prm.segm_out, prm.segm_max, prm.segm_sum, prm.cu_q,
                                                   prm.seq_lens, prm.o_st, prm.o_sh, prm.seg_st, prm.seg_sh, Smax,
                                                   prm.qmax, prm.min_ch, prm.s_cap);
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  namespace py = pybind11;
  m.def("int8_decode_attention", &int8_decode_attention_sm90,
        "INT8 paged attention for short queries on Hopper (TMA + warp specialization)", py::arg("q"), py::arg("kc"), py::arg("vc"), py::arg("out"), py::arg("cu_q"), py::arg("seq_lens"), py::arg("block_table"), py::arg("ks"), py::arg("vs"), py::arg("softmax_scale"), py::arg("segm_out"), py::arg("segm_max"), py::arg("segm_sum"), py::arg("max_query_len"), py::arg("qmax"), py::arg("cfg"), py::arg("min_ch"),
        py::arg("q_group") = 0);
}
