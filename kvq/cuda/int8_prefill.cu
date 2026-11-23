// Long-query (prefill, chunked prefill) attention straight on the INT8 paged cache.
//
// Replaces "dequantize the request's pages into a temporary bf16 cache, then FlashAttention": no
// temporary pages, the int8 K/V are read once per CTA tile. Requests with at most qmin query tokens
// are left to the decode kernel (kvq/cuda/int8_kv.cu); a work list built on the host names the
// (request, row block) pairs of the long ones.
//
// Rows. As in the decode kernel, the q_len x G (token, q head) pairs of one kv head are rows
// R = t * G + h; a CTA of NW warps owns BM = 16 * NW consecutive rows, one 16-row m tile per warp,
// so the G q heads of a kv head share every K/V tile (GQA packing). Row R sees keys
// n < L - q_len + 1 + t (causal, with the cached prefix of a chunked prefill in front).
//
// Data movement per 64-key tile: every thread issues cp.async copies of the int8 K and V rows into a
// 2-stage ring (a token's K and V are adjacent 2*D bytes of the page), the next tile is in flight
// while this one is computed; V (and K for the f16 QK variant) is converted once per tile to fp16 in
// shared memory (exact: |v| <= 127) for all warps, so the PV operand comes with ldmatrix.trans.
//
// Numerics (QK_I8 = true, the default): q' = q * s_k[kvh, :] quantized per row (token, q head) like
// the decode kernel, QK on int8 tensor cores (mma.m16n8k32.s8, int32 accumulate); online softmax in
// fp32; P is NOT quantized: it goes to the PV mma as fp16 (m16n8k16, fp32 accumulate) against the
// exact int8 V values, s_v applied at the end. QG = true (with QK_I8) quantizes q' with one scale per
// (row, 32-channel group) instead (q_gran "group32"): each group is one k-step of the QK mma, and the score
// is sum_s r_s * (group s's int32 sum), evaluated with one FFMA per group (see QG_MAGIC). QK_I8 = false keeps
// q' in fp16 (normalized per row) and runs QK as an fp16 mma on the int8 K values too.
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace {

constexpr int BN = 64;  // keys per tile
constexpr float RESCALE_T = 8.f;  // log2 headroom before the running max (and O) is rescaled

template <int D, int NW, int MT>
struct PGeom {
  static constexpr int BM = 16 * NW * MT;         // rows per CTA (MT m tiles of 16 rows per warp)
  static constexpr int NT = 32 * NW;              // threads
  static constexpr int K8ROW = D + 16;            // int8 smem row stride (bytes): ldmatrix conflict free
  static constexpr int H16ROW = D + 8;            // fp16 smem row stride (halves)
  static constexpr int SEGS = D / 16;             // 16-byte segments of an int8 row
  static constexpr int STAGE = BN * K8ROW;        // one int8 K or V tile
  static constexpr int TILE16 = BN * H16ROW * 2;  // one fp16 tile (bytes)
  static constexpr int CPT = D / 8;               // q prologue: channels per thread (8 threads a row)
  static constexpr int KS8 = D / 32;              // int8 QK k-steps (32 channels)
  static constexpr int KS16 = D / 16;             // fp16 QK k-steps (16 channels)
  static constexpr int NJ = BN / 8;               // QK n-tiles (8 keys)
  static constexpr int NV = D / 8;                // PV n-tiles (8 channels)
  static constexpr int KU = BN / 16;              // PV k-steps (16 keys)
  static constexpr int QST8 = BM * K8ROW;         // q staging, int8
  static constexpr int QST16 = BM * H16ROW * 2;   // q staging, fp16
  static constexpr int NST = 3;                   // int8 K/V ring stages
  // [K8 x NST][V8 x NST][fp16 V x 2 (+ fp16 K x 2)]; the q staging aliases the fp16 buffers
  static constexpr size_t smem(bool i8) {
    const int tiles = (i8 ? 2 : 4) * TILE16;
    const int qst = i8 ? QST8 : QST16;
    return size_t(2 * NST * STAGE) + size_t(tiles > qst ? tiles : qst);
  }
};

__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// D = A * B + C with C in other registers (QG: the first k-step adds the QG_MAGIC offset, no init moves)
__device__ __forceinline__ void mma_s8_c(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                         const int (&c)[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%10,%11,%12,%13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  const int n = valid ? 16 : 0;  // src-size 0 -> zero fill
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }

__device__ __forceinline__ int8_t sat_i8(float x) {
  int v = __float2int_rn(x);  // round half to even, like torch.round
  return static_cast<int8_t>(max(-127, min(127, v)));
}

__device__ __forceinline__ uint32_t pack4(int a, int b, int c, int d) {
  return (a & 0xff) | ((b & 0xff) << 8) | ((c & 0xff) << 16) | (static_cast<uint32_t>(d & 0xff) << 24);
}

__device__ __forceinline__ uint32_t h2_bits(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// 4 int8 -> 2 x half2, exact: put (x + 128) in the mantissa of 1024 and subtract 1152.
__device__ __forceinline__ void i8x4_to_h2x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
  w ^= 0x80808080u;
  uint32_t a = __byte_perm(w, 0x64646464u, 0x4140);  // bytes w0, 0x64, w1, 0x64
  uint32_t b = __byte_perm(w, 0x64646464u, 0x4342);  // bytes w2, 0x64, w3, 0x64
  const __half2 m = __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));  // 1152
  const __half2 ha = __hsub2(*reinterpret_cast<const __half2*>(&a), m);
  const __half2 hb = __hsub2(*reinterpret_cast<const __half2*>(&b), m);
  lo = *reinterpret_cast<const uint32_t*>(&ha);
  hi = *reinterpret_cast<const uint32_t*>(&hb);
}

// int32 -> float for |x| < 2^22 with two full-rate ops (the QK sums are at most D * 127 * 127).
__device__ __forceinline__ float i2f_small(int x) { return __int_as_float(0x4B400000 + x) - 12582912.f; }
// QG: the QK accumulators start at QG_MAGIC (the C operand of the first k-step's mma), so after k-step s their
// bits are the exact float F_s = M + (sum of groups 0..s), M = 1.5 * 2^23 (|sum| <= D * 127 * 127 < 2^22).
// The score sum_s r_s (F_s - F_{s-1}) (F_{-1} = M) is regrouped (Abel summation) as
//   sum_{s < K-1} F_s (r_s - r_{s+1}) + F_{K-1} r_{K-1} - r_0 M,
// one FFMA per group with per-row coefficients, instead of an FADD (the group's sum) and an FFMA. The terms are
// ~M * r, so fp32 rounds each to about r: an error of a few units of the integer sum, against an int8
// rounding noise of ~100 units per group (the exact two-op form measured 1.33x slower: the FP32 pipe).
constexpr int QG_MAGIC = 0x4B400000;
constexpr float QG_MAGIC_F = 12582912.f;

// fast 2^x (ex2.approx.ftz: 2^-inf = 0), as FlashAttention's exp2f under --use_fast_math
__device__ __forceinline__ float fexp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

template <int D, int NW, int MT, bool QK_I8, bool QG>
__global__ void __launch_bounds__(NW * 32)
    int8_prefill_kernel(const __nv_bfloat16* __restrict__ q, const int8_t* __restrict__ kc,
                        const int8_t* __restrict__ vc, __nv_bfloat16* __restrict__ out,
                        const int* __restrict__ cu_q, const int* __restrict__ seq_lens,
                        const int* __restrict__ block_table, const int* __restrict__ work,
                        const float* __restrict__ ks, const float* __restrict__ vs, float sm_scale_log2,
                        int64_t q_st, int64_t q_sh, int64_t o_st, int64_t o_sh, int64_t k_sb, int64_t k_sn,
                        int64_t k_sh, int64_t v_sb, int64_t v_sn, int64_t v_sh, int bt_stride, int block_size,
                        int lbs, int G, int qmin) {
  using Gm = PGeom<D, NW, MT>;
  constexpr int BM = Gm::BM, NT = Gm::NT, K8ROW = Gm::K8ROW, H16ROW = Gm::H16ROW, SEGS = Gm::SEGS;
  constexpr int STAGE = Gm::STAGE, CPT = Gm::CPT, KS8 = Gm::KS8, KS16 = Gm::KS16, NV = Gm::NV;
  constexpr int WR = 16 * MT;                     // rows per warp (MT m tiles)
  constexpr int SUB = 32, NJS = SUB / 8, KUS = SUB / 16;  // a tile is consumed in 32-key sub-chunks
  static_assert(QK_I8 || !QG, "q groups are an int8 QK option");
  extern __shared__ __align__(16) char smem_raw[];
  __shared__ float s_qscale[QG ? KS8 * BM : BM];  // QG: group s of row r at s * BM + r
  constexpr int NST = Gm::NST, T16 = BN * H16ROW;     // T16: halves of one fp16 tile
  int8_t* sK8 = reinterpret_cast<int8_t*>(smem_raw);  // NST stages
  int8_t* sV8 = sK8 + NST * STAGE;                     // NST stages
  char* region = reinterpret_cast<char*>(sV8 + NST * STAGE);
  __half* sV16 = reinterpret_cast<__half*>(region);    // 2 buffers of BN x H16ROW
  __half* sK16 = sV16 + 2 * T16;                       // fp16 QK only: 2 buffers
  // q staging aliases region (used before the key loop only)

  const int kvh = blockIdx.x;
  const int req = work[2 * blockIdx.y], mb = work[2 * blockIdx.y + 1];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int tok0 = cu_q[req], qlen = cu_q[req + 1] - tok0;
  const int R0 = mb * BM;
  if (qlen <= qmin || R0 >= qlen * G) return;
  const int L = seq_lens[req];
  const int t_last = min(qlen - 1, (R0 + BM - 1) / G);
  const int kend = L - qlen + 1 + t_last;  // keys [0, kend) are seen by some row of this CTA
  const int ntiles = (kend + BN - 1) / BN;
  const int* bt = block_table + static_cast<int64_t>(req) * bt_stride;

  // cp.async of key tile `tile` into stage st: thread i copies 16-byte segments i, i + NT, ... of the
  // tile's BN tokens x (K row, V row); consecutive threads read consecutive bytes of a token's K|V.
  // NT is a multiple of 2 * SEGS, so a thread always copies the same segment (K or V, same 16 bytes)
  // of tokens tau0, tau0 + TSTEP, ...: the source base, strides and smem offsets are fixed per thread.
  static_assert(NT % (2 * SEGS) == 0, "a thread keeps one segment");
  constexpr int TSTEP = NT / (2 * SEGS), NCOPY = BN / TSTEP;
  const int seg = threadIdx.x % (2 * SEGS), tau0 = threadIdx.x / (2 * SEGS);
  const bool seg_k = seg < SEGS;
  const int8_t* src0 = seg_k ? kc + kvh * k_sh + 16 * seg : vc + kvh * v_sh + 16 * (seg - SEGS);
  const int64_t src_sb = seg_k ? k_sb : v_sb;
  const int src_sn = static_cast<int>(seg_k ? k_sn : v_sn);
  const unsigned dst0 = static_cast<unsigned>(
      __cvta_generic_to_shared((seg_k ? sK8 : sV8) + tau0 * K8ROW + 16 * (seg_k ? seg : seg - SEGS)));
  const int bmask = block_size - 1;
  auto issue = [&](int tile, int st) {
    const unsigned dst = dst0 + st * STAGE;
    const int n0 = tile * BN + tau0;
#pragma unroll
    for (int j = 0; j < NCOPY; ++j) {
      const int n = n0 + j * TSTEP;
      const bool ok = n < L;
      const int page = ok ? __ldg(bt + (n >> lbs)) : 0;
      const int8_t* src = src0 + page * src_sb + (n & bmask) * src_sn;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst + j * TSTEP * K8ROW), "l"(src),
                   "r"(ok ? 16 : 0));
    }
    cp_async_commit();
  };
  if (ntiles > 0) issue(0, 0);  // in flight during the q prologue
  if (ntiles > 1) issue(1, 1);

  // ---- q prologue: fold s_k (per channel) into q, scale per row; 8 threads per row ----
#pragma unroll
  for (int pass = 0; pass < BM / (NT / 8); ++pass) {
    const int row = pass * (NT / 8) + (threadIdx.x >> 3), d0 = (threadIdx.x & 7) * CPT;
    const int R = R0 + row, rt = R / G, rh = R % G;
    float x[CPT], amax = 0.f;
    if (rt < qlen) {
      const __nv_bfloat16* qp = q + (tok0 + rt) * q_st + (kvh * G + rh) * q_sh + d0;
#pragma unroll
      for (int u = 0; u < CPT / 8; ++u) {
        const uint4 raw = *reinterpret_cast<const uint4*>(qp + 8 * u);
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
        for (int e = 0; e < 8; ++e) x[8 * u + e] = __bfloat162float(b[e]) * ks[kvh * D + d0 + 8 * u + e];
      }
    } else {
#pragma unroll
      for (int e = 0; e < CPT; ++e) x[e] = 0.f;
    }
#pragma unroll
    for (int e = 0; e < CPT; ++e) amax = fmaxf(amax, fabsf(x[e]));
    // QG: a 32-channel group is the CPT-channel pieces of 32 / CPT neighbouring threads
    constexpr int TPG = 32 / CPT;
    static_assert(32 % CPT == 0, "a thread's channels stay inside one group");
#pragma unroll
    for (int o = 1; o < (QG ? TPG : 8); o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    if constexpr (QK_I8) {
      const float s = fmaxf(amax / 127.f, 1e-8f);
      int8_t* dst = reinterpret_cast<int8_t*>(region) + row * K8ROW + d0;
#pragma unroll
      for (int k = 0; k < CPT / 4; ++k)
        reinterpret_cast<uint32_t*>(dst)[k] =
            pack4(sat_i8(__fdiv_rn(x[4 * k], s)), sat_i8(__fdiv_rn(x[4 * k + 1], s)),
                  sat_i8(__fdiv_rn(x[4 * k + 2], s)), sat_i8(__fdiv_rn(x[4 * k + 3], s)));
      if constexpr (QG) {
        if ((threadIdx.x & (TPG - 1)) == 0) s_qscale[(d0 / 32) * BM + row] = s * sm_scale_log2;
      } else if ((threadIdx.x & 7) == 0) {
        s_qscale[row] = s * sm_scale_log2;
      }
    } else {
      const float s = fmaxf(amax, 1e-20f), inv = 1.f / s;
      __half* dst = reinterpret_cast<__half*>(region) + row * H16ROW + d0;
#pragma unroll
      for (int k = 0; k < CPT / 2; ++k) reinterpret_cast<uint32_t*>(dst)[k] = h2_bits(x[2 * k] * inv, x[2 * k + 1] * inv);
      if ((threadIdx.x & 7) == 0) s_qscale[row] = s * sm_scale_log2;
    }
  }
  __syncthreads();
  uint32_t a8[MT][QK_I8 ? KS8 : 1][4];
  uint32_t a16[MT][QK_I8 ? 1 : KS16][4];
  float rs0[MT], rs1[MT];                      // row scales (QG: 1, the group scales are applied in QK)
  float gc0[MT][QG ? KS8 : 1], gc1[MT][QG ? KS8 : 1];  // QG: Abel coefficients r_s - r_{s+1} (last: r_{K-1})
  float gb0[MT], gb1[MT];                              // QG: -r_0 * M
  int lim0[MT], lim1[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int wr = warp * WR + mt * 16;  // first row of this m tile inside the CTA
    if constexpr (QK_I8) {
      const int8_t* sq = reinterpret_cast<const int8_t*>(region) + wr * K8ROW;
#pragma unroll
      for (int s = 0; s < KS8; ++s) {
        a8[mt][s][0] = *reinterpret_cast<const uint32_t*>(&sq[g * K8ROW + 32 * s + 4 * t]);
        a8[mt][s][1] = *reinterpret_cast<const uint32_t*>(&sq[(g + 8) * K8ROW + 32 * s + 4 * t]);
        a8[mt][s][2] = *reinterpret_cast<const uint32_t*>(&sq[g * K8ROW + 32 * s + 16 + 4 * t]);
        a8[mt][s][3] = *reinterpret_cast<const uint32_t*>(&sq[(g + 8) * K8ROW + 32 * s + 16 + 4 * t]);
      }
    } else {
      const __half* sq = reinterpret_cast<const __half*>(region) + wr * H16ROW;
#pragma unroll
      for (int s = 0; s < KS16; ++s)
        ldsm_x4(a16[mt][s], sq + ((lane & 7) + 8 * ((lane >> 3) & 1)) * H16ROW + 16 * s + 8 * (lane >> 4));
    }
    if constexpr (QG) {
      rs0[mt] = rs1[mt] = 1.f;
#pragma unroll
      for (int s = 0; s < KS8; ++s) {
        const float n0 = s + 1 < KS8 ? s_qscale[(s + 1) * BM + wr + g] : 0.f;
        const float n1 = s + 1 < KS8 ? s_qscale[(s + 1) * BM + wr + g + 8] : 0.f;
        gc0[mt][s] = s_qscale[s * BM + wr + g] - n0;
        gc1[mt][s] = s_qscale[s * BM + wr + g + 8] - n1;
      }
      gb0[mt] = -s_qscale[wr + g] * QG_MAGIC_F;
      gb1[mt] = -s_qscale[wr + g + 8] * QG_MAGIC_F;
    } else {
      rs0[mt] = s_qscale[wr + g];
      rs1[mt] = s_qscale[wr + g + 8];
    }
    // causal key limits of this thread's two rows (rows past the last token: 0, never written)
    const int rt0 = (R0 + wr + g) / G, rt1 = (R0 + wr + g + 8) / G;
    lim0[mt] = rt0 < qlen ? L - qlen + 1 + rt0 : 0;
    lim1[mt] = rt1 < qlen ? L - qlen + 1 + rt1 : 0;
  }
  // the warp's key range: no row needs keys past wmax; rows' limits are all >= wmin
  const int wfirst = (R0 + warp * WR) / G, wlast = (R0 + warp * WR + WR - 1) / G;
  const int wmax = wfirst < qlen ? L - qlen + 1 + min(wlast, qlen - 1) : 0;
  const int wmin = wlast < qlen ? L - qlen + 1 + wfirst : 0;
  __syncthreads();  // q staging (region) is reused by the fp16 tiles below

  float m0[MT], m1[MT], l0[MT], l1[MT];
  float acc[MT][NV][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    m0[mt] = m1[mt] = -1e30f;
    l0[mt] = l1[mt] = 0.f;
#pragma unroll
    for (int j = 0; j < NV; ++j) acc[mt][j][0] = acc[mt][j][1] = acc[mt][j][2] = acc[mt][j][3] = 0.f;
  }
  const __half* v16l = sV16 + ((lane & 7) + 8 * ((lane >> 3) & 1)) * H16ROW + 8 * (lane >> 4);

  // V (and K for fp16 QK) of the int8 stage st -> fp16 buffer b, shared by all warps
  auto convert = [&](int st, int b) {
    const int8_t* v8 = sV8 + st * STAGE;
    const int8_t* k8 = sK8 + st * STAGE;
#pragma unroll
    for (int k = 0; k < BN * SEGS / NT; ++k) {
      const int c = threadIdx.x + k * NT, r = c / SEGS, col = (c % SEGS) * 16;
      uint4 w = *reinterpret_cast<const uint4*>(v8 + r * K8ROW + col);
      uint4 o0, o1;
      i8x4_to_h2x2(w.x, o0.x, o0.y);
      i8x4_to_h2x2(w.y, o0.z, o0.w);
      i8x4_to_h2x2(w.z, o1.x, o1.y);
      i8x4_to_h2x2(w.w, o1.z, o1.w);
      uint4* dst = reinterpret_cast<uint4*>(sV16 + b * T16 + r * H16ROW + col);
      dst[0] = o0;
      dst[1] = o1;
      if constexpr (!QK_I8) {
        w = *reinterpret_cast<const uint4*>(k8 + r * K8ROW + col);
        i8x4_to_h2x2(w.x, o0.x, o0.y);
        i8x4_to_h2x2(w.y, o0.z, o0.w);
        i8x4_to_h2x2(w.z, o1.x, o1.y);
        i8x4_to_h2x2(w.w, o1.z, o1.w);
        uint4* dk = reinterpret_cast<uint4*>(sK16 + b * T16 + r * H16ROW + col);
        dk[0] = o0;
        dk[1] = o1;
      }
    }
  };
  // Pipeline: tile it+2 is being copied and tile it+1 converted while tile it is computed, with one
  // barrier per tile. Before the loop: tiles 0 and 1 are in flight; tile 0 is converted here.
  if (ntiles > 0) {
    if (ntiles > 1) asm volatile("cp.async.wait_group 1;\n" ::);
    else cp_async_wait_all();
    __syncthreads();
    convert(0, 0);
  }

  for (int it = 0; it < ntiles; ++it) {
    const int st = it % NST, buf = it & 1;
    cp_async_wait_all();  // this thread's copies of tile it+1
    // all copies of tile it+1 visible; fp16 tile `it` complete; every read of buffer (it+1)&1 (tile
    // it-1) and of int8 stage (it+2)%NST (tile it-1) is done
    __syncthreads();
    if (it + 2 < ntiles) issue(it + 2, (it + 2) % NST);
    if (it + 1 < ntiles) convert((it + 1) % NST, buf ^ 1);
    const int8_t* k8 = sK8 + st * STAGE;
    const __half* v16 = v16l + buf * T16;
    const __half* k16 = sK16 + buf * T16;
#pragma unroll
    for (int sub = 0; sub < BN / SUB; ++sub) {
      const int kbase = it * BN + sub * SUB;
      if (kbase >= wmax) break;  // warp-uniform: no row of this warp sees these keys (nor later ones)
      const bool masked = kbase + SUB > wmin;
      // ---- QK: every K fragment feeds the MT m tiles ----
      float p0[MT][2 * NJS], p1[MT][2 * NJS];
      int ci[QK_I8 && !QG ? MT : 1][NJS][4];
      float cf[QK_I8 && !QG ? 1 : MT][NJS][4];  // fp16 QK, or QG: the scaled scores
#pragma unroll
      for (int j = 0; j < NJS; ++j) {
        if constexpr (QG) {
          constexpr int magic[4] = {QG_MAGIC, QG_MAGIC, QG_MAGIC, QG_MAGIC};
          int gi[MT][4];
          // after the mma of k-step s: score += F_s * c_s (the first one also adds -r_0 M)
          auto take = [&](int mt, int s) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float c = e < 2 ? gc0[mt][s] : gc1[mt][s];
              const float base = s == 0 ? (e < 2 ? gb0[mt] : gb1[mt]) : cf[mt][j][e];
              cf[mt][j][e] = fmaf(__int_as_float(gi[mt][e]), c, base);
            }
          };
#pragma unroll
          for (int s2 = 0; s2 < KS8 / 2; ++s2) {
            uint32_t b[4];
            ldsm_x4(b, k8 + (sub * SUB + 8 * j + (lane & 7)) * K8ROW + 64 * s2 + 16 * (lane >> 3));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              if (s2 == 0) mma_s8_c(gi[mt], a8[mt][0], b[0], b[1], magic);
              else mma_s8(gi[mt], a8[mt][2 * s2], b[0], b[1]);
              take(mt, 2 * s2);
              mma_s8(gi[mt], a8[mt][2 * s2 + 1], b[2], b[3]);
              take(mt, 2 * s2 + 1);
            }
          }
        } else if constexpr (QK_I8) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) ci[mt][j][0] = ci[mt][j][1] = ci[mt][j][2] = ci[mt][j][3] = 0;
#pragma unroll
          for (int s2 = 0; s2 < KS8 / 2; ++s2) {
            uint32_t b[4];
            ldsm_x4(b, k8 + (sub * SUB + 8 * j + (lane & 7)) * K8ROW + 64 * s2 + 16 * (lane >> 3));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              mma_s8(ci[mt][j], a8[mt][2 * s2], b[0], b[1]);
              mma_s8(ci[mt][j], a8[mt][2 * s2 + 1], b[2], b[3]);
            }
          }
        } else {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) cf[mt][j][0] = cf[mt][j][1] = cf[mt][j][2] = cf[mt][j][3] = 0.f;
#pragma unroll
          for (int s2 = 0; s2 < KS16 / 2; ++s2) {
            uint32_t b[4];
            ldsm_x4(b, k16 + (sub * SUB + 8 * j + (lane & 7)) * H16ROW + 32 * s2 + 8 * (lane >> 3));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              mma_f16(cf[mt][j], a16[mt][2 * s2], b[0], b[1]);
              mma_f16(cf[mt][j], a16[mt][2 * s2 + 1], b[2], b[3]);
            }
          }
        }
      }
      // ---- online softmax (fp32; each row's 4 threads hold partial sums). Two copies of the code: the
      // causal mask only runs on sub-chunks that reach some row's limit (a warp-uniform branch). ----
      auto softmax = [&](auto mask_tag) {
      constexpr bool MASK = decltype(mask_tag)::value;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        // raw scores (int32 or fp32 accumulator) as floats; -inf past each row's causal limit
        float r0[2 * NJS], r1[2 * NJS];
#pragma unroll
        for (int j = 0; j < NJS; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            if constexpr (QK_I8 && !QG) {
              r0[2 * j + e] = i2f_small(ci[mt][j][e]);
              r1[2 * j + e] = i2f_small(ci[mt][j][2 + e]);
            } else {
              r0[2 * j + e] = cf[mt][j][e];
              r1[2 * j + e] = cf[mt][j][2 + e];
            }
            if constexpr (MASK) {
              const int n = kbase + 8 * j + 2 * t + e;
              if (n >= lim0[mt]) r0[2 * j + e] = -INFINITY;
              if (n >= lim1[mt]) r1[2 * j + e] = -INFINITY;
            }
          }
        float mx0 = r0[0], mx1 = r1[0];
#pragma unroll
        for (int i = 1; i < 2 * NJS; ++i) {
          mx0 = fmaxf(mx0, r0[i]);
          mx1 = fmaxf(mx1, r1[i]);
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        // Lazy rescaling: the running max m only moves when the new one exceeds it by more than RESCALE_T
        // (log2 units); until then P = 2^(s - m) <= 2^RESCALE_T, still exact enough in fp16 and fp32 l,
        // and O needs no rescale. (rs > 0, so the max of the raw scores gives the max of the scaled ones.)
        const float mx0s = mx0 * rs0[mt], mx1s = mx1 * rs1[mt];
        const float mn0 = mx0s > m0[mt] + RESCALE_T ? mx0s : m0[mt];
        const float mn1 = mx1s > m1[mt] + RESCALE_T ? mx1s : m1[mt];
        const float al0 = fexp2(m0[mt] - mn0), al1 = fexp2(m1[mt] - mn1);
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int i = 0; i < 2 * NJS; ++i) {
          p0[mt][i] = fexp2(fmaf(r0[i], rs0[mt], -mn0));
          p1[mt][i] = fexp2(fmaf(r1[i], rs1[mt], -mn1));
          ps0 += p0[mt][i];
          ps1 += p1[mt][i];
        }
        l0[mt] = l0[mt] * al0 + ps0;
        l1[mt] = l1[mt] * al1 + ps1;
        m0[mt] = mn0;
        m1[mt] = mn1;
        if (__any_sync(0xffffffff, al0 != 1.f || al1 != 1.f)) {  // some row max moved: rescale O
#pragma unroll
          for (int j = 0; j < NV; ++j) {
            acc[mt][j][0] *= al0;
            acc[mt][j][1] *= al0;
            acc[mt][j][2] *= al1;
            acc[mt][j][3] *= al1;
          }
        }
      }
      };
      if (masked) softmax(std::true_type{});
      else softmax(std::false_type{});
      // ---- PV: P (fp16, straight from the QK accumulator layout) x V (fp16 tile, ldmatrix.trans) ----
#pragma unroll
      for (int u = 0; u < KUS; ++u) {
        uint32_t pa[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          pa[mt][0] = h2_bits(p0[mt][4 * u], p0[mt][4 * u + 1]);
          pa[mt][1] = h2_bits(p1[mt][4 * u], p1[mt][4 * u + 1]);
          pa[mt][2] = h2_bits(p0[mt][4 * u + 2], p0[mt][4 * u + 3]);
          pa[mt][3] = h2_bits(p1[mt][4 * u + 2], p1[mt][4 * u + 3]);
        }
#pragma unroll
        for (int j2 = 0; j2 < NV / 2; ++j2) {
          uint32_t b[4];
          ldsm_x4_t(b, v16 + (sub * SUB + 16 * u) * H16ROW + 16 * j2);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma_f16(acc[mt][2 * j2], pa[mt], b[0], b[1]);
            mma_f16(acc[mt][2 * j2 + 1], pa[mt], b[2], b[3]);
          }
        }
      }
    }
  }

  // ---- epilogue: o = acc / l * s_v ----
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    float la = l0[mt], lb = l1[mt];
    la += __shfl_xor_sync(0xffffffff, la, 1);
    la += __shfl_xor_sync(0xffffffff, la, 2);
    lb += __shfl_xor_sync(0xffffffff, lb, 1);
    lb += __shfl_xor_sync(0xffffffff, lb, 2);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int R = R0 + warp * WR + mt * 16 + g + 8 * half, rt = R / G;
      if (rt >= qlen) continue;
      const float inv = 1.f / fmaxf(half ? lb : la, 1e-30f);
      __nv_bfloat16* op = out + (tok0 + rt) * o_st + (kvh * G + R % G) * o_sh;
#pragma unroll
      for (int j = 0; j < NV; ++j) {
        const int ch = 8 * j + 2 * t;
        const __nv_bfloat162 h = __floats2bfloat162_rn(acc[mt][j][2 * half] * inv * vs[kvh * D + ch],
                                                       acc[mt][j][2 * half + 1] * inv * vs[kvh * D + ch + 1]);
        *reinterpret_cast<__nv_bfloat162*>(op + ch) = h;
      }
    }
  }
}

template <typename F>
void with_head_dim(int64_t d, F&& f) {
  if (d == 128) f(std::integral_constant<int, 128>{});
  else if (d == 64) f(std::integral_constant<int, 64>{});
  else TORCH_CHECK(false, "head_dim must be 64 or 128, got ", d);
}

}  // namespace

// work: [n, 2] int32 (request, row block of BM = 16 * nw * mt rows), the long requests only.
// ks / vs: per-channel [Hkv, D] (per-head scales expanded by the caller).
void int8_prefill_attention(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor out,
                            torch::Tensor cu_q, torch::Tensor seq_lens, torch::Tensor block_table,
                            torch::Tensor work, torch::Tensor ks, torch::Tensor vs, double softmax_scale,
                            int64_t qmin, bool qk_i8, int64_t nw, int64_t mt, int64_t q_group) {
  const int Hq = q.size(1), Hkv = kc.size(2), G = Hq / Hkv, D = q.size(2);
  TORCH_CHECK(q.size(2) == kc.size(3) && kc.stride(3) == 1 && q.stride(2) == 1 && out.stride(2) == 1,
              "unsupported shape/layout");
  TORCH_CHECK(ks.size(0) == Hkv && ks.size(1) == D && vs.size(0) == Hkv && vs.size(1) == D && ks.is_contiguous() &&
                  vs.is_contiguous(), "per-channel scales [Hkv, D] expected");
  TORCH_CHECK(work.dim() == 2 && work.size(1) == 2 && work.is_contiguous(), "work [n, 2]");
  const int n = work.size(0);
  if (n == 0) return;
  TORCH_CHECK(n <= 65535, "too many row blocks: ", n);
  const int bs = kc.size(1);
  TORCH_CHECK(bs >= 16 && (bs & (bs - 1)) == 0, "block_size must be a power of two >= 16");
  int lbs = 0;
  while ((1 << lbs) < bs) ++lbs;
  const float sm_log2 = static_cast<float>(softmax_scale * 1.4426950408889634);
  auto stream = c10::cuda::getCurrentCUDAStream();
  dim3 grid(Hkv, n);
  auto launch = [&](auto kernel, size_t smem, int threads) {
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    kernel<<<grid, threads, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), kc.data_ptr<int8_t>(), vc.data_ptr<int8_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), cu_q.data_ptr<int>(), seq_lens.data_ptr<int>(),
        block_table.data_ptr<int>(), work.data_ptr<int>(), ks.data_ptr<float>(), vs.data_ptr<float>(), sm_log2,
        q.stride(0), q.stride(1), out.stride(0), out.stride(1), kc.stride(0), kc.stride(1), kc.stride(2),
        vc.stride(0), vc.stride(1), vc.stride(2), static_cast<int>(block_table.stride(0)), bs, lbs, G,
        static_cast<int>(qmin));
  };
  TORCH_CHECK((nw == 4 || nw == 8) && (mt == 1 || mt == 2), "nw must be 4 or 8, mt 1 or 2");
  TORCH_CHECK(q_group == 0 || (q_group == 32 && qk_i8), "q_group: 0 (one q scale per row) or 32 (int8 QK)");
  with_head_dim(D, [&](auto dt) {
    constexpr int DD = decltype(dt)::value;
#define KVQ_PREFILL(NW, MT)                                                                                   \
  if (nw == NW && mt == MT) {                                                                                \
    if (q_group) launch(int8_prefill_kernel<DD, NW, MT, true, true>, PGeom<DD, NW, MT>::smem(true), 32 * NW); \
    else if (qk_i8) launch(int8_prefill_kernel<DD, NW, MT, true, false>, PGeom<DD, NW, MT>::smem(true), 32 * NW); \
    else launch(int8_prefill_kernel<DD, NW, MT, false, false>, PGeom<DD, NW, MT>::smem(false), 32 * NW);   \
  }
    KVQ_PREFILL(4, 1) KVQ_PREFILL(4, 2) KVQ_PREFILL(8, 1) KVQ_PREFILL(8, 2)
#undef KVQ_PREFILL
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  namespace py = pybind11;
  m.def("int8_prefill_attention", &int8_prefill_attention, "long-query attention on the INT8 paged cache",
        py::arg("q"), py::arg("kc"), py::arg("vc"), py::arg("out"), py::arg("cu_q"), py::arg("seq_lens"),
        py::arg("block_table"), py::arg("work"), py::arg("ks"), py::arg("vs"), py::arg("softmax_scale"),
        py::arg("qmin"), py::arg("qk_i8"), py::arg("nw"), py::arg("mt"), py::arg("q_group") = 0);
}
