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
// exact int8 V values, s_v applied at the end. QK_I8 = false keeps q' in fp16 (normalized per row)
// and runs QK as an fp16 mma on the int8 K values too.
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace {

constexpr int BN = 64;  // keys per tile

template <int D, int NW>
struct PGeom {
  static constexpr int BM = 16 * NW;              // rows per CTA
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
  static constexpr size_t smem(bool i8) {
    const int tiles = i8 ? TILE16 : 2 * TILE16;
    const int qst = i8 ? QST8 : QST16;
    return size_t(4 * STAGE) + size_t(tiles > qst ? tiles : qst);
  }
};

__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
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

template <int D, int NW, bool QK_I8>
__global__ void __launch_bounds__(NW * 32)
    int8_prefill_kernel(const __nv_bfloat16* __restrict__ q, const int8_t* __restrict__ kc,
                        const int8_t* __restrict__ vc, __nv_bfloat16* __restrict__ out,
                        const int* __restrict__ cu_q, const int* __restrict__ seq_lens,
                        const int* __restrict__ block_table, const int* __restrict__ work,
                        const float* __restrict__ ks, const float* __restrict__ vs, float sm_scale_log2,
                        int64_t q_st, int64_t q_sh, int64_t o_st, int64_t o_sh, int64_t k_sb, int64_t k_sn,
                        int64_t k_sh, int64_t v_sb, int64_t v_sn, int64_t v_sh, int bt_stride, int block_size,
                        int lbs, int G, int qmin) {
  using Gm = PGeom<D, NW>;
  constexpr int BM = Gm::BM, NT = Gm::NT, K8ROW = Gm::K8ROW, H16ROW = Gm::H16ROW, SEGS = Gm::SEGS;
  constexpr int STAGE = Gm::STAGE, CPT = Gm::CPT, KS8 = Gm::KS8, KS16 = Gm::KS16, NJ = Gm::NJ, NV = Gm::NV;
  constexpr int KU = Gm::KU;
  extern __shared__ __align__(16) char smem_raw[];
  __shared__ float s_qscale[BM];
  int8_t* sK8 = reinterpret_cast<int8_t*>(smem_raw);  // 2 stages
  int8_t* sV8 = sK8 + 2 * STAGE;                       // 2 stages
  char* region = reinterpret_cast<char*>(sV8 + 2 * STAGE);
  __half* sV16 = reinterpret_cast<__half*>(region);    // BN x H16ROW
  __half* sK16 = sV16 + BN * H16ROW;                   // fp16 QK only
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
  auto issue = [&](int tile, int st) {
    int8_t* dk = sK8 + st * STAGE;
    int8_t* dv = sV8 + st * STAGE;
#pragma unroll
    for (int i = threadIdx.x; i < BN * 2 * SEGS; i += NT) {
      const int tau = i / (2 * SEGS), s = i % (2 * SEGS);
      const int n = tile * BN + tau;
      const bool ok = n < L;
      const int64_t page = ok ? bt[n >> lbs] : 0;
      const int off = n & (block_size - 1);
      if (s < SEGS)
        cp_async16(dk + tau * K8ROW + 16 * s, kc + page * k_sb + off * k_sn + kvh * k_sh + 16 * s, ok);
      else
        cp_async16(dv + tau * K8ROW + 16 * (s - SEGS),
                   vc + page * v_sb + off * v_sn + kvh * v_sh + 16 * (s - SEGS), ok);
    }
    cp_async_commit();
  };
  if (ntiles > 0) issue(0, 0);  // in flight during the q prologue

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
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    if constexpr (QK_I8) {
      const float s = fmaxf(amax / 127.f, 1e-8f);
      int8_t* dst = reinterpret_cast<int8_t*>(region) + row * K8ROW + d0;
#pragma unroll
      for (int k = 0; k < CPT / 4; ++k)
        reinterpret_cast<uint32_t*>(dst)[k] =
            pack4(sat_i8(__fdiv_rn(x[4 * k], s)), sat_i8(__fdiv_rn(x[4 * k + 1], s)),
                  sat_i8(__fdiv_rn(x[4 * k + 2], s)), sat_i8(__fdiv_rn(x[4 * k + 3], s)));
      if ((threadIdx.x & 7) == 0) s_qscale[row] = s * sm_scale_log2;
    } else {
      const float s = fmaxf(amax, 1e-20f), inv = 1.f / s;
      __half* dst = reinterpret_cast<__half*>(region) + row * H16ROW + d0;
#pragma unroll
      for (int k = 0; k < CPT / 2; ++k) reinterpret_cast<uint32_t*>(dst)[k] = h2_bits(x[2 * k] * inv, x[2 * k + 1] * inv);
      if ((threadIdx.x & 7) == 0) s_qscale[row] = s * sm_scale_log2;
    }
  }
  __syncthreads();
  uint32_t a8[QK_I8 ? KS8 : 1][4];
  uint32_t a16[QK_I8 ? 1 : KS16][4];
  if constexpr (QK_I8) {
    const int8_t* sq = reinterpret_cast<const int8_t*>(region) + warp * 16 * K8ROW;
#pragma unroll
    for (int s = 0; s < KS8; ++s) {
      a8[s][0] = *reinterpret_cast<const uint32_t*>(&sq[g * K8ROW + 32 * s + 4 * t]);
      a8[s][1] = *reinterpret_cast<const uint32_t*>(&sq[(g + 8) * K8ROW + 32 * s + 4 * t]);
      a8[s][2] = *reinterpret_cast<const uint32_t*>(&sq[g * K8ROW + 32 * s + 16 + 4 * t]);
      a8[s][3] = *reinterpret_cast<const uint32_t*>(&sq[(g + 8) * K8ROW + 32 * s + 16 + 4 * t]);
    }
  } else {
    const __half* sq = reinterpret_cast<const __half*>(region) + warp * 16 * H16ROW;
#pragma unroll
    for (int s = 0; s < KS16; ++s)
      ldsm_x4(a16[s], sq + ((lane & 7) + 8 * ((lane >> 3) & 1)) * H16ROW + 16 * s + 8 * (lane >> 4));
  }
  const float rs0 = s_qscale[warp * 16 + g], rs1 = s_qscale[warp * 16 + g + 8];
  // causal key limits of this thread's two rows (rows past the last token: 0, never written)
  auto row_lim = [&](int r) {
    const int rt = (R0 + warp * 16 + r) / G;
    return rt < qlen ? L - qlen + 1 + rt : 0;
  };
  const int lim0 = row_lim(g), lim1 = row_lim(g + 8);
  // the warp's key range: no row needs keys past wmax; rows' limits are all >= wmin
  const int wfirst = (R0 + warp * 16) / G, wlast = (R0 + warp * 16 + 15) / G;
  const int wmax = wfirst < qlen ? L - qlen + 1 + min(wlast, qlen - 1) : 0;
  const int wmin = wlast < qlen ? L - qlen + 1 + wfirst : 0;
  __syncthreads();  // q staging (region) is reused by the fp16 tiles below

  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  float acc[NV][4];
#pragma unroll
  for (int j = 0; j < NV; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

  for (int it = 0; it < ntiles; ++it) {
    const int st = it & 1;
    cp_async_wait_all();
    __syncthreads();  // tile `it` visible to all; every read of the previous tile's buffers is done
    if (it + 1 < ntiles) issue(it + 1, st ^ 1);
    // convert this tile's V (and K for fp16 QK) to fp16, shared by all warps
    {
      const int8_t* v8 = sV8 + st * STAGE;
      const int8_t* k8 = sK8 + st * STAGE;
#pragma unroll
      for (int c = threadIdx.x; c < BN * SEGS; c += NT) {
        const int r = c / SEGS, col = (c % SEGS) * 16;
        uint4 w = *reinterpret_cast<const uint4*>(v8 + r * K8ROW + col);
        uint4 o0, o1;
        i8x4_to_h2x2(w.x, o0.x, o0.y);
        i8x4_to_h2x2(w.y, o0.z, o0.w);
        i8x4_to_h2x2(w.z, o1.x, o1.y);
        i8x4_to_h2x2(w.w, o1.z, o1.w);
        uint4* dst = reinterpret_cast<uint4*>(sV16 + r * H16ROW + col);
        dst[0] = o0;
        dst[1] = o1;
        if constexpr (!QK_I8) {
          w = *reinterpret_cast<const uint4*>(k8 + r * K8ROW + col);
          i8x4_to_h2x2(w.x, o0.x, o0.y);
          i8x4_to_h2x2(w.y, o0.z, o0.w);
          i8x4_to_h2x2(w.z, o1.x, o1.y);
          i8x4_to_h2x2(w.w, o1.z, o1.w);
          uint4* dk = reinterpret_cast<uint4*>(sK16 + r * H16ROW + col);
          dk[0] = o0;
          dk[1] = o1;
        }
      }
    }
    if constexpr (!QK_I8) __syncthreads();  // fp16 K ready
    const int kbase = it * BN;
    const bool active = kbase < wmax;  // some row of this warp sees a key of this tile
    float s0[2 * NJ], s1[2 * NJ];
    if (active) {
      // ---- QK ----
      if constexpr (QK_I8) {
        const int8_t* k8 = sK8 + st * STAGE;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          int c[4] = {0, 0, 0, 0};
#pragma unroll
          for (int s2 = 0; s2 < KS8 / 2; ++s2) {
            uint32_t b[4];
            ldsm_x4(b, k8 + (8 * j + (lane & 7)) * K8ROW + 64 * s2 + 16 * (lane >> 3));
            mma_s8(c, a8[2 * s2], b[0], b[1]);
            mma_s8(c, a8[2 * s2 + 1], b[2], b[3]);
          }
          s0[2 * j] = i2f_small(c[0]) * rs0;
          s0[2 * j + 1] = i2f_small(c[1]) * rs0;
          s1[2 * j] = i2f_small(c[2]) * rs1;
          s1[2 * j + 1] = i2f_small(c[3]) * rs1;
        }
      } else {
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int s2 = 0; s2 < KS16 / 2; ++s2) {
            uint32_t b[4];
            ldsm_x4(b, sK16 + (8 * j + (lane & 7)) * H16ROW + 32 * s2 + 8 * (lane >> 3));
            mma_f16(c, a16[2 * s2], b[0], b[1]);
            mma_f16(c, a16[2 * s2 + 1], b[2], b[3]);
          }
          s0[2 * j] = c[0] * rs0;
          s0[2 * j + 1] = c[1] * rs0;
          s1[2 * j] = c[2] * rs1;
          s1[2 * j + 1] = c[3] * rs1;
        }
      }
      // ---- causal mask (only tiles that reach past the smallest row limit of the warp) ----
      if (kbase + BN > wmin) {
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int n = kbase + 8 * j + 2 * t + e;
            if (n >= lim0) s0[2 * j + e] = -INFINITY;
            if (n >= lim1) s1[2 * j + e] = -INFINITY;
          }
      }
      // ---- online softmax (fp32; each row's 4 threads hold partial sums) ----
      float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
      for (int i = 0; i < 2 * NJ; ++i) {
        mx0 = fmaxf(mx0, s0[i]);
        mx1 = fmaxf(mx1, s1[i]);
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
      const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
      const float al0 = exp2f(m0 - mn0), al1 = exp2f(m1 - mn1);
      float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
      for (int i = 0; i < 2 * NJ; ++i) {
        s0[i] = exp2f(s0[i] - mn0);  // now P
        s1[i] = exp2f(s1[i] - mn1);
        ps0 += s0[i];
        ps1 += s1[i];
      }
      l0 = l0 * al0 + ps0;
      l1 = l1 * al1 + ps1;
      m0 = mn0;
      m1 = mn1;
#pragma unroll
      for (int j = 0; j < NV; ++j) {
        acc[j][0] *= al0;
        acc[j][1] *= al0;
        acc[j][2] *= al1;
        acc[j][3] *= al1;
      }
    }
    if constexpr (QK_I8) __syncthreads();  // fp16 V ready
    if (active) {
      // ---- PV: P (fp16, straight from the QK accumulator layout) x V (fp16 tile, ldmatrix.trans) ----
      const __half* v16 = sV16 + ((lane & 7) + 8 * ((lane >> 3) & 1)) * H16ROW + 8 * (lane >> 4);
#pragma unroll
      for (int u = 0; u < KU; ++u) {
        const uint32_t pa[4] = {h2_bits(s0[4 * u], s0[4 * u + 1]), h2_bits(s1[4 * u], s1[4 * u + 1]),
                                h2_bits(s0[4 * u + 2], s0[4 * u + 3]), h2_bits(s1[4 * u + 2], s1[4 * u + 3])};
#pragma unroll
        for (int j2 = 0; j2 < NV / 2; ++j2) {
          uint32_t b[4];
          ldsm_x4_t(b, v16 + 16 * u * H16ROW + 16 * j2);
          mma_f16(acc[2 * j2], pa, b[0], b[1]);
          mma_f16(acc[2 * j2 + 1], pa, b[2], b[3]);
        }
      }
    }
  }

  // ---- epilogue: o = acc / l * s_v ----
  l0 += __shfl_xor_sync(0xffffffff, l0, 1);
  l0 += __shfl_xor_sync(0xffffffff, l0, 2);
  l1 += __shfl_xor_sync(0xffffffff, l1, 1);
  l1 += __shfl_xor_sync(0xffffffff, l1, 2);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int R = R0 + warp * 16 + g + 8 * half, rt = R / G;
    if (rt >= qlen) continue;
    const float inv = 1.f / fmaxf(half ? l1 : l0, 1e-30f);
    __nv_bfloat16* op = out + (tok0 + rt) * o_st + (kvh * G + R % G) * o_sh;
#pragma unroll
    for (int j = 0; j < NV; ++j) {
      const int ch = 8 * j + 2 * t;
      const __nv_bfloat162 h = __floats2bfloat162_rn(acc[j][2 * half] * inv * vs[kvh * D + ch],
                                                     acc[j][2 * half + 1] * inv * vs[kvh * D + ch + 1]);
      *reinterpret_cast<__nv_bfloat162*>(op + ch) = h;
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

// work: [n, 2] int32 (request, row block of BM = 16 * nw rows), the long requests only.
// ks / vs: per-channel [Hkv, D] (per-head scales expanded by the caller).
void int8_prefill_attention(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor out,
                            torch::Tensor cu_q, torch::Tensor seq_lens, torch::Tensor block_table,
                            torch::Tensor work, torch::Tensor ks, torch::Tensor vs, double softmax_scale,
                            int64_t qmin, bool qk_i8, int64_t nw) {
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
  TORCH_CHECK(nw == 4 || nw == 8, "nw must be 4 or 8");
  with_head_dim(D, [&](auto dt) {
    constexpr int DD = decltype(dt)::value;
    if (nw == 4) {
      if (qk_i8) launch(int8_prefill_kernel<DD, 4, true>, PGeom<DD, 4>::smem(true), 128);
      else launch(int8_prefill_kernel<DD, 4, false>, PGeom<DD, 4>::smem(false), 128);
    } else {
      if (qk_i8) launch(int8_prefill_kernel<DD, 8, true>, PGeom<DD, 8>::smem(true), 256);
      else launch(int8_prefill_kernel<DD, 8, false>, PGeom<DD, 8>::smem(false), 256);
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("int8_prefill_attention", &int8_prefill_attention, "long-query attention on the INT8 paged cache");
}
