"""Phase 4 Task N-2 (v2.1): TextGatedResidual M=336 Weight-Resident 3-Stage Direct-ELF Chain.

Architectural leap over v2.0 (61.31 us -> target <= 34 us/call):
  - V0 v2.1 (56 AIV): fixes missing MTE2->S barrier for PrevInj (exact cos=1.000000), adds PrevBlk
    double buffer + 24-step continuous cross-row ping-pong pipeline (zero per-row drain).
  - C0 v2.1 (2 M-Groups x 14 N-Cores = 28 AIC): cuts WDown HBM reads 7x -> 2x (-71% weight BW),
    14 N-cores lockstep-share XnWs in L2 (MB=168, MB_PAD=176, BN=32/16, BK=256 true L1 DB).
  - C1 v2.1 (1 M-Group x 28 N-Cores = 28 AIC): cuts WUp HBM reads 7x -> 1x! Each core pins its
    entire WUp[4, 80, 256] (160 KB) resident in L1 across all 7 M-tiles (MT=48, zero padding),
    with ActWs double-buffered in L1 and C1Ws (3.4 MB) ping-ponged in L2.
"""

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

M_TOTAL = 336
C_CH = 4
H_DIM = 2048
D_DIM = 8192
R_DIM = 256

V0_BLOCKS = 56
BLOCKS = 28

# C0 geometry: 2 M-Groups x 14 N-Cores = 28 AIC
C0_M_GROUPS = 2
C0_N_CORES = 14
C0_MB = 168
C0_MB_PAD = 176       # 11 * 16 (only 4.7% pad)
C0_BK = 256           # 32 K-steps, L1 DB = 2*(176*256 + 32*256)*2B = 212 KB
C0_BN_MAX = 32        # nc=0..2 -> 32 cols (96), nc=3..12 -> 16 cols (160), nc=13 -> Gate(16)

# C1 geometry: 1 M-Group x 28 N-Cores = 28 AIC (WUp 160 KB resident in L1!)
C1_MT = 48            # 7 exact rounds * 48 = 336 (zero padding!)
C1_M_ROUNDS = M_TOTAL // C1_MT  # 7
C1_BH_MAX = 80        # nc=0..15 -> 80 cols (1280), nc=16..27 -> 64 cols (768) => 2048 exact

_N2_CPP_HEADER = r'''
#include <tl_templates/ascend/simd_inst.h>

// Intra-block AIC <-> 2xAIV sync (verified in Champion #7 & N-1 v2.6)
__aicore__ inline void n2_aiv_arrive_aic(int32_t ch) {
  if (ch == 11) asc_sync_intra_arrive(PIPE_MTE2, 11);
  else          asc_sync_intra_arrive(PIPE_MTE2, 13);
}
__aicore__ inline void n2_aic_wait_aiv(int32_t ch) {
  if (ch == 11) { asc_sync_intra_wait(PIPE_FIX, 11); asc_sync_intra_wait(PIPE_FIX, 27); }
  else          { asc_sync_intra_wait(PIPE_FIX, 13); asc_sync_intra_wait(PIPE_FIX, 29); }
}
__aicore__ inline void n2_aic_arrive_aiv(int32_t ch) {
  if (ch == 9)  { asc_sync_intra_arrive(PIPE_FIX, 9);  asc_sync_intra_arrive(PIPE_FIX, 25); }
  else          { asc_sync_intra_arrive(PIPE_FIX, 12); asc_sync_intra_arrive(PIPE_FIX, 28); }
}
__aicore__ inline void n2_aiv_wait_aic(int32_t ch) {
  if (ch == 9)  asc_sync_intra_wait(PIPE_MTE2, 9);
  else          asc_sync_intra_wait(PIPE_MTE2, 12);
}

// High-event-id (6/7) split notify/wait for true L1 double buffering (0-ECC verified in N-1!)
__aicore__ inline void n2_mte2_mte1_notify(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(6));
  else        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(7));
}
__aicore__ inline void n2_mte2_mte1_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(6));
  else        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(7));
}
__aicore__ inline void n2_mte1_mte2_notify(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(6));
  else        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(7));
}
__aicore__ inline void n2_mte1_mte2_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(6));
  else        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(7));
}
__aicore__ inline void n2_cube_m_mte1() {
  asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(6));
  asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(6));
}
__aicore__ inline void n2_cube_m_fix() {
  asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(6));
  asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(6));
}
__aicore__ inline void n2_cube_fix_m() {
  asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(6));
  asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(6));
}

// Vector local split notify/wait (event_ids 4/5 for ping-pong, 6 for scalar/misc)
__aicore__ inline void n2_mte2_v_notify(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(4));
  else        asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(5));
}
__aicore__ inline void n2_mte2_v_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(4));
  else        asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(5));
}
__aicore__ inline void n2_v_mte3_notify(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(4));
  else        asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(5));
}
__aicore__ inline void n2_v_mte3_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(4));
  else        asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(5));
}
__aicore__ inline void n2_mte3_v_notify(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
  else        asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
}
__aicore__ inline void n2_mte3_v_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
  else        asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
}
__aicore__ inline void n2_mte3_mte2_notify(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(4));
  else        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(5));
}
__aicore__ inline void n2_mte3_mte2_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(4));
  else        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(5));
}
__aicore__ inline void n2_mte2_v() { asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(6)); asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(6)); }
__aicore__ inline void n2_mte2_s() { asc_sync_notify(PIPE_MTE2, PIPE_S, static_cast<event_t>(6)); asc_sync_wait(PIPE_MTE2, PIPE_S, static_cast<event_t>(6)); }
__aicore__ inline void n2_v_mte3() { asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(6)); asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(6)); }
__aicore__ inline void n2_mte3_v() { asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(6)); asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(6)); }
__aicore__ inline void n2_v_mte2() { asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(6)); asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(6)); }
__aicore__ inline void n2_v_s()    { asc_sync_notify(PIPE_V, PIPE_S, static_cast<event_t>(6)); asc_sync_wait(PIPE_V, PIPE_S, static_cast<event_t>(6)); }
__aicore__ inline void n2_s_v()    { asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(6)); asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(6)); }

__aicore__ inline float n2_fast_rsqrt_f32(float x) {
  union { float f; uint32_t u; } v;
  v.f = x;
  v.u = 0x5f375a86u - (v.u >> 1);
  float y = v.f;
  float hx = 0.5f * x;
  y = y * (1.5f - hx * y * y);
  y = y * (1.5f - hx * y * y);
  y = y * (1.5f - hx * y * y);
  return y;
}

__aicore__ inline void n2_compute_inv_rms_s(__ubuf__ void* sq_v, float eps) {
  __ubuf__ float* sq = (__ubuf__ float*)sq_v;
  sq[0] = n2_fast_rsqrt_f32(sq[0] * (1.0f / 2048.0f) + eps);
}

__aicore__ inline void n2_extract_pinj_s(__ubuf__ void* pinj_all_v, __ubuf__ void* sq_v, int32_t row_idx, int32_t c_idx) {
  __ubuf__ uint16_t* p = (__ubuf__ uint16_t*)pinj_all_v;
  __ubuf__ float* sq = (__ubuf__ float*)sq_v;
  uint32_t bits = static_cast<uint32_t>(p[row_idx * 4 + c_idx]) << 16;
  union { uint32_t u; float f; } cvt;
  cvt.u = bits;
  sq[1] = cvt.f;
}

#define N2_LOAD_BF16_128(ptr, o0, o1) \
  do { \
    auto _raw = simd_inst::vlds_norm<bfloat16_t>((ptr), 0); \
    auto _pr = simd_inst::vintlv(simd_inst::vcvt<float>(_raw, bf16mask, PART_EVEN, MODE_ZEROING), \
                                 simd_inst::vcvt<float>(_raw, bf16mask, PART_ODD, MODE_ZEROING)); \
    (o0) = _pr.v0; (o1) = _pr.v1; \
  } while (0)

#define N2_STORE_BF16_128(i0, i1, dst) \
  do { \
    auto _b0 = simd_inst::vcvt<bfloat16_t>((i0), all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING); \
    auto _b1 = simd_inst::vcvt<bfloat16_t>((i1), all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING); \
    simd_inst::vsts_pack_b32(_b0, (dst), 0, all32); \
    simd_inst::vsts_pack_b32(_b1, (dst) + 64, 0, all32); \
  } while (0)

__simd_vf__ inline void n2_v0_combine_sqsum_vf(
    __ubuf__ void* x_v,
    __ubuf__ void* pblk_v,
    __ubuf__ void* sq_v,
    int32_t has_prev) {
  __ubuf__ bfloat16_t* Xb = (__ubuf__ bfloat16_t*)x_v;
  __ubuf__ bfloat16_t* Pb = (__ubuf__ bfloat16_t*)pblk_v;
  __ubuf__ float* sq = (__ubuf__ float*)sq_v;

  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool one32 = asc_create_mask_b32(PAT_VL1);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  auto acc = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto inj_v = simd_inst::vlds_brc_elem<float>(sq + 1, 0);

  for (int32_t off = 0; off < 2048; off += 128) {
    decltype(acc) x0, x1;
    N2_LOAD_BF16_128(Xb + off, x0, x1);
    if (has_prev) {
      decltype(acc) b0, b1;
      N2_LOAD_BF16_128(Pb + off, b0, b1);
      b0 = simd_inst::vmul(b0, inj_v, all32, MODE_ZEROING);
      b1 = simd_inst::vmul(b1, inj_v, all32, MODE_ZEROING);
      x0 = simd_inst::vadd(x0, b0, all32, MODE_ZEROING);
      x1 = simd_inst::vadd(x1, b1, all32, MODE_ZEROING);
      N2_STORE_BF16_128(x0, x1, Xb + off);
    }
    acc = simd_inst::vadd(acc, simd_inst::vmul(x0, x0, all32, MODE_ZEROING), all32, MODE_ZEROING);
    acc = simd_inst::vadd(acc, simd_inst::vmul(x1, x1, all32, MODE_ZEROING), all32, MODE_ZEROING);
  }
  if (has_prev) simd_inst::mem_bar(VST_VLD);
  auto sum = simd_inst::vcadd(acc, all32, MODE_ZEROING);
  simd_inst::vsts_1st(sum, sq, 0, one32);
}

__simd_vf__ inline void n2_v0_norm_scale_vf(
    __ubuf__ void* x_v,
    __ubuf__ void* gam_v,
    __ubuf__ void* sq_v,
    __ubuf__ void* xn_v,
    int32_t has_gamma) {
  __ubuf__ bfloat16_t* Xb = (__ubuf__ bfloat16_t*)x_v;
  __ubuf__ float* Gf = (__ubuf__ float*)gam_v;
  __ubuf__ float* sq = (__ubuf__ float*)sq_v;
  __ubuf__ bfloat16_t* Xnb = (__ubuf__ bfloat16_t*)xn_v;

  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  auto one = simd_inst::vdup<float>(1.0f, all32, MODE_ZEROING);
  auto irms = simd_inst::vlds_brc_elem<float>(sq, 0);

  for (int32_t off = 0; off < 2048; off += 128) {
    decltype(one) x0, x1;
    N2_LOAD_BF16_128(Xb + off, x0, x1);
    x0 = simd_inst::vmul(x0, irms, all32, MODE_ZEROING);
    x1 = simd_inst::vmul(x1, irms, all32, MODE_ZEROING);
    if (has_gamma) {
      auto g0 = simd_inst::vadd(simd_inst::vlds_norm<float>(Gf + off, 0), one, all32, MODE_ZEROING);
      auto g1 = simd_inst::vadd(simd_inst::vlds_norm<float>(Gf + off + 64, 0), one, all32, MODE_ZEROING);
      x0 = simd_inst::vmul(x0, g0, all32, MODE_ZEROING);
      x1 = simd_inst::vmul(x1, g1, all32, MODE_ZEROING);
    }
    N2_STORE_BF16_128(x0, x1, Xnb + off);
  }
}

__simd_vf__ inline void n2_c0_silu_n_vf(__ubuf__ void* down_v, __ubuf__ void* act_v, int32_t n_elems) {
  __ubuf__ float* Df = (__ubuf__ float*)down_v;
  __ubuf__ bfloat16_t* Ab = (__ubuf__ bfloat16_t*)act_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  auto zero = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto one = simd_inst::vdup<float>(1.0f, all32, MODE_ZEROING);

  for (int32_t off = 0; off < n_elems; off += 64) {
    auto z = simd_inst::vmuls(simd_inst::vlds_norm<float>(Df + off, 0), 0.25f, all32, MODE_ZEROING);
    auto az = simd_inst::vmax(z, simd_inst::vmuls(z, -1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING);
    auto e = simd_inst::vexpdif(simd_inst::vmuls(az, -1.0f, all32, MODE_ZEROING), zero, all32);
    auto neg = simd_inst::vcmps_lt(z, 0.0f, all32);
    auto num = simd_inst::vsel(simd_inst::vmul(z, e, all32, MODE_ZEROING), z, neg);
    auto y = simd_inst::vdiv_0ulp_ftz_true(num, simd_inst::vadd(e, one, all32, MODE_ZEROING), all32, MODE_ZEROING);
    auto b0 = simd_inst::vcvt<bfloat16_t>(y, all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_pack_b32(b0, Ab + off, 0, all32);
  }
}

__simd_vf__ inline void n2_c0_gate_n_vf(__ubuf__ void* gate_v, __ubuf__ void* inj_v, int32_t n_elems) {
  __ubuf__ float* Gf = (__ubuf__ float*)gate_v;
  __ubuf__ bfloat16_t* Ib = (__ubuf__ bfloat16_t*)inj_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  auto zero = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto one = simd_inst::vdup<float>(1.0f, all32, MODE_ZEROING);

  for (int32_t off = 0; off < n_elems; off += 64) {
    auto z = simd_inst::vmuls(simd_inst::vlds_norm<float>(Gf + off, 0), 0.25f, all32, MODE_ZEROING);
    auto az = simd_inst::vmax(z, simd_inst::vmuls(z, -1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING);
    auto e = simd_inst::vexpdif(simd_inst::vmuls(az, -1.0f, all32, MODE_ZEROING), zero, all32);
    auto neg = simd_inst::vcmps_lt(z, 0.0f, all32);
    auto num = simd_inst::vsel(e, one, neg);
    auto y = simd_inst::vmuls(simd_inst::vdiv_0ulp_ftz_true(num, simd_inst::vadd(e, one, all32, MODE_ZEROING), all32, MODE_ZEROING), 2.0f, all32, MODE_ZEROING);
    auto b0 = simd_inst::vcvt<bfloat16_t>(y, all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_pack_b32(b0, Ib + off, 0, all32);
  }
}

__simd_vf__ inline void n2_c1_mix_n_vf(__ubuf__ void* up_v, __ubuf__ void* xn_v, __ubuf__ void* mix_v, int32_t ch_stride) {
  __ubuf__ float* Uf = (__ubuf__ float*)up_v;
  __ubuf__ bfloat16_t* Xnb = (__ubuf__ bfloat16_t*)xn_v;
  __ubuf__ bfloat16_t* Mb = (__ubuf__ bfloat16_t*)mix_v;

  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  auto zero = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto one = simd_inst::vdup<float>(1.0f, all32, MODE_ZEROING);

  for (int32_t off = 0; off < ch_stride; off += 128) {
    auto acc0 = zero;
    auto acc1 = zero;
    for (int32_t c = 0; c < 4; ++c) {
      int32_t base = c * ch_stride + off;
      auto u0 = simd_inst::vlds_norm<float>(Uf + base, 0);
      auto u1 = simd_inst::vlds_norm<float>(Uf + base + 64, 0);

      auto au0 = simd_inst::vmax(u0, simd_inst::vmuls(u0, -1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING);
      auto eu0 = simd_inst::vexpdif(simd_inst::vmuls(au0, -1.0f, all32, MODE_ZEROING), zero, all32);
      auto s0 = simd_inst::vdiv_0ulp_ftz_true(simd_inst::vsel(eu0, one, simd_inst::vcmps_lt(u0, 0.0f, all32)), simd_inst::vadd(eu0, one, all32, MODE_ZEROING), all32, MODE_ZEROING);

      auto au1 = simd_inst::vmax(u1, simd_inst::vmuls(u1, -1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING);
      auto eu1 = simd_inst::vexpdif(simd_inst::vmuls(au1, -1.0f, all32, MODE_ZEROING), zero, all32);
      auto s1 = simd_inst::vdiv_0ulp_ftz_true(simd_inst::vsel(eu1, one, simd_inst::vcmps_lt(u1, 0.0f, all32)), simd_inst::vadd(eu1, one, all32, MODE_ZEROING), all32, MODE_ZEROING);

      decltype(zero) x0, x1;
      N2_LOAD_BF16_128(Xnb + base, x0, x1);
      acc0 = simd_inst::vadd(acc0, simd_inst::vmul(s0, x0, all32, MODE_ZEROING), all32, MODE_ZEROING);
      acc1 = simd_inst::vadd(acc1, simd_inst::vmul(s1, x1, all32, MODE_ZEROING), all32, MODE_ZEROING);
    }
    acc0 = simd_inst::vmuls(acc0, 0.25f, all32, MODE_ZEROING);
    acc1 = simd_inst::vmuls(acc1, 0.25f, all32, MODE_ZEROING);
    N2_STORE_BF16_128(acc0, acc1, Mb + off);
  }
}
'''


def make_tgr_v0_kernel(*, has_prev: bool = True, has_gamma: bool = True, eps: float = 1e-6) -> Any:
    import tilelang
    import tilelang.ascend.language as T

    @tilelang.jit(target="ascend", pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False})
    def mk():
        @T.prim_func
        def tgr_v0_kernel(
            X: T.Tensor((M_TOTAL, C_CH, H_DIM), "bfloat16"),
            Gamma: T.Tensor((C_CH, H_DIM), "float32"),
            PrevBlk: T.Tensor((M_TOTAL, H_DIM), "bfloat16"),
            PrevInj: T.Tensor((M_TOTAL, C_CH), "bfloat16"),
            XnWs: T.Tensor((C0_M_GROUPS, C0_MB_PAD, D_DIM), "bfloat16"),
        ) -> None:
            with T.Kernel(V0_BLOCKS) as aid:
                T.import_source(_N2_CPP_HEADER)

                # Continuous 24-step ping-pong double buffers (zero per-row drain!)
                x_ub = T.alloc_shared((2, H_DIM), "bfloat16")
                xn_ub = T.alloc_shared((2, H_DIM), "bfloat16")
                pblk_ub = T.alloc_shared((2, H_DIM), "bfloat16")
                pinj_all_ub = T.alloc_shared((M_TOTAL, C_CH), "bfloat16")  # 2688B = 84*32B exact
                gam_ub = T.alloc_shared((C_CH, H_DIM), "float32")
                sq_ub = T.alloc_shared((64,), "float32")

                if has_gamma:
                    T.copy(Gamma[0:C_CH, 0:H_DIM], gam_ub[0:C_CH, 0:H_DIM])
                if has_prev:
                    T.copy(PrevInj[0:M_TOTAL, 0:C_CH], pinj_all_ub[0:M_TOTAL, 0:C_CH])
                # Both V (gam_ub) and S (pinj_all_ub) must wait for MTE2!
                T.evaluate(T.call_extern("handle", "n2_mte2_v"))
                T.evaluate(T.call_extern("handle", "n2_mte2_s"))

                # Prologue: prefetch step 0 (r=0, c=0) and pblk for r=0
                m_init = aid * 6
                if has_prev:
                    T.copy(PrevBlk[m_init, 0:H_DIM], pblk_ub[0, 0:H_DIM])
                T.copy(X[m_init, 0, 0:H_DIM], x_ub[0, 0:H_DIM])
                T.evaluate(T.call_extern("handle", "n2_mte2_v_notify", 0))

                for step in T.serial(24):
                    r = step // C_CH
                    c = step % C_CH
                    m_glb = aid * 6 + r
                    mg = m_glb // C0_MB
                    m_loc = m_glb % C0_MB
                    cur_s = step % 2
                    nxt_s = (step + 1) % 2
                    p_slot = r % 2

                    # Prefetch next step (step + 1)
                    if step + 1 < 24:
                        r_nxt = (step + 1) // C_CH
                        c_nxt = (step + 1) % C_CH
                        m_nxt = aid * 6 + r_nxt
                        if step >= 1:
                            T.evaluate(T.call_extern("handle", "n2_mte3_mte2_wait", nxt_s))
                        if has_prev and c_nxt == 0:
                            T.copy(PrevBlk[m_nxt, 0:H_DIM], pblk_ub[r_nxt % 2, 0:H_DIM])
                        T.copy(X[m_nxt, c_nxt, 0:H_DIM], x_ub[nxt_s, 0:H_DIM])
                        T.evaluate(T.call_extern("handle", "n2_mte2_v_notify", nxt_s))

                    if step >= 2:
                        T.evaluate(T.call_extern("handle", "n2_mte3_v_wait", cur_s))
                    T.evaluate(T.call_extern("handle", "n2_mte2_v_wait", cur_s))

                    if has_prev:
                        T.evaluate(
                            T.call_extern(
                                "handle", "n2_extract_pinj_s",
                                T.access_ptr(pinj_all_ub[0, 0], "r"),
                                T.access_ptr(sq_ub[0], "w"),
                                m_glb, c,
                            )
                        )
                        T.evaluate(T.call_extern("handle", "n2_s_v"))

                    T.evaluate(
                        T.call_extern(
                            "handle", "n2_v0_combine_sqsum_vf",
                            T.access_ptr(x_ub[cur_s, 0], "rw"),
                            T.access_ptr(pblk_ub[p_slot, 0], "r"),
                            T.access_ptr(sq_ub[0], "rw"),
                            1 if has_prev else 0,
                        )
                    )
                    T.evaluate(T.call_extern("handle", "n2_v_s"))
                    T.evaluate(
                        T.call_extern("handle", "n2_compute_inv_rms_s", T.access_ptr(sq_ub[0], "rw"), T.Cast("float32", eps))
                    )
                    T.evaluate(T.call_extern("handle", "n2_s_v"))
                    T.evaluate(
                        T.call_extern(
                            "handle", "n2_v0_norm_scale_vf",
                            T.access_ptr(x_ub[cur_s, 0], "r"),
                            T.access_ptr(gam_ub[c, 0], "r"),
                            T.access_ptr(sq_ub[0], "r"),
                            T.access_ptr(xn_ub[cur_s, 0], "w"),
                            1 if has_gamma else 0,
                        )
                    )
                    T.evaluate(T.call_extern("handle", "n2_v_mte3_notify", cur_s))
                    T.evaluate(T.call_extern("handle", "n2_v_mte3_wait", cur_s))

                    if has_prev:
                        T.copy(x_ub[cur_s, 0:H_DIM], X[m_glb, c, 0:H_DIM])
                    T.copy(xn_ub[cur_s, 0:H_DIM], XnWs[mg, m_loc, c * H_DIM : (c + 1) * H_DIM])

                    if step + 2 < 24:
                        T.evaluate(T.call_extern("handle", "n2_mte3_v_notify", cur_s))
                        T.evaluate(T.call_extern("handle", "n2_mte3_mte2_notify", cur_s))
                    else:
                        T.evaluate(T.call_extern("handle", "n2_mte3_v"))

        return tgr_v0_kernel

    return mk


def make_tgr_c0_kernel(*, has_gate: bool = True) -> Any:
    import tilelang
    import tilelang.ascend.language as T

    k_steps_c0 = D_DIM // C0_BK  # 32

    @tilelang.jit(target="ascend", pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False})
    def mk():
        @T.prim_func
        def tgr_c0_kernel(
            XnWs: T.Tensor((C0_M_GROUPS, C0_MB_PAD, D_DIM), "bfloat16"),
            WDown: T.Tensor((R_DIM, D_DIM), "bfloat16"),
            WGate: T.Tensor((16, D_DIM), "bfloat16"),
            ActWs: T.Tensor((M_TOTAL, R_DIM), "bfloat16"),
            Inject: T.Tensor((M_TOTAL, C_CH), "bfloat16"),
            C0Ws: T.Tensor((BLOCKS, C0_MB_PAD, C0_BN_MAX), "float32"),
        ) -> None:
            with T.Kernel(BLOCKS) as block:
                T.import_source(_N2_CPP_HEADER)
                mg = block // C0_N_CORES
                nc = block % C0_N_CORES
                m0 = mg * C0_MB

                # nc=0..2 -> 32 cols (0,32,64); nc=3..12 -> 16 cols (96..240); nc=13 -> Gate (16 cols)
                is_wide = nc < 3
                is_gate = nc == 13
                n_start = T.if_then_else(nc < 3, nc * 32, 96 + (nc - 3) * 16)

                xn_l1_0 = T.alloc_l1((C0_MB_PAD, C0_BK), "bfloat16")     # 90 KB
                xn_l1_1 = T.alloc_l1((C0_MB_PAD, C0_BK), "bfloat16")     # 90 KB
                wd32_l1_0 = T.alloc_l1((32, C0_BK), "bfloat16")          # 16 KB
                wd32_l1_1 = T.alloc_l1((32, C0_BK), "bfloat16")          # 16 KB
                wd16_l1_0 = T.alloc_l1((16, C0_BK), "bfloat16")          # 8 KB
                wd16_l1_1 = T.alloc_l1((16, C0_BK), "bfloat16")          # 8 KB
                c0_l0c_32 = T.alloc_l0c((C0_MB_PAD, 32), "float32")      # 22 KB
                c0_l0c_16 = T.alloc_l0c((C0_MB_PAD, 16), "float32")      # 11 KB

                down32_ub = T.alloc_shared((84, 32), "float32")
                act32_ub = T.alloc_shared((84, 32), "bfloat16")
                down16_ub = T.alloc_shared((84, 16), "float32")
                act16_ub = T.alloc_shared((84, 16), "bfloat16")

                with T.Cube():
                    # Prologue: kt = 0
                    T.copy(XnWs[mg, 0:C0_MB_PAD, 0:C0_BK], xn_l1_0[0:C0_MB_PAD, 0:C0_BK])
                    if is_wide:
                        T.copy(WDown[n_start : n_start + 32, 0:C0_BK], wd32_l1_0[0:32, 0:C0_BK])
                    elif not is_gate:
                        T.copy(WDown[n_start : n_start + 16, 0:C0_BK], wd16_l1_0[0:16, 0:C0_BK])
                    elif has_gate:
                        T.copy(WGate[0:16, 0:C0_BK], wd16_l1_0[0:16, 0:C0_BK])
                    T.evaluate(T.call_extern("handle", "n2_mte2_mte1_notify", 0))

                    for kt in T.serial(k_steps_c0):
                        cur_s = kt % 2
                        nxt_s = (kt + 1) % 2
                        if kt + 1 < k_steps_c0:
                            k_nxt = (kt + 1) * C0_BK
                            if kt >= 1:
                                T.evaluate(T.call_extern("handle", "n2_mte1_mte2_wait", nxt_s))
                            if nxt_s == 0:
                                T.copy(XnWs[mg, 0:C0_MB_PAD, k_nxt : k_nxt + C0_BK], xn_l1_0[0:C0_MB_PAD, 0:C0_BK])
                                if is_wide:
                                    T.copy(WDown[n_start : n_start + 32, k_nxt : k_nxt + C0_BK], wd32_l1_0[0:32, 0:C0_BK])
                                elif not is_gate:
                                    T.copy(WDown[n_start : n_start + 16, k_nxt : k_nxt + C0_BK], wd16_l1_0[0:16, 0:C0_BK])
                                elif has_gate:
                                    T.copy(WGate[0:16, k_nxt : k_nxt + C0_BK], wd16_l1_0[0:16, 0:C0_BK])
                            else:
                                T.copy(XnWs[mg, 0:C0_MB_PAD, k_nxt : k_nxt + C0_BK], xn_l1_1[0:C0_MB_PAD, 0:C0_BK])
                                if is_wide:
                                    T.copy(WDown[n_start : n_start + 32, k_nxt : k_nxt + C0_BK], wd32_l1_1[0:32, 0:C0_BK])
                                elif not is_gate:
                                    T.copy(WDown[n_start : n_start + 16, k_nxt : k_nxt + C0_BK], wd16_l1_1[0:16, 0:C0_BK])
                                elif has_gate:
                                    T.copy(WGate[0:16, k_nxt : k_nxt + C0_BK], wd16_l1_1[0:16, 0:C0_BK])
                            T.evaluate(T.call_extern("handle", "n2_mte2_mte1_notify", nxt_s))

                        T.evaluate(T.call_extern("handle", "n2_mte2_mte1_wait", cur_s))
                        if cur_s == 0:
                            if is_wide:
                                T.gemm(xn_l1_0, wd32_l1_0, c0_l0c_32, transpose_B=True, clear_accum=(kt == 0))
                                T.evaluate(T.call_extern("handle", "n2_cube_m_mte1"))
                            elif (not is_gate) or has_gate:
                                T.gemm(xn_l1_0, wd16_l1_0, c0_l0c_16, transpose_B=True, clear_accum=(kt == 0))
                                T.evaluate(T.call_extern("handle", "n2_cube_m_mte1"))
                        else:
                            if is_wide:
                                T.gemm(xn_l1_1, wd32_l1_1, c0_l0c_32, transpose_B=True, clear_accum=(kt == 0))
                                T.evaluate(T.call_extern("handle", "n2_cube_m_mte1"))
                            elif (not is_gate) or has_gate:
                                T.gemm(xn_l1_1, wd16_l1_1, c0_l0c_16, transpose_B=True, clear_accum=(kt == 0))
                                T.evaluate(T.call_extern("handle", "n2_cube_m_mte1"))

                        if kt + 2 < k_steps_c0:
                            T.evaluate(T.call_extern("handle", "n2_mte1_mte2_notify", cur_s))

                    T.evaluate(T.call_extern("handle", "n2_cube_m_fix"))
                    if is_wide:
                        T.copy(c0_l0c_32, C0Ws[block, 0:C0_MB_PAD, 0:32])
                    elif (not is_gate) or has_gate:
                        T.copy(c0_l0c_16, C0Ws[block, 0:C0_MB_PAD, 0:16])
                    T.evaluate(T.call_extern("handle", "n2_aic_arrive_aiv", 9))

                with T.Vector(2) as sid:
                    T.evaluate(T.call_extern("handle", "n2_aiv_wait_aic", 9))
                    r0_sub = sid * 84
                    if is_wide:
                        T.copy(C0Ws[block, r0_sub : r0_sub + 84, 0:32], down32_ub[0:84, 0:32])
                        T.evaluate(T.call_extern("handle", "n2_mte2_v"))
                        T.evaluate(T.call_extern("handle", "n2_c0_silu_n_vf", T.access_ptr(down32_ub[0, 0], "r"), T.access_ptr(act32_ub[0, 0], "w"), 84 * 32))
                        T.evaluate(T.call_extern("handle", "n2_v_mte3"))
                        T.copy(act32_ub[0:84, 0:32], ActWs[m0 + r0_sub : m0 + r0_sub + 84, n_start : n_start + 32])
                        T.evaluate(T.call_extern("handle", "n2_mte3_v"))
                    elif not is_gate:
                        T.copy(C0Ws[block, r0_sub : r0_sub + 84, 0:16], down16_ub[0:84, 0:16])
                        T.evaluate(T.call_extern("handle", "n2_mte2_v"))
                        T.evaluate(T.call_extern("handle", "n2_c0_silu_n_vf", T.access_ptr(down16_ub[0, 0], "r"), T.access_ptr(act16_ub[0, 0], "w"), 84 * 16))
                        T.evaluate(T.call_extern("handle", "n2_v_mte3"))
                        T.copy(act16_ub[0:84, 0:16], ActWs[m0 + r0_sub : m0 + r0_sub + 84, n_start : n_start + 16])
                        T.evaluate(T.call_extern("handle", "n2_mte3_v"))
                    elif has_gate:
                        T.copy(C0Ws[block, r0_sub : r0_sub + 84, 0:16], down16_ub[0:84, 0:16])
                        T.evaluate(T.call_extern("handle", "n2_mte2_v"))
                        T.evaluate(T.call_extern("handle", "n2_c0_gate_n_vf", T.access_ptr(down16_ub[0, 0], "r"), T.access_ptr(act16_ub[0, 0], "w"), 84 * 16))
                        T.evaluate(T.call_extern("handle", "n2_v_mte3"))
                        T.copy(act16_ub[0:84, 0:C_CH], Inject[m0 + r0_sub : m0 + r0_sub + 84, 0:C_CH])
                        T.evaluate(T.call_extern("handle", "n2_mte3_v"))

        return tgr_c0_kernel

    return mk


def make_tgr_c1_kernel() -> Any:
    import tilelang
    import tilelang.ascend.language as T

    @tilelang.jit(target="ascend", pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False})
    def mk():
        @T.prim_func
        def tgr_c1_kernel(
            ActWs: T.Tensor((M_TOTAL, R_DIM), "bfloat16"),
            WUp: T.Tensor((C_CH, H_DIM, R_DIM), "bfloat16"),
            XnWs: T.Tensor((C0_M_GROUPS, C0_MB_PAD, D_DIM), "bfloat16"),
            Mixed: T.Tensor((M_TOTAL, H_DIM), "bfloat16"),
            C1Ws: T.Tensor((BLOCKS, 2, C_CH, C1_MT, C1_BH_MAX), "float32"),
        ) -> None:
            with T.Kernel(BLOCKS) as block:
                T.import_source(_N2_CPP_HEADER)
                # 1 M-Group x 28 N-Cores: block=0..15 -> 80 cols (1280); block=16..27 -> 64 cols (768)
                is_wide = block < 16
                h0 = T.if_then_else(block < 16, block * 80, 1280 + (block - 16) * 64)

                # Pin 4x2D WUp tiles (160 KB or 128 KB) resident in L1 across all 7 M-rounds!
                wu80_0 = T.alloc_l1((80, R_DIM), "bfloat16")
                wu80_1 = T.alloc_l1((80, R_DIM), "bfloat16")
                wu80_2 = T.alloc_l1((80, R_DIM), "bfloat16")
                wu80_3 = T.alloc_l1((80, R_DIM), "bfloat16")
                wu64_0 = T.alloc_l1((64, R_DIM), "bfloat16")
                wu64_1 = T.alloc_l1((64, R_DIM), "bfloat16")
                wu64_2 = T.alloc_l1((64, R_DIM), "bfloat16")
                wu64_3 = T.alloc_l1((64, R_DIM), "bfloat16")
                act_l1_0 = T.alloc_l1((C1_MT, R_DIM), "bfloat16")      # 24 KB
                act_l1_1 = T.alloc_l1((C1_MT, R_DIM), "bfloat16")      # 24 KB
                c1_l0c_80 = T.alloc_l0c((C1_MT, 80), "float32")        # 15 KB
                c1_l0c_64 = T.alloc_l0c((C1_MT, 64), "float32")        # 12 KB

                up80_ub = T.alloc_shared((C_CH, 24, 80), "float32")
                xn80_ub = T.alloc_shared((C_CH, 24, 80), "bfloat16")
                mix80_ub = T.alloc_shared((24, 80), "bfloat16")
                up64_ub = T.alloc_shared((C_CH, 24, 64), "float32")
                xn64_ub = T.alloc_shared((C_CH, 24, 64), "bfloat16")
                mix64_ub = T.alloc_shared((24, 64), "bfloat16")

                with T.Cube():
                    # Load entire WUp once into L1 (stays resident for all 7 M-rounds!)
                    if is_wide:
                        T.copy(WUp[0, h0 : h0 + 80, 0:R_DIM], wu80_0[0:80, 0:R_DIM])
                        T.copy(WUp[1, h0 : h0 + 80, 0:R_DIM], wu80_1[0:80, 0:R_DIM])
                        T.copy(WUp[2, h0 : h0 + 80, 0:R_DIM], wu80_2[0:80, 0:R_DIM])
                        T.copy(WUp[3, h0 : h0 + 80, 0:R_DIM], wu80_3[0:80, 0:R_DIM])
                    else:
                        T.copy(WUp[0, h0 : h0 + 64, 0:R_DIM], wu64_0[0:64, 0:R_DIM])
                        T.copy(WUp[1, h0 : h0 + 64, 0:R_DIM], wu64_1[0:64, 0:R_DIM])
                        T.copy(WUp[2, h0 : h0 + 64, 0:R_DIM], wu64_2[0:64, 0:R_DIM])
                        T.copy(WUp[3, h0 : h0 + 64, 0:R_DIM], wu64_3[0:64, 0:R_DIM])
                    # Prologue: load first M-tile ActWs[0:48] into slot 0
                    T.copy(ActWs[0:C1_MT, 0:R_DIM], act_l1_0[0:C1_MT, 0:R_DIM])
                    T.evaluate(T.call_extern("handle", "n2_mte2_mte1_notify", 0))

                    for mb in T.serial(C1_M_ROUNDS):
                        cur_s = mb % 2
                        nxt_s = (mb + 1) % 2
                        if mb >= 2:
                            T.evaluate(T.call_extern("handle", "n2_aic_wait_aiv", 11))

                        if mb + 1 < C1_M_ROUNDS:
                            m_nxt = (mb + 1) * C1_MT
                            if mb >= 1:
                                T.evaluate(T.call_extern("handle", "n2_mte1_mte2_wait", nxt_s))
                            if nxt_s == 0:
                                T.copy(ActWs[m_nxt : m_nxt + C1_MT, 0:R_DIM], act_l1_0[0:C1_MT, 0:R_DIM])
                            else:
                                T.copy(ActWs[m_nxt : m_nxt + C1_MT, 0:R_DIM], act_l1_1[0:C1_MT, 0:R_DIM])
                            T.evaluate(T.call_extern("handle", "n2_mte2_mte1_notify", nxt_s))

                        T.evaluate(T.call_extern("handle", "n2_mte2_mte1_wait", cur_s))
                        if is_wide:
                            if cur_s == 0:
                                T.gemm(act_l1_0, wu80_0, c1_l0c_80, transpose_B=True, clear_accum=True)
                            else:
                                T.gemm(act_l1_1, wu80_0, c1_l0c_80, transpose_B=True, clear_accum=True)
                            T.evaluate(T.call_extern("handle", "n2_cube_m_fix"))
                            T.evaluate(T.call_extern("handle", "n2_cube_m_mte1"))
                            T.copy(c1_l0c_80, C1Ws[block, cur_s, 0, 0:C1_MT, 0:80])
                            T.evaluate(T.call_extern("handle", "n2_cube_fix_m"))
                        else:
                            if cur_s == 0:
                                T.gemm(act_l1_0, wu64_0, c1_l0c_64, transpose_B=True, clear_accum=True)
                            else:
                                T.gemm(act_l1_1, wu64_0, c1_l0c_64, transpose_B=True, clear_accum=True)
                            T.evaluate(T.call_extern("handle", "n2_cube_m_fix"))
                            T.evaluate(T.call_extern("handle", "n2_cube_m_mte1"))
                            T.copy(c1_l0c_64, C1Ws[block, cur_s, 0, 0:C1_MT, 0:64])
                            T.evaluate(T.call_extern("handle", "n2_cube_fix_m"))
                        if is_wide:
                            if cur_s == 0:
                                T.gemm(act_l1_0, wu80_1, c1_l0c_80, transpose_B=True, clear_accum=True)
                            else:
                                T.gemm(act_l1_1, wu80_1, c1_l0c_80, transpose_B=True, clear_accum=True)
                            T.evaluate(T.call_extern("handle", "n2_cube_m_fix"))
                            T.evaluate(T.call_extern("handle", "n2_cube_m_mte1"))
                            T.copy(c1_l0c_80, C1Ws[block, cur_s, 1, 0:C1_MT, 0:80])
                            T.evaluate(T.call_extern("handle", "n2_cube_fix_m"))
                        else:
                            if cur_s == 0:
                                T.gemm(act_l1_0, wu64_1, c1_l0c_64, transpose_B=True, clear_accum=True)
                            else:
                                T.gemm(act_l1_1, wu64_1, c1_l0c_64, transpose_B=True, clear_accum=True)
                            T.evaluate(T.call_extern("handle", "n2_cube_m_fix"))
                            T.evaluate(T.call_extern("handle", "n2_cube_m_mte1"))
                            T.copy(c1_l0c_64, C1Ws[block, cur_s, 1, 0:C1_MT, 0:64])
                            T.evaluate(T.call_extern("handle", "n2_cube_fix_m"))
                        if is_wide:
                            if cur_s == 0:
                                T.gemm(act_l1_0, wu80_2, c1_l0c_80, transpose_B=True, clear_accum=True)
                            else:
                                T.gemm(act_l1_1, wu80_2, c1_l0c_80, transpose_B=True, clear_accum=True)
                            T.evaluate(T.call_extern("handle", "n2_cube_m_fix"))
                            T.evaluate(T.call_extern("handle", "n2_cube_m_mte1"))
                            T.copy(c1_l0c_80, C1Ws[block, cur_s, 2, 0:C1_MT, 0:80])
                            T.evaluate(T.call_extern("handle", "n2_cube_fix_m"))
                        else:
                            if cur_s == 0:
                                T.gemm(act_l1_0, wu64_2, c1_l0c_64, transpose_B=True, clear_accum=True)
                            else:
                                T.gemm(act_l1_1, wu64_2, c1_l0c_64, transpose_B=True, clear_accum=True)
                            T.evaluate(T.call_extern("handle", "n2_cube_m_fix"))
                            T.evaluate(T.call_extern("handle", "n2_cube_m_mte1"))
                            T.copy(c1_l0c_64, C1Ws[block, cur_s, 2, 0:C1_MT, 0:64])
                            T.evaluate(T.call_extern("handle", "n2_cube_fix_m"))
                        if is_wide:
                            if cur_s == 0:
                                T.gemm(act_l1_0, wu80_3, c1_l0c_80, transpose_B=True, clear_accum=True)
                            else:
                                T.gemm(act_l1_1, wu80_3, c1_l0c_80, transpose_B=True, clear_accum=True)
                            T.evaluate(T.call_extern("handle", "n2_cube_m_fix"))
                            T.evaluate(T.call_extern("handle", "n2_cube_m_mte1"))
                            T.copy(c1_l0c_80, C1Ws[block, cur_s, 3, 0:C1_MT, 0:80])
                            T.evaluate(T.call_extern("handle", "n2_cube_fix_m"))
                        else:
                            if cur_s == 0:
                                T.gemm(act_l1_0, wu64_3, c1_l0c_64, transpose_B=True, clear_accum=True)
                            else:
                                T.gemm(act_l1_1, wu64_3, c1_l0c_64, transpose_B=True, clear_accum=True)
                            T.evaluate(T.call_extern("handle", "n2_cube_m_fix"))
                            T.evaluate(T.call_extern("handle", "n2_cube_m_mte1"))
                            T.copy(c1_l0c_64, C1Ws[block, cur_s, 3, 0:C1_MT, 0:64])
                            T.evaluate(T.call_extern("handle", "n2_cube_fix_m"))

                        if mb + 2 < C1_M_ROUNDS:
                            T.evaluate(T.call_extern("handle", "n2_mte1_mte2_notify", cur_s))
                        T.evaluate(T.call_extern("handle", "n2_aic_arrive_aiv", 12))

                with T.Vector(2) as sid:
                    r0_sub = sid * 24
                    for mb in T.serial(C1_M_ROUNDS):
                        m_base = mb * C1_MT + r0_sub
                        # Note: 168 = 7 * 24! So every 24-row sub-tile sits strictly inside one C0 M-group (0..167 or 168..335)!
                        mg_row = m_base // C0_MB
                        m_loc = m_base % C0_MB
                        cur_s = mb % 2
                        T.evaluate(T.call_extern("handle", "n2_aiv_wait_aic", 12))
                        if is_wide:
                            for c in T.unroll(C_CH):
                                T.copy(C1Ws[block, cur_s, c, r0_sub : r0_sub + 24, 0:80], up80_ub[c, 0:24, 0:80])
                                T.copy(XnWs[mg_row, m_loc : m_loc + 24, c * H_DIM + h0 : c * H_DIM + h0 + 80], xn80_ub[c, 0:24, 0:80])
                            T.evaluate(T.call_extern("handle", "n2_mte2_v"))
                            if mb + 2 < C1_M_ROUNDS:
                                T.evaluate(T.call_extern("handle", "n2_aiv_arrive_aic", 11))
                            T.evaluate(
                                T.call_extern(
                                    "handle", "n2_c1_mix_n_vf",
                                    T.access_ptr(up80_ub[0, 0, 0], "r"),
                                    T.access_ptr(xn80_ub[0, 0, 0], "r"),
                                    T.access_ptr(mix80_ub[0, 0], "w"),
                                    24 * 80,
                                )
                            )
                            T.evaluate(T.call_extern("handle", "n2_v_mte3"))
                            T.copy(mix80_ub[0:24, 0:80], Mixed[m_base : m_base + 24, h0 : h0 + 80])
                        else:
                            for c in T.unroll(C_CH):
                                T.copy(C1Ws[block, cur_s, c, r0_sub : r0_sub + 24, 0:64], up64_ub[c, 0:24, 0:64])
                                T.copy(XnWs[mg_row, m_loc : m_loc + 24, c * H_DIM + h0 : c * H_DIM + h0 + 64], xn64_ub[c, 0:24, 0:64])
                            T.evaluate(T.call_extern("handle", "n2_mte2_v"))
                            if mb + 2 < C1_M_ROUNDS:
                                T.evaluate(T.call_extern("handle", "n2_aiv_arrive_aic", 11))
                            T.evaluate(
                                T.call_extern(
                                    "handle", "n2_c1_mix_n_vf",
                                    T.access_ptr(up64_ub[0, 0, 0], "r"),
                                    T.access_ptr(xn64_ub[0, 0, 0], "r"),
                                    T.access_ptr(mix64_ub[0, 0], "w"),
                                    24 * 64,
                                )
                            )
                            T.evaluate(T.call_extern("handle", "n2_v_mte3"))
                            T.copy(mix64_ub[0:24, 0:64], Mixed[m_base : m_base + 24, h0 : h0 + 64])
                        T.evaluate(T.call_extern("handle", "n2_mte3_v"))
                        T.evaluate(T.call_extern("handle", "n2_v_mte2"))

        return tgr_c1_kernel

    return mk


def _compile_one(kern_fn: Any, out_dir: Path, tag: str, progs: int) -> Path:
    import tilelang
    from tilelang.contrib.bisheng import compile_ascend

    out_dir.mkdir(parents=True, exist_ok=True)
    cpp_path = out_dir / f"{tag}.cpp"
    elf_path = out_dir / f"{tag}.elf"
    meta_path = elf_path.with_suffix(".meta.json")

    tl_inc = str(Path(tilelang.__file__).resolve().parent.parent / "src")
    if not (Path(tl_inc) / "tl_templates").is_dir():
        tl_inc = str(Path(tilelang.__file__).resolve().parent / "src")
    cann_inc = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest") + "/include"

    t0 = time.time()
    src = kern_fn().get_kernel_source()
    cpp_path.write_text(src, encoding="utf-8")
    m = re.search(r"__global__\s+(?:__aicore__|__vector__|__mix__\([^)]*\))\s+void\s+(\w+)\s*\(([^)]*)\)", src)
    assert m is not None, f"Failed to parse signature for {tag}"
    sym = m.group(1)
    param_order = [tok.strip().split()[-1].lstrip("*") for tok in m.group(2).split(",") if tok.strip()]
    print(f"[N2-EXPORT] {tag} ({len(src)} B) sym={sym} progs={progs} params={len(param_order)} in {time.time() - t0:.2f}s", flush=True)

    t1 = time.time()
    out_bin = compile_ascend(src, target_format="aibin", options=[f"-I{tl_inc}", f"-I{cann_inc}"])
    if isinstance(out_bin, (bytes, bytearray)):
        elf_path.write_bytes(out_bin)
    elif isinstance(out_bin, str) and os.path.isfile(out_bin):
        shutil.copy2(out_bin, elf_path)
    else:
        raise RuntimeError(f"Unexpected compile_ascend return: {type(out_bin)}")

    sha = hashlib.sha256(elf_path.read_bytes()).hexdigest()
    meta_path.write_text(json.dumps({"symbol": sym, "progs": progs, "param_order": param_order, "sha256": sha}, indent=2), encoding="utf-8")
    print(f"[N2-ELF] {elf_path} ({elf_path.stat().st_size} B, sha256={sha[:16]}) in {time.time() - t1:.2f}s", flush=True)
    return elf_path


def build_tgr_n2_chain(out_dir: str | Path, *, has_prev: bool = True, has_gate: bool = True, has_gamma: bool = True, eps: float = 1e-6) -> tuple[Path, Path, Path]:
    out_dir = Path(out_dir)
    e_v0 = _compile_one(make_tgr_v0_kernel(has_prev=has_prev, has_gamma=has_gamma, eps=eps), out_dir, f"tgr_v0_p{int(has_prev)}", V0_BLOCKS)
    e_c0 = _compile_one(make_tgr_c0_kernel(has_gate=has_gate), out_dir, f"tgr_c0_g{int(has_gate)}", BLOCKS)
    e_c1 = _compile_one(make_tgr_c1_kernel(), out_dir, "tgr_c1", BLOCKS)
    return e_v0, e_c0, e_c1
