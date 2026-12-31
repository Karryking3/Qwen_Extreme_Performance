"""Phase 7 v4: Single-Kernel Fused 28-AIC + 56-AIV Direct-ELF for TextGatedResidual M=336.

v4 Surgical Optimizations targeting <= 42 us/call (from v3.1 58.04 us = V0 12.96 + C0_tail 21.55 + C1 23.53):
  1. C0_BK doubled 256 -> 512 (K-steps 32 -> 16, row burst 512B -> 1024B) + Gate core reuses wd32_l1/c0_l0c_32.
  2. Unified 80-col C1 buffers (eliminates wu64/up64/xn64/mix64 -> saves 128 KB L1 + 52.3 KB UB!).
     Blocks 16..27 load/store first 64 cols cleanly with zero OOB and zero external WUp padding.
  3. True double-buffered C1 up80_dc{0,1}_c{0..3} + mix80_ub[2] (total static UB = 222.7 KB < 256 KB,
     total static L1 = 496 KB < 512 KB) -> full 7-round Cube || Vector overlap!
  4. Verified exact TextGatedResidual math (MAE beats online W1-B on CPU FP64 golden reference).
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
PINJ_PAD_M = 352  # 352 * 4 = 1408, divisible by 128 for N2_LOAD_BF16_128

BLOCKS = 28
C0_M_GROUPS = 3
C0_N_CORES = 9          # 8 Down cores (32 cols each = 256) + 1 Gate core (32 cols padded, 4 valid)
C0_MB = 112             # 3 * 112 = 336 exact (7 * 16, zero padding!)
C0_BK = 512             # 16 K-steps! L1 DB = 2*(112*512 + 32*512)*2B = 288 KB

C1_MT = 48              # 7 * 48 = 336 exact (zero padding!)
C1_M_ROUNDS = M_TOTAL // C1_MT  # 7
C1_BH_MAX = 80          # block 0..15 -> 80 cols (1280), block 16..27 -> 64 cols (768) => 2048 exact

_TGR_SINGLE_CPP_HEADER = r'''
#include <tl_templates/ascend/simd_inst.h>

// Auto-detected or standard dav-3510 AIV-only SyncAll barrier (injected at build time if needed)
__TGR_SYNC_ALL_IMPL__

// Intra-block AIC <-> 2xAIV sync (verified in Champion #7, N-1 v3.1, Stage 3)
__aicore__ inline void n2_aiv_arrive_aic_mte3(int32_t ch) {
  if (ch == 11) asc_sync_intra_arrive(PIPE_MTE3, 11);
  else          asc_sync_intra_arrive(PIPE_MTE3, 13);
}
__aicore__ inline void n2_aiv_arrive_aic_v(int32_t ch) {
  if (ch == 10) asc_sync_intra_arrive(PIPE_V, 10);
  else          asc_sync_intra_arrive(PIPE_V, 12);
}
__aicore__ inline void n2_aic_wait_aiv_mte2(int32_t ch) {
  if (ch == 11) { asc_sync_intra_wait(PIPE_MTE2, 11); asc_sync_intra_wait(PIPE_MTE2, 27); }
  else          { asc_sync_intra_wait(PIPE_MTE2, 13); asc_sync_intra_wait(PIPE_MTE2, 29); }
}
__aicore__ inline void n2_aic_wait_aiv_fix(int32_t ch) {
  if (ch == 10) { asc_sync_intra_wait(PIPE_FIX, 10); asc_sync_intra_wait(PIPE_FIX, 26); }
  else          { asc_sync_intra_wait(PIPE_FIX, 12); asc_sync_intra_wait(PIPE_FIX, 28); }
}
__aicore__ inline void n2_aic_arrive_aiv_fix(int32_t ch) {
  if (ch == 9)  { asc_sync_intra_arrive(PIPE_FIX, 9);  asc_sync_intra_arrive(PIPE_FIX, 25); }
  else          { asc_sync_intra_arrive(PIPE_FIX, 14); asc_sync_intra_arrive(PIPE_FIX, 30); }
}
__aicore__ inline void n2_aiv_wait_aic_v(int32_t ch) {
  if (ch == 9)  asc_sync_intra_wait(PIPE_V, 9);
  else          asc_sync_intra_wait(PIPE_V, 14);
}

// Cube L1 double-buffer syncs
__aicore__ inline void n2_mte2_mte1_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(6));
  else        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(7));
}
__aicore__ inline void n2_mte2_mte1_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(6));
  else        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(7));
}
__aicore__ inline void n2_mte1_mte2_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(6));
  else        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(7));
}
__aicore__ inline void n2_mte1_mte2_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(6));
  else        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(7));
}
__aicore__ inline void n2_cube_m_fix() {
  asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(6));
  asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(6));
}
__aicore__ inline void n2_cube_m_fix_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(4));
  else        asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(5));
}
__aicore__ inline void n2_cube_m_fix_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(4));
  else        asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(5));
}
__aicore__ inline void n2_cube_fix_m_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(4));
  else        asc_sync_notify(PIPE_FIX, PIPE_M, static_cast<event_t>(5));
}
__aicore__ inline void n2_cube_fix_m_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(4));
  else        asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(5));
}

// Vector ping-pong syncs
__aicore__ inline void n2_mte2_v_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(2));
  else        asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(3));
}
__aicore__ inline void n2_mte2_v_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(2));
  else        asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(3));
}
__aicore__ inline void n2_v_mte2_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
  else        asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(3));
}
__aicore__ inline void n2_v_mte2_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
  else        asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(3));
}
__aicore__ inline void n2_v_mte3_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(4));
  else        asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(5));
}
__aicore__ inline void n2_v_mte3_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(4));
  else        asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(5));
}
__aicore__ inline void n2_mte3_v_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
  else        asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
}
__aicore__ inline void n2_mte3_v_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
  else        asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
}
__aicore__ inline void n2_mte2_v() {
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
}
__aicore__ inline void n2_v_mte3() {
  asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
}
__aicore__ inline void n2_mte3_v() {
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
}
__aicore__ inline void n2_v_s() {
  asc_sync_notify(PIPE_V, PIPE_S, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_S, static_cast<event_t>(0));
}
__aicore__ inline void n2_s_v() {
  asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(0));
}

__aicore__ inline float n2_fast_rsqrt_f32(float x) {
  union { float f; uint32_t i; } u;
  u.f = x;
  u.i = 0x5f3759dfu - (u.i >> 1);
  float y = u.f;
  float xh = 0.5f * x;
  y = y * (1.5f - xh * y * y);
  y = y * (1.5f - xh * y * y);
  y = y * (1.5f - xh * y * y);
  return y;
}

__aicore__ inline void n2_compute_inv_rms_4ch_s(__ubuf__ void* sq_v, float eps) {
  __ubuf__ float* sq = (__ubuf__ float*)sq_v;
  sq[0] = n2_fast_rsqrt_f32(sq[0] * (1.0f / 2048.0f) + eps);
  sq[1] = n2_fast_rsqrt_f32(sq[1] * (1.0f / 2048.0f) + eps);
  sq[2] = n2_fast_rsqrt_f32(sq[2] * (1.0f / 2048.0f) + eps);
  sq[3] = n2_fast_rsqrt_f32(sq[3] * (1.0f / 2048.0f) + eps);
}

#define N2_LOAD_BF16_128(ptr, out0, out1) \
  do { \
    auto _raw = simd_inst::vlds_norm<bfloat16_t>((ptr), 0); \
    auto _ev = simd_inst::vcvt<float>(_raw, bf16mask, PART_EVEN, MODE_ZEROING); \
    auto _od = simd_inst::vcvt<float>(_raw, bf16mask, PART_ODD, MODE_ZEROING); \
    auto _pr = simd_inst::vintlv(_ev, _od); \
    (out0) = _pr.v0; \
    (out1) = _pr.v1; \
  } while (0)

#define N2_STORE_BF16_128(in0, in1, dst) \
  do { \
    auto _b0 = simd_inst::vcvt<bfloat16_t>((in0), all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING); \
    auto _b1 = simd_inst::vcvt<bfloat16_t>((in1), all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING); \
    simd_inst::vsts_pack_b32(_b0, (dst), 0, all32); \
    simd_inst::vsts_pack_b32(_b1, (dst) + 64, 0, all32); \
  } while (0)

__simd_vf__ inline void n2_add_one_f32_vf(__ubuf__ void* buf_v, int32_t total_n) {
  __ubuf__ float* Buf = (__ubuf__ float*)buf_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  for (int32_t off = 0; off < total_n; off += 64) {
    auto v = simd_inst::vlds_norm<float>(Buf + off, 0);
    auto r = simd_inst::vadds(v, 1.0f, all32, MODE_ZEROING);
    simd_inst::vsts_norm(r, Buf + off, 0, all32);
  }
}

__simd_vf__ inline void n2_bf16_to_f32_vf(__ubuf__ void* in_v, __ubuf__ void* out_v, int32_t total_n) {
  __ubuf__ bfloat16_t* In = (__ubuf__ bfloat16_t*)in_v;
  __ubuf__ float* Out = (__ubuf__ float*)out_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  for (int32_t off = 0; off < total_n; off += 128) {
    auto raw = simd_inst::vlds_norm<bfloat16_t>(In + off, 0);
    auto ev = simd_inst::vcvt<float>(raw, bf16mask, PART_EVEN, MODE_ZEROING);
    auto od = simd_inst::vcvt<float>(raw, bf16mask, PART_ODD, MODE_ZEROING);
    auto pr = simd_inst::vintlv(ev, od);
    simd_inst::vsts_norm(pr.v0, Out + off, 0, all32);
    simd_inst::vsts_norm(pr.v1, Out + off + 64, 0, all32);
  }
}

// Batched 4-channel combine + sqsum for 1 full token row (4 x 2048) -> writes sq[0..3]
__simd_vf__ inline void n2_v0_combine_sqsum_row_vf(
    __ubuf__ void* x_row_v, __ubuf__ void* pblk_v, __ubuf__ void* pinj_row_f32_v,
    __ubuf__ void* sq_v, int32_t has_prev) {
  __ubuf__ bfloat16_t* Xb = (__ubuf__ bfloat16_t*)x_row_v;
  __ubuf__ bfloat16_t* Pb = (__ubuf__ bfloat16_t*)pblk_v;
  __ubuf__ float* Pinj = (__ubuf__ float*)pinj_row_f32_v;
  __ubuf__ float* sq = (__ubuf__ float*)sq_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool one32 = asc_create_mask_b32(PAT_VL1);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);

  for (int32_t c = 0; c < 4; ++c) {
    auto acc = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
    auto inj_v = simd_inst::vlds_brc_elem<float>(Pinj + c, 0);
    __ubuf__ bfloat16_t* Xc = Xb + c * 2048;
    for (int32_t off = 0; off < 2048; off += 128) {
      decltype(acc) x0, x1;
      N2_LOAD_BF16_128(Xc + off, x0, x1);
      if (has_prev) {
        decltype(acc) p0, p1;
        N2_LOAD_BF16_128(Pb + off, p0, p1);
        auto c0 = simd_inst::vadd(x0, simd_inst::vmul(p0, inj_v, all32, MODE_ZEROING), all32, MODE_ZEROING);
        auto c1 = simd_inst::vadd(x1, simd_inst::vmul(p1, inj_v, all32, MODE_ZEROING), all32, MODE_ZEROING);
        auto cb0 = simd_inst::vcvt<bfloat16_t>(c0, all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
        auto cb1 = simd_inst::vcvt<bfloat16_t>(c1, all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
        simd_inst::vsts_pack_b32(cb0, Xc + off, 0, all32);
        simd_inst::vsts_pack_b32(cb1, Xc + off + 64, 0, all32);
        x0 = simd_inst::vcvt<float>(cb0, bf16mask, PART_EVEN, MODE_ZEROING);
        x1 = simd_inst::vcvt<float>(cb1, bf16mask, PART_EVEN, MODE_ZEROING);
      }
      acc = simd_inst::vadd(acc, simd_inst::vmul(x0, x0, all32, MODE_ZEROING), all32, MODE_ZEROING);
      acc = simd_inst::vadd(acc, simd_inst::vmul(x1, x1, all32, MODE_ZEROING), all32, MODE_ZEROING);
    }
    auto total = simd_inst::vcadd(acc, all32, MODE_ZEROING);
    simd_inst::vsts_1st(total, sq + c, 0, one32);
  }
}

// Batched 4-channel norm * (1 + gamma) for 1 full token row (4 x 2048)
__simd_vf__ inline void n2_v0_norm_scale_row_vf(
    __ubuf__ void* x_row_v, __ubuf__ void* gam_v, __ubuf__ void* sq_v,
    __ubuf__ void* xn_row_v, int32_t has_gamma) {
  __ubuf__ bfloat16_t* Xb = (__ubuf__ bfloat16_t*)x_row_v;
  __ubuf__ float* Gam = (__ubuf__ float*)gam_v;
  __ubuf__ float* sq = (__ubuf__ float*)sq_v;
  __ubuf__ bfloat16_t* Xnb = (__ubuf__ bfloat16_t*)xn_row_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);

  for (int32_t c = 0; c < 4; ++c) {
    auto irms = simd_inst::vlds_brc_elem<float>(sq + c, 0);
    __ubuf__ bfloat16_t* Xc = Xb + c * 2048;
    __ubuf__ float* Gc = Gam + c * 2048;
    __ubuf__ bfloat16_t* Xnc = Xnb + c * 2048;
    for (int32_t off = 0; off < 2048; off += 128) {
      decltype(irms) x0, x1;
      N2_LOAD_BF16_128(Xc + off, x0, x1);
      auto n0 = simd_inst::vmul(x0, irms, all32, MODE_ZEROING);
      auto n1 = simd_inst::vmul(x1, irms, all32, MODE_ZEROING);
      if (has_gamma) {
        auto g0 = simd_inst::vlds_norm<float>(Gc + off, 0);
        auto g1 = simd_inst::vlds_norm<float>(Gc + off + 64, 0);
        n0 = simd_inst::vmul(n0, g0, all32, MODE_ZEROING);
        n1 = simd_inst::vmul(n1, g1, all32, MODE_ZEROING);
      }
      N2_STORE_BF16_128(n0, n1, Xnc + off);
    }
  }
}

__simd_vf__ inline void n2_c0_silu_n_vf(__ubuf__ void* in_v, __ubuf__ void* out_v, int32_t total_n) {
  __ubuf__ float* In = (__ubuf__ float*)in_v;
  __ubuf__ bfloat16_t* Out = (__ubuf__ bfloat16_t*)out_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  auto zero = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  for (int32_t off = 0; off < total_n; off += 64) {
    auto z = simd_inst::vmuls(simd_inst::vlds_norm<float>(In + off, 0), 0.25f, all32, MODE_ZEROING);
    auto e = simd_inst::vexpdif(simd_inst::vmuls(z, -1.0f, all32, MODE_ZEROING), zero, all32);
    auto y = simd_inst::vdiv_0ulp_ftz_true(z, simd_inst::vadds(e, 1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING);
    auto b = simd_inst::vcvt<bfloat16_t>(y, all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_pack_b32(b, Out + off, 0, all32);
  }
}

__simd_vf__ inline void n2_c0_gate_n_vf(__ubuf__ void* in_v, __ubuf__ void* out_v, int32_t total_n) {
  __ubuf__ float* In = (__ubuf__ float*)in_v;
  __ubuf__ bfloat16_t* Out = (__ubuf__ bfloat16_t*)out_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  auto zero = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto two = simd_inst::vdup<float>(2.0f, all32, MODE_ZEROING);
  for (int32_t off = 0; off < total_n; off += 64) {
    auto z = simd_inst::vmuls(simd_inst::vlds_norm<float>(In + off, 0), 0.25f, all32, MODE_ZEROING);
    auto e = simd_inst::vexpdif(simd_inst::vmuls(z, -1.0f, all32, MODE_ZEROING), zero, all32);
    auto y = simd_inst::vdiv_0ulp_ftz_true(two, simd_inst::vadds(e, 1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING);
    auto b = simd_inst::vcvt<bfloat16_t>(y, all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_pack_b32(b, Out + off, 0, all32);
  }
}

// C1 Vector: 0.25 * sum_c(sigmoid(up[c]) * xn[c]) -> mixed[24, 80] bf16 (streamlined sigmoid)
__simd_vf__ inline void n2_c1_mix_n_vf(
    __ubuf__ void* up0_v, __ubuf__ void* up1_v, __ubuf__ void* up2_v, __ubuf__ void* up3_v,
    __ubuf__ void* xn_v, __ubuf__ void* mix_v, int32_t n_elems) {
  __ubuf__ float* Ups[4] = {
      (__ubuf__ float*)up0_v, (__ubuf__ float*)up1_v, (__ubuf__ float*)up2_v, (__ubuf__ float*)up3_v
  };
  __ubuf__ bfloat16_t* Xnb = (__ubuf__ bfloat16_t*)xn_v;
  __ubuf__ bfloat16_t* Mb = (__ubuf__ bfloat16_t*)mix_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  auto zero = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto one = simd_inst::vdup<float>(1.0f, all32, MODE_ZEROING);

  for (int32_t off = 0; off < n_elems; off += 128) {
    auto acc0 = zero;
    auto acc1 = zero;
    for (int32_t c = 0; c < 4; ++c) {
      auto u0 = simd_inst::vlds_norm<float>(Ups[c] + off, 0);
      auto u1 = simd_inst::vlds_norm<float>(Ups[c] + off + 64, 0);
      auto eu0 = simd_inst::vexpdif(simd_inst::vmuls(u0, -1.0f, all32, MODE_ZEROING), zero, all32);
      auto eu1 = simd_inst::vexpdif(simd_inst::vmuls(u1, -1.0f, all32, MODE_ZEROING), zero, all32);
      auto s0 = simd_inst::vdiv_0ulp_ftz_true(one, simd_inst::vadds(eu0, 1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING);
      auto s1 = simd_inst::vdiv_0ulp_ftz_true(one, simd_inst::vadds(eu1, 1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING);
      decltype(zero) x0, x1;
      N2_LOAD_BF16_128(Xnb + c * n_elems + off, x0, x1);
      acc0 = simd_inst::vadd(acc0, simd_inst::vmul(s0, x0, all32, MODE_ZEROING), all32, MODE_ZEROING);
      acc1 = simd_inst::vadd(acc1, simd_inst::vmul(s1, x1, all32, MODE_ZEROING), all32, MODE_ZEROING);
    }
    acc0 = simd_inst::vmuls(acc0, 0.25f, all32, MODE_ZEROING);
    acc1 = simd_inst::vmuls(acc1, 0.25f, all32, MODE_ZEROING);
    N2_STORE_BF16_128(acc0, acc1, Mb + off);
  }
}
'''


def _detect_sync_all_impl(tl_inc: str, cann_inc: str) -> str:
    """Inspect container tl_inc & cann_inc headers for exact dav-3510 AIV SyncAll primitive."""
    hits: list[str] = []
    found_sync_all = False
    found_wait_flag_dev_pipe = False
    search_roots = [
        Path(tl_inc) / "tl_templates" / "ascend",
        Path(cann_inc),
        Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")) / "compiler" / "tikcpp",
    ]
    pat = re.compile(r"[^\n]*(?:asc_sync_inter|asc_sync_all|asc_sync_barrier|wait_flag_dev_pipe|sync_all_aiv)[^\n]*")
    for root in search_roots:
        if not root.is_dir():
            continue
        for hdr in root.rglob("*.h"):
            try:
                txt = hdr.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if "asc_sync_inter" in txt or "asc_sync_all" in txt or "wait_flag_dev_pipe" in txt:
                for m in pat.findall(txt):
                    line = m.strip()
                    if line and len(hits) < 25:
                        hits.append(f"{hdr.name}: {line}")
                    if "asc_sync_all(" in line:
                        found_sync_all = True
                    if "wait_flag_dev_pipe" in line:
                        found_wait_flag_dev_pipe = True

    if hits:
        print("[tgr_single_fused] Detected sync header signatures:", flush=True)
        for h in hits[:15]:
            print(f"  {h}", flush=True)

    if found_sync_all:
        return "__aicore__ inline void n2_aiv_sync_all() { asc_sync_all(); pipe_barrier(PIPE_ALL); }"
    if found_wait_flag_dev_pipe:
        return (
            "__aicore__ inline void n2_aiv_sync_all() {\n"
            "  pipe_barrier(PIPE_ALL);\n"
            "  ffts_cross_core_sync(PIPE_MTE3, (static_cast<uint64_t>(14u) << 8) | 1u);\n"
            "  wait_flag_dev_pipe(PIPE_V, 14);\n"
            "  pipe_barrier(PIPE_ALL);\n"
            "}"
        )
    return (
        "__aicore__ inline void n2_aiv_sync_all() {\n"
        "  asc_sync_inter_arrive(PIPE_MTE3, 14);\n"
        "  asc_sync_inter_wait(PIPE_V, 14);\n"
        "  pipe_barrier(PIPE_ALL);\n"
        "}"
    )


def _make_tgr_single_fused_prim(
    *,
    cpp_header: str,
    has_prev: bool = True,
    has_gamma: bool = True,
    has_gate: bool = True,
    eps: float = 1e-6,
    stage_mask: int = 7,
) -> Any:
    import tilelang
    import tilelang.ascend.language as T

    @tilelang.jit(
        target="ascend",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
    )
    def mk():
        @T.prim_func
        def tgr_m336_single_fused_kernel(
            X: T.Tensor((M_TOTAL, C_CH, H_DIM), "bfloat16"),
            Gamma: T.Tensor((C_CH, H_DIM), "float32"),
            PrevBlk: T.Tensor((M_TOTAL, H_DIM), "bfloat16"),
            PrevInj: T.Tensor((M_TOTAL, C_CH), "bfloat16"),
            WDown: T.Tensor((R_DIM, D_DIM), "bfloat16"),
            WGate: T.Tensor((32, D_DIM), "bfloat16"),
            WUp: T.Tensor((C_CH, H_DIM, R_DIM), "bfloat16"),
            XnWs: T.Tensor((M_TOTAL, D_DIM), "bfloat16"),
            ActWs: T.Tensor((M_TOTAL, R_DIM), "bfloat16"),
            Mixed: T.Tensor((M_TOTAL, H_DIM), "bfloat16"),
            Inject: T.Tensor((M_TOTAL, C_CH), "bfloat16"),
        ) -> None:
            with T.Kernel(BLOCKS) as block:
                T.import_source(cpp_header)

                # --- C0 geometry: 3 M-Groups (112 rows each) x 9 N-Cores (8 Down + 1 Gate, all 32-col!) = 27 AICs ---
                c0_active = block < (C0_M_GROUPS * C0_N_CORES)
                mg = block // C0_N_CORES
                nc = block % C0_N_CORES
                is_gate = nc == 8
                m0_c0 = mg * C0_MB
                n0_c0 = nc * 32

                # --- C1 geometry: 1 M-Group x 28 N-Cores (16x80 + 12x64 = 2048 exact, unified 80-col buffers!) ---
                is_wide_c1 = block < 16
                h0_c1 = T.if_then_else(block < 16, block * 80, 1280 + (block - 16) * 64)

                # --- Cube L1 & L0C allocations (Static Total L1 = 496 KB < 512 KB, L0C = 44 KB < 128 KB) ---
                xn_l1_0 = T.alloc_l1((C0_MB, C0_BK), "bfloat16")         # 112 KB (BK=512!)
                xn_l1_1 = T.alloc_l1((C0_MB, C0_BK), "bfloat16")         # 112 KB
                wd32_l1_0 = T.alloc_l1((32, C0_BK), "bfloat16")          #  32 KB (shared by Down & Gate!)
                wd32_l1_1 = T.alloc_l1((32, C0_BK), "bfloat16")          #  32 KB
                c0_l0c_32 = T.alloc_l0c((C0_MB, 32), "float32")          #  14 KB

                wu80_0 = T.alloc_l1((80, R_DIM), "bfloat16")             #  40 KB (unified for all 28 AICs!)
                wu80_1 = T.alloc_l1((80, R_DIM), "bfloat16")             #  40 KB
                wu80_2 = T.alloc_l1((80, R_DIM), "bfloat16")             #  40 KB
                wu80_3 = T.alloc_l1((80, R_DIM), "bfloat16")             #  40 KB
                act_l1_0 = T.alloc_l1((C1_MT, R_DIM), "bfloat16")        #  24 KB
                act_l1_1 = T.alloc_l1((C1_MT, R_DIM), "bfloat16")        #  24 KB
                c1_l0c_80_0 = T.alloc_l0c((C1_MT, 80), "float32")        #  15 KB
                c1_l0c_80_1 = T.alloc_l0c((C1_MT, 80), "float32")        #  15 KB

                # --- Vector UB allocations (Static Total = 222.7 KB < 256 KB, ZERO spill!) ---
                x_ub = T.alloc_shared((2, C_CH, H_DIM), "bfloat16")      # 32.0 KB
                xn_ub = T.alloc_shared((2, C_CH, H_DIM), "bfloat16")     # 32.0 KB
                pblk_ub = T.alloc_shared((2, H_DIM), "bfloat16")         #  8.0 KB
                pinj_all_ub = T.alloc_shared((PINJ_PAD_M, C_CH), "bfloat16")  # 2.8 KB
                pinj_f32_ub = T.alloc_shared((PINJ_PAD_M, C_CH), "float32")   # 5.6 KB
                gam_ub = T.alloc_shared((C_CH, H_DIM), "float32")        # 32.0 KB
                sq_ub = T.alloc_shared((64,), "float32")                 #  0.25 KB

                c0_dc32_ub = T.alloc_shared((C0_MB // 2, 32), "float32") #  7.0 KB
                act32_ub = T.alloc_shared((C0_MB // 2, 32), "bfloat16")  #  3.5 KB

                # True double-buffered whole 2D dual_copy UB buffers (unified 80-col, 61.4 KB total!)
                up80_dc0_c0 = T.alloc_shared((C1_MT // 2, 80), "float32")
                up80_dc0_c1 = T.alloc_shared((C1_MT // 2, 80), "float32")
                up80_dc0_c2 = T.alloc_shared((C1_MT // 2, 80), "float32")
                up80_dc0_c3 = T.alloc_shared((C1_MT // 2, 80), "float32")
                up80_dc1_c0 = T.alloc_shared((C1_MT // 2, 80), "float32")
                up80_dc1_c1 = T.alloc_shared((C1_MT // 2, 80), "float32")
                up80_dc1_c2 = T.alloc_shared((C1_MT // 2, 80), "float32")
                up80_dc1_c3 = T.alloc_shared((C1_MT // 2, 80), "float32")
                xn80_ub = T.alloc_shared((2, C_CH, C1_MT // 2, 80), "bfloat16")  # 30.7 KB
                mix80_ub = T.alloc_shared((2, C1_MT // 2, 80), "bfloat16")       #  7.7 KB

                k_steps_c0 = D_DIM // C0_BK  # 16

                # =========================================================================
                # CUBE (28 AIC): Overlapped C0 (27 AIC, BK=512) -> WUp Pin -> C1 (28 AIC, DB)
                # =========================================================================
                with T.Cube():
                    if (stage_mask & 2) != 0 and c0_active:
                        for w_chk in T.serial(mg + 1):
                            T.evaluate(T.call_extern("handle", "n2_aic_wait_aiv_mte2", 11))

                        # Prologue: load K-step 0 (512 cols) into L1 slot 0
                        T.copy(XnWs[m0_c0 : m0_c0 + C0_MB, 0:C0_BK], xn_l1_0[0:C0_MB, 0:C0_BK])
                        if not is_gate:
                            T.copy(WDown[n0_c0 : n0_c0 + 32, 0:C0_BK], wd32_l1_0[0:32, 0:C0_BK])
                        elif has_gate:
                            T.copy(WGate[0:32, 0:C0_BK], wd32_l1_0[0:32, 0:C0_BK])
                        T.evaluate(T.call_extern("handle", "n2_mte2_mte1_set", 0))

                        for kt in T.serial(k_steps_c0):
                            cur_s = kt % 2
                            nxt_s = (kt + 1) % 2
                            if kt + 1 < k_steps_c0:
                                k_nxt = (kt + 1) * C0_BK
                                if kt >= 1:
                                    T.evaluate(T.call_extern("handle", "n2_mte1_mte2_wait", nxt_s))
                                if nxt_s == 0:
                                    T.copy(XnWs[m0_c0 : m0_c0 + C0_MB, k_nxt : k_nxt + C0_BK], xn_l1_0[0:C0_MB, 0:C0_BK])
                                    if not is_gate:
                                        T.copy(WDown[n0_c0 : n0_c0 + 32, k_nxt : k_nxt + C0_BK], wd32_l1_0[0:32, 0:C0_BK])
                                    elif has_gate:
                                        T.copy(WGate[0:32, k_nxt : k_nxt + C0_BK], wd32_l1_0[0:32, 0:C0_BK])
                                else:
                                    T.copy(XnWs[m0_c0 : m0_c0 + C0_MB, k_nxt : k_nxt + C0_BK], xn_l1_1[0:C0_MB, 0:C0_BK])
                                    if not is_gate:
                                        T.copy(WDown[n0_c0 : n0_c0 + 32, k_nxt : k_nxt + C0_BK], wd32_l1_1[0:32, 0:C0_BK])
                                    elif has_gate:
                                        T.copy(WGate[0:32, k_nxt : k_nxt + C0_BK], wd32_l1_1[0:32, 0:C0_BK])
                                T.evaluate(T.call_extern("handle", "n2_mte2_mte1_set", nxt_s))

                            T.evaluate(T.call_extern("handle", "n2_mte2_mte1_wait", cur_s))
                            if cur_s == 0:
                                if (not is_gate) or has_gate:
                                    T.gemm(xn_l1_0, wd32_l1_0, c0_l0c_32, transpose_B=True, clear_accum=(kt == 0))
                            else:
                                if (not is_gate) or has_gate:
                                    T.gemm(xn_l1_1, wd32_l1_1, c0_l0c_32, transpose_B=True, clear_accum=(kt == 0))

                            if kt + 2 < k_steps_c0:
                                T.evaluate(T.call_extern("handle", "n2_mte1_mte2_set", cur_s))

                        # On-chip L0C -> UB dual_copy (ZERO C0Ws GM round-trip!)
                        T.evaluate(T.call_extern("handle", "n2_cube_m_fix"))
                        if (not is_gate) or has_gate:
                            T.dual_copy(c0_l0c_32, c0_dc32_ub)
                        T.evaluate(T.call_extern("handle", "n2_aic_arrive_aiv_fix", 9))

                        for w_rem in T.serial(C0_M_GROUPS - 1 - mg):
                            T.evaluate(T.call_extern("handle", "n2_aic_wait_aiv_mte2", 11))
                    else:
                        for w_all in T.serial(C0_M_GROUPS):
                            T.evaluate(T.call_extern("handle", "n2_aic_wait_aiv_mte2", 11))

                    # --- Preload WUp (resident in L1!) WHILE AIVs finish C0 ActWs + SyncAll! ---
                    if (stage_mask & 4) != 0:
                        if is_wide_c1:
                            T.copy(WUp[0, h0_c1 : h0_c1 + 80, 0:R_DIM], wu80_0[0:80, 0:R_DIM])
                            T.copy(WUp[1, h0_c1 : h0_c1 + 80, 0:R_DIM], wu80_1[0:80, 0:R_DIM])
                            T.copy(WUp[2, h0_c1 : h0_c1 + 80, 0:R_DIM], wu80_2[0:80, 0:R_DIM])
                            T.copy(WUp[3, h0_c1 : h0_c1 + 80, 0:R_DIM], wu80_3[0:80, 0:R_DIM])
                        else:
                            T.copy(WUp[0, h0_c1 : h0_c1 + 64, 0:R_DIM], wu80_0[0:64, 0:R_DIM])
                            T.copy(WUp[1, h0_c1 : h0_c1 + 64, 0:R_DIM], wu80_1[0:64, 0:R_DIM])
                            T.copy(WUp[2, h0_c1 : h0_c1 + 64, 0:R_DIM], wu80_2[0:64, 0:R_DIM])
                            T.copy(WUp[3, h0_c1 : h0_c1 + 64, 0:R_DIM], wu80_3[0:64, 0:R_DIM])

                    if (stage_mask & 2) != 0:
                        T.evaluate(T.call_extern("handle", "n2_aic_wait_aiv_mte2", 13))

                    # --- C1: 7 M-rounds x 48 rows, WUp pinned in L1, true DB L0C + DB UB! ---
                    if (stage_mask & 4) != 0:
                        T.copy(ActWs[0:C1_MT, 0:R_DIM], act_l1_0[0:C1_MT, 0:R_DIM])
                        T.evaluate(T.call_extern("handle", "n2_mte2_mte1_set", 0))

                        for mr in T.serial(C1_M_ROUNDS):
                            cur_s = mr % 2
                            nxt_s = (mr + 1) % 2
                            if mr + 1 < C1_M_ROUNDS:
                                m_nxt = (mr + 1) * C1_MT
                                if mr >= 1:
                                    T.evaluate(T.call_extern("handle", "n2_mte1_mte2_wait", nxt_s))
                                if nxt_s == 0:
                                    T.copy(ActWs[m_nxt : m_nxt + C1_MT, 0:R_DIM], act_l1_0[0:C1_MT, 0:R_DIM])
                                else:
                                    T.copy(ActWs[m_nxt : m_nxt + C1_MT, 0:R_DIM], act_l1_1[0:C1_MT, 0:R_DIM])
                                T.evaluate(T.call_extern("handle", "n2_mte2_mte1_set", nxt_s))

                            T.evaluate(T.call_extern("handle", "n2_mte2_mte1_wait", cur_s))
                            if mr >= 2:
                                T.evaluate(T.call_extern("handle", "n2_aic_wait_aiv_fix", 10 if cur_s == 0 else 12))

                            # True double-buffered L0C across 4 channels: FIX(c0) || GEMM(c1), FIX(c1) || GEMM(c2), etc.!
                            if cur_s == 0:
                                T.gemm(act_l1_0, wu80_0, c1_l0c_80_0, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_set", 0))
                                T.gemm(act_l1_0, wu80_1, c1_l0c_80_1, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_set", 1))
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_wait", 0))
                                T.dual_copy(c1_l0c_80_0, up80_dc0_c0)
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_set", 0))
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_wait", 0))
                                T.gemm(act_l1_0, wu80_2, c1_l0c_80_0, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_set", 0))
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_wait", 1))
                                T.dual_copy(c1_l0c_80_1, up80_dc0_c1)
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_set", 1))
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_wait", 1))
                                T.gemm(act_l1_0, wu80_3, c1_l0c_80_1, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_set", 1))
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_wait", 0))
                                T.dual_copy(c1_l0c_80_0, up80_dc0_c2)
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_set", 0))
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_wait", 1))
                                T.dual_copy(c1_l0c_80_1, up80_dc0_c3)
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_set", 1))
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_wait", 0))
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_wait", 1))
                            else:
                                T.gemm(act_l1_1, wu80_0, c1_l0c_80_0, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_set", 0))
                                T.gemm(act_l1_1, wu80_1, c1_l0c_80_1, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_set", 1))
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_wait", 0))
                                T.dual_copy(c1_l0c_80_0, up80_dc1_c0)
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_set", 0))
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_wait", 0))
                                T.gemm(act_l1_1, wu80_2, c1_l0c_80_0, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_set", 0))
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_wait", 1))
                                T.dual_copy(c1_l0c_80_1, up80_dc1_c1)
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_set", 1))
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_wait", 1))
                                T.gemm(act_l1_1, wu80_3, c1_l0c_80_1, transpose_B=True, clear_accum=True)
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_set", 1))
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_wait", 0))
                                T.dual_copy(c1_l0c_80_0, up80_dc1_c2)
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_set", 0))
                                T.evaluate(T.call_extern("handle", "n2_cube_m_fix_wait", 1))
                                T.dual_copy(c1_l0c_80_1, up80_dc1_c3)
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_set", 1))
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_wait", 0))
                                T.evaluate(T.call_extern("handle", "n2_cube_fix_m_wait", 1))

                            T.evaluate(T.call_extern("handle", "n2_aic_arrive_aiv_fix", 9 if cur_s == 0 else 14))
                            if mr + 2 < C1_M_ROUNDS:
                                T.evaluate(T.call_extern("handle", "n2_mte1_mte2_set", cur_s))

                # =========================================================================
                # VECTOR (56 AIV): V0 (3x112 chunks, 2 full-row steps/chunk) -> C0 -> C1 DB
                # =========================================================================
                with T.Vector(2) as sid:
                    aid = block * 2 + sid
                    if has_gamma:
                        T.copy(Gamma[0:C_CH, 0:H_DIM], gam_ub[0:C_CH, 0:H_DIM])
                    if has_prev:
                        T.copy(PrevInj[0:M_TOTAL, 0:C_CH], pinj_all_ub[0:M_TOTAL, 0:C_CH])
                    T.evaluate(T.call_extern("handle", "n2_mte2_v"))
                    if has_gamma:
                        T.evaluate(T.call_extern("handle", "n2_add_one_f32_vf", T.access_ptr(gam_ub[0, 0], "rw"), D_DIM))
                    if has_prev:
                        T.evaluate(
                            T.call_extern(
                                "handle", "n2_bf16_to_f32_vf",
                                T.access_ptr(pinj_all_ub[0, 0], "r"),
                                T.access_ptr(pinj_f32_ub[0, 0], "w"),
                                PINJ_PAD_M * C_CH,
                            )
                        )

                    # --- Stage 1: V0 in 3 chunks of 112 rows (2 full-row steps per chunk!) ---
                    for chk in T.serial(C0_M_GROUPS):
                        m_chk_base = chk * C0_MB + aid * 2
                        if has_prev:
                            T.copy(PrevBlk[m_chk_base, 0:H_DIM], pblk_ub[0, 0:H_DIM])
                        T.copy(X[m_chk_base, 0:C_CH, 0:H_DIM], x_ub[0, 0:C_CH, 0:H_DIM])
                        T.evaluate(T.call_extern("handle", "n2_mte2_v_set", 0))

                        for r in T.serial(2):
                            m_glb = m_chk_base + r
                            if r == 0:
                                if has_prev:
                                    T.copy(PrevBlk[m_chk_base + 1, 0:H_DIM], pblk_ub[1, 0:H_DIM])
                                T.copy(X[m_chk_base + 1, 0:C_CH, 0:H_DIM], x_ub[1, 0:C_CH, 0:H_DIM])
                                T.evaluate(T.call_extern("handle", "n2_mte2_v_set", 1))

                            T.evaluate(T.call_extern("handle", "n2_mte2_v_wait", r))
                            T.evaluate(
                                T.call_extern(
                                    "handle", "n2_v0_combine_sqsum_row_vf",
                                    T.access_ptr(x_ub[r, 0, 0], "rw"),
                                    T.access_ptr(pblk_ub[r, 0], "r"),
                                    T.access_ptr(pinj_f32_ub[m_glb, 0], "r"),
                                    T.access_ptr(sq_ub[0], "w"),
                                    1 if has_prev else 0,
                                )
                            )
                            T.evaluate(T.call_extern("handle", "n2_v_s"))
                            T.evaluate(T.call_extern("handle", "n2_compute_inv_rms_4ch_s", T.access_ptr(sq_ub[0], "rw"), T.Cast("float32", eps)))
                            T.evaluate(T.call_extern("handle", "n2_s_v"))
                            T.evaluate(
                                T.call_extern(
                                    "handle", "n2_v0_norm_scale_row_vf",
                                    T.access_ptr(x_ub[r, 0, 0], "r"),
                                    T.access_ptr(gam_ub[0, 0], "r"),
                                    T.access_ptr(sq_ub[0], "r"),
                                    T.access_ptr(xn_ub[r, 0, 0], "w"),
                                    1 if has_gamma else 0,
                                )
                            )
                            T.evaluate(T.call_extern("handle", "n2_v_mte3_set", r))
                            T.evaluate(T.call_extern("handle", "n2_v_mte3_wait", r))

                            if has_prev:
                                T.copy(x_ub[r, 0:C_CH, 0:H_DIM], X[m_glb, 0:C_CH, 0:H_DIM])
                            for c in T.unroll(C_CH):
                                T.copy(xn_ub[r, c, 0:H_DIM], XnWs[m_glb, c * H_DIM : (c + 1) * H_DIM])

                        T.evaluate(T.call_extern("handle", "n2_aiv_sync_all"))
                        T.evaluate(T.call_extern("handle", "n2_aiv_arrive_aic_mte3", 11))

                    # --- Stage 2: C0 Epilogue (unified 32-col dual_copy -> SiLU/Sigmoid -> ActWs / Inject) ---
                    if (stage_mask & 2) != 0:
                        if c0_active:
                            T.evaluate(T.call_extern("handle", "n2_aiv_wait_aic_v", 9))
                            r0_sub = sid * (C0_MB // 2)
                            if not is_gate:
                                T.evaluate(
                                    T.call_extern(
                                        "handle", "n2_c0_silu_n_vf",
                                        T.access_ptr(c0_dc32_ub[0, 0], "r"),
                                        T.access_ptr(act32_ub[0, 0], "w"),
                                        (C0_MB // 2) * 32,
                                    )
                                )
                                T.evaluate(T.call_extern("handle", "n2_v_mte3"))
                                T.copy(act32_ub[0 : C0_MB // 2, 0:32], ActWs[m0_c0 + r0_sub : m0_c0 + r0_sub + C0_MB // 2, n0_c0 : n0_c0 + 32])
                                T.evaluate(T.call_extern("handle", "n2_mte3_v"))
                            elif has_gate:
                                T.evaluate(
                                    T.call_extern(
                                        "handle", "n2_c0_gate_n_vf",
                                        T.access_ptr(c0_dc32_ub[0, 0], "r"),
                                        T.access_ptr(act32_ub[0, 0], "w"),
                                        (C0_MB // 2) * 32,
                                    )
                                )
                                T.evaluate(T.call_extern("handle", "n2_v_mte3"))
                                T.copy(act32_ub[0 : C0_MB // 2, 0:C_CH], Inject[m0_c0 + r0_sub : m0_c0 + r0_sub + C0_MB // 2, 0:C_CH])
                                T.evaluate(T.call_extern("handle", "n2_mte3_v"))

                        T.evaluate(T.call_extern("handle", "n2_aiv_sync_all"))
                        T.evaluate(T.call_extern("handle", "n2_aiv_arrive_aic_mte3", 13))

                    # --- Stage 3: C1 Epilogue (7 M-rounds, full 3-pipe ping-pong MTE2 <-> V <-> MTE3!) ---
                    if (stage_mask & 4) != 0:
                        T.evaluate(T.call_extern("handle", "n2_v_mte2_set", 1))
                        T.evaluate(T.call_extern("handle", "n2_mte3_v_set", 0))
                        T.evaluate(T.call_extern("handle", "n2_mte3_v_set", 1))
                        m_sub0 = sid * (C1_MT // 2)
                        if is_wide_c1:
                            for c in T.unroll(C_CH):
                                T.copy(XnWs[m_sub0 : m_sub0 + C1_MT // 2, c * H_DIM + h0_c1 : c * H_DIM + h0_c1 + 80], xn80_ub[0, c, 0 : C1_MT // 2, 0:80])
                        else:
                            for c in T.unroll(C_CH):
                                T.copy(XnWs[m_sub0 : m_sub0 + C1_MT // 2, c * H_DIM + h0_c1 : c * H_DIM + h0_c1 + 64], xn80_ub[0, c, 0 : C1_MT // 2, 0:64])
                        T.evaluate(T.call_extern("handle", "n2_mte2_v_set", 0))

                        for mr in T.serial(C1_M_ROUNDS):
                            cur_s = mr % 2
                            nxt_s = (mr + 1) % 2
                            m_sub = mr * C1_MT + sid * (C1_MT // 2)
                            if mr + 1 < C1_M_ROUNDS:
                                m_nxt = (mr + 1) * C1_MT + sid * (C1_MT // 2)
                                T.evaluate(T.call_extern("handle", "n2_v_mte2_wait", nxt_s))
                                if is_wide_c1:
                                    for c in T.unroll(C_CH):
                                        T.copy(XnWs[m_nxt : m_nxt + C1_MT // 2, c * H_DIM + h0_c1 : c * H_DIM + h0_c1 + 80], xn80_ub[nxt_s, c, 0 : C1_MT // 2, 0:80])
                                else:
                                    for c in T.unroll(C_CH):
                                        T.copy(XnWs[m_nxt : m_nxt + C1_MT // 2, c * H_DIM + h0_c1 : c * H_DIM + h0_c1 + 64], xn80_ub[nxt_s, c, 0 : C1_MT // 2, 0:64])
                                T.evaluate(T.call_extern("handle", "n2_mte2_v_set", nxt_s))

                            T.evaluate(T.call_extern("handle", "n2_mte2_v_wait", cur_s))
                            T.evaluate(T.call_extern("handle", "n2_mte3_v_wait", cur_s))
                            T.evaluate(T.call_extern("handle", "n2_aiv_wait_aic_v", 9 if cur_s == 0 else 14))

                            if cur_s == 0:
                                T.evaluate(
                                    T.call_extern(
                                        "handle", "n2_c1_mix_n_vf",
                                        T.access_ptr(up80_dc0_c0[0, 0], "r"),
                                        T.access_ptr(up80_dc0_c1[0, 0], "r"),
                                        T.access_ptr(up80_dc0_c2[0, 0], "r"),
                                        T.access_ptr(up80_dc0_c3[0, 0], "r"),
                                        T.access_ptr(xn80_ub[0, 0, 0, 0], "r"),
                                        T.access_ptr(mix80_ub[0, 0, 0], "w"),
                                        (C1_MT // 2) * 80,
                                    )
                                )
                            else:
                                T.evaluate(
                                    T.call_extern(
                                        "handle", "n2_c1_mix_n_vf",
                                        T.access_ptr(up80_dc1_c0[0, 0], "r"),
                                        T.access_ptr(up80_dc1_c1[0, 0], "r"),
                                        T.access_ptr(up80_dc1_c2[0, 0], "r"),
                                        T.access_ptr(up80_dc1_c3[0, 0], "r"),
                                        T.access_ptr(xn80_ub[1, 0, 0, 0], "r"),
                                        T.access_ptr(mix80_ub[1, 0, 0], "w"),
                                        (C1_MT // 2) * 80,
                                    )
                                )
                            T.evaluate(T.call_extern("handle", "n2_v_mte2_set", cur_s))
                            if mr + 2 < C1_M_ROUNDS:
                                T.evaluate(T.call_extern("handle", "n2_aiv_arrive_aic_v", 10 if cur_s == 0 else 12))
                            T.evaluate(T.call_extern("handle", "n2_v_mte3_set", cur_s))
                            T.evaluate(T.call_extern("handle", "n2_v_mte3_wait", cur_s))
                            if is_wide_c1:
                                T.copy(mix80_ub[cur_s, 0 : C1_MT // 2, 0:80], Mixed[m_sub : m_sub + C1_MT // 2, h0_c1 : h0_c1 + 80])
                            else:
                                T.copy(mix80_ub[cur_s, 0 : C1_MT // 2, 0:64], Mixed[m_sub : m_sub + C1_MT // 2, h0_c1 : h0_c1 + 64])
                            T.evaluate(T.call_extern("handle", "n2_mte3_v_set", cur_s))

                        T.evaluate(T.call_extern("handle", "n2_v_mte2_wait", 0))
                        T.evaluate(T.call_extern("handle", "n2_v_mte2_wait", 1))
                        T.evaluate(T.call_extern("handle", "n2_mte3_v_wait", 0))
                        T.evaluate(T.call_extern("handle", "n2_mte3_v_wait", 1))

        return tgr_m336_single_fused_kernel

    return mk


def build_tgr_single_fused_elf(
    out_dir: str | Path,
    *,
    has_prev: bool = True,
    has_gamma: bool = True,
    has_gate: bool = True,
    eps: float = 1e-6,
    stage_mask: int = 7,
) -> Path:
    import tilelang
    from tilelang.contrib.bisheng import compile_ascend

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"tgr_m336_single_p{int(has_prev)}_g{int(has_gamma)}_gt{int(has_gate)}_m{int(stage_mask)}"
    cpp_path = out_dir / f"{tag}.cpp"
    elf_path = out_dir / f"{tag}.elf"
    meta_path = elf_path.with_suffix(".meta.json")

    tl_inc = str(Path(tilelang.__file__).resolve().parent.parent / "src")
    if not (Path(tl_inc) / "tl_templates").is_dir():
        tl_inc = str(Path(tilelang.__file__).resolve().parent / "src")
    cann_inc = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest") + "/include"
    sync_impl = _detect_sync_all_impl(tl_inc, cann_inc)
    cpp_header = _TGR_SINGLE_CPP_HEADER.replace("__TGR_SYNC_ALL_IMPL__", sync_impl)

    t0 = time.perf_counter()
    prim_fn = _make_tgr_single_fused_prim(
        cpp_header=cpp_header,
        has_prev=has_prev,
        has_gamma=has_gamma,
        has_gate=has_gate,
        eps=eps,
        stage_mask=stage_mask,
    )
    raw_src = prim_fn().get_kernel_source()
    cpp_path.write_text(raw_src, encoding="utf-8")

    m = re.search(
        r"__global__\s+(?:__aicore__|__vector__|__mix__\([^)]*\))\s+void\s+(\w+)\s*\(([^)]*)\)",
        raw_src,
    )
    if not m:
        raise RuntimeError(f"Failed to locate global kernel signature in generated source ({tag})")
    sym = m.group(1)
    raw_params = [p.strip() for p in m.group(2).split(",") if p.strip()]
    param_order = []
    for p in raw_params:
        tok = p.split()[-1].lstrip("*&")
        param_order.append(tok[:-7] if tok.endswith("_handle") else tok)

    if elf_path.exists():
        elf_path.unlink()

    out_bin = compile_ascend(raw_src, target_format="aibin", options=[f"-I{tl_inc}", f"-I{cann_inc}"])
    if isinstance(out_bin, (bytes, bytearray)):
        elf_path.write_bytes(out_bin)
    elif isinstance(out_bin, (str, Path)) and Path(out_bin).is_file():
        if Path(out_bin).resolve() != elf_path.resolve():
            shutil.copy2(out_bin, elf_path)
    else:
        raise RuntimeError(f"Unexpected compile_ascend return: {type(out_bin)}")

    elf_sha = hashlib.sha256(elf_path.read_bytes()).hexdigest()
    meta = {
        "symbol": sym,
        "progs": BLOCKS,
        "param_order": param_order,
        "M": M_TOTAL,
        "C": C_CH,
        "H": H_DIM,
        "D": D_DIM,
        "R": R_DIM,
        "has_prev": has_prev,
        "has_gamma": has_gamma,
        "has_gate": has_gate,
        "eps": eps,
        "elf_sha256": elf_sha,
        "build_s": round(time.perf_counter() - t0, 3),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[tgr_single_fused] Built {elf_path.name} ({elf_path.stat().st_size} B, sha={elf_sha[:16]}..., {meta['build_s']}s)", flush=True)
    return elf_path
