"""Phase 8 Top-1 v2: Pure 56-AIV Direct-ELF fusing MoeGatingTopK + 1x HW-Native MXFP4 Pre-Quant + Lock-Free Scatter.

v2 Optimizations (crushing v1.1 277.48 us -> target <= 14 us/layer):
  1. Hardware-native FP4 vector quantization & packing: vcvt<float4_e2m1x2_t> + vsts_pack_quarter
     (eliminates 12,288-elem Scalar packing loop n8_pack_fp4_u8_s: ~170 us -> < 0.5 us!).
  2. Vector vcmax for Softmax256 max (eliminates n8_find_max256_s and 1 V<->S drain per token).
  3. Eliminated 2,688 integer modulo 56 divisions in n8_stage2_plan_s (replaced by next_my_m += 56)
     + integer-bit max comparison in n8_mxfp4_scales_s.
  4. Added stage_mask (1=Stage1 only, 3=Full) for exact 2-stage breakdown.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

MAX_M = 336
H_DIM = 2048
FP4_BYTES = H_DIM // 2      # 1024
SCALE_BYTES = H_DIM // 32   # 64
NUM_EXPERTS = 256
TOP_K = 8
PROGS = 56                  # Pure 56-AIV (no Cube)
MAX_ROWS_PER_AIV = (MAX_M + PROGS - 1) // PROGS  # 6

_MOE_INIT_CPP_HEADER = r'''
#include <tl_templates/ascend/simd_inst.h>

__MOE_SYNC_ALL_IMPL__

__aicore__ inline void n8_mte2_v() {
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
}
__aicore__ inline void n8_mte2_s() {
  asc_sync_notify(PIPE_MTE2, PIPE_S, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_S, static_cast<event_t>(0));
}
__aicore__ inline void n8_v_s() {
  asc_sync_notify(PIPE_V, PIPE_S, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_S, static_cast<event_t>(0));
}
__aicore__ inline void n8_s_v() {
  asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(0));
}
__aicore__ inline void n8_v_mte3() {
  asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
}
__aicore__ inline void n8_s_mte3() {
  asc_sync_notify(PIPE_S, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_S, PIPE_MTE3, static_cast<event_t>(0));
}
__aicore__ inline void n8_mte3_v() {
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
}
__aicore__ inline void n8_mte3_s() {
  asc_sync_notify(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
}
__aicore__ inline void n8_mte2_mte3_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(2));
  else        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(3));
}
__aicore__ inline void n8_mte2_mte3_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(2));
  else        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(3));
}
__aicore__ inline void n8_mte3_mte2_set(int32_t s) {
  if (s == 0) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(2));
  else        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(3));
}
__aicore__ inline void n8_mte3_mte2_wait(int32_t s) {
  if (s == 0) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(2));
  else        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(3));
}

// Step 1a (Vector): X[2048] bf16 -> x_f32[2048], fold each 32-elem block abs to 8 candidates
__simd_vf__ inline void n8_mxfp4_prep_abs_vf(
    __ubuf__ void* x_bf16_v, __ubuf__ void* x_f32_v, __ubuf__ void* abs_f32_v) {
  __ubuf__ bfloat16_t* Xb = (__ubuf__ bfloat16_t*)x_bf16_v;
  __ubuf__ float* Xf = (__ubuf__ float*)x_f32_v;
  __ubuf__ float* Af = (__ubuf__ float*)abs_f32_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);

  for (int32_t off = 0; off < 2048; off += 128) {
    auto raw = simd_inst::vlds_norm<bfloat16_t>(Xb + off, 0);
    auto ev = simd_inst::vcvt<float>(raw, bf16mask, PART_EVEN, MODE_ZEROING);
    auto od = simd_inst::vcvt<float>(raw, bf16mask, PART_ODD, MODE_ZEROING);
    auto pr = simd_inst::vintlv(ev, od);
    simd_inst::vsts_norm(pr.v0, Xf + off, 0, all32);
    simd_inst::vsts_norm(pr.v1, Xf + off + 64, 0, all32);
    auto a0 = simd_inst::vmax(pr.v0, simd_inst::vmuls(pr.v0, -1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING);
    auto a1 = simd_inst::vmax(pr.v1, simd_inst::vmuls(pr.v1, -1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING);
    simd_inst::vsts_norm(a0, Af + off, 0, all32);
    simd_inst::vsts_norm(a1, Af + off + 64, 0, all32);
  }
  simd_inst::mem_bar(VST_VLD);
  for (int32_t off = 0; off < 2048; off += 64) {
    auto v0 = simd_inst::vlds_norm<float>(Af + off, 0);
    auto v16 = simd_inst::vlds_norm<float>(Af + off + 16, 0);
    simd_inst::vsts_norm(simd_inst::vmax(v0, v16, all32, MODE_ZEROING), Af + off, 0, all32);
  }
  simd_inst::mem_bar(VST_VLD);
  for (int32_t off = 0; off < 2048; off += 64) {
    auto v0 = simd_inst::vlds_norm<float>(Af + off, 0);
    auto v8 = simd_inst::vlds_norm<float>(Af + off + 8, 0);
    simd_inst::vsts_norm(simd_inst::vmax(v0, v8, all32, MODE_ZEROING), Af + off, 0, all32);
  }
}

// Step 1b (Vector): Logits[256] bf16 -> float32 + full Softmax256 using hardware vcmax (ZERO Scalar!)
__simd_vf__ inline void n8_logits_softmax256_vf(
    __ubuf__ void* in_bf16_v, __ubuf__ void* out_f32_v, __ubuf__ void* scratch_v) {
  __ubuf__ bfloat16_t* In = (__ubuf__ bfloat16_t*)in_bf16_v;
  __ubuf__ float* L = (__ubuf__ float*)out_f32_v;
  __ubuf__ float* Sc = (__ubuf__ float*)scratch_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool one32 = asc_create_mask_b32(PAT_VL1);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);

  auto raw0 = simd_inst::vlds_norm<bfloat16_t>(In, 0);
  auto pr0 = simd_inst::vintlv(
      simd_inst::vcvt<float>(raw0, bf16mask, PART_EVEN, MODE_ZEROING),
      simd_inst::vcvt<float>(raw0, bf16mask, PART_ODD, MODE_ZEROING));
  auto raw1 = simd_inst::vlds_norm<bfloat16_t>(In + 128, 0);
  auto pr1 = simd_inst::vintlv(
      simd_inst::vcvt<float>(raw1, bf16mask, PART_EVEN, MODE_ZEROING),
      simd_inst::vcvt<float>(raw1, bf16mask, PART_ODD, MODE_ZEROING));

  auto mx01 = simd_inst::vmax(pr0.v0, pr0.v1, all32, MODE_ZEROING);
  auto mx23 = simd_inst::vmax(pr1.v0, pr1.v1, all32, MODE_ZEROING);
  auto rmx = simd_inst::vcmax(simd_inst::vmax(mx01, mx23, all32, MODE_ZEROING), all32, MODE_ZEROING);
  simd_inst::vsts_1st(rmx, Sc, 0, one32);
  simd_inst::mem_bar(VST_VLD);
  auto mx_v = simd_inst::vlds_brc_elem<float>(Sc, 0);

  auto e0 = simd_inst::vexpdif(pr0.v0, mx_v, all32);
  auto e1 = simd_inst::vexpdif(pr0.v1, mx_v, all32);
  auto e2 = simd_inst::vexpdif(pr1.v0, mx_v, all32);
  auto e3 = simd_inst::vexpdif(pr1.v1, mx_v, all32);
  auto sum_v01 = simd_inst::vadd(e0, e1, all32, MODE_ZEROING);
  auto sum_v23 = simd_inst::vadd(e2, e3, all32, MODE_ZEROING);
  auto total = simd_inst::vcadd(simd_inst::vadd(sum_v01, sum_v23, all32, MODE_ZEROING), all32, MODE_ZEROING);
  simd_inst::vsts_1st(total, Sc + 1, 0, one32);
  simd_inst::mem_bar(VST_VLD);
  auto sum_v = simd_inst::vlds_brc_elem<float>(Sc + 1, 0);

  simd_inst::vsts_norm(simd_inst::vdiv_0ulp_ftz_true(e0, sum_v, all32, MODE_ZEROING), L + 0, 0, all32);
  simd_inst::vsts_norm(simd_inst::vdiv_0ulp_ftz_true(e1, sum_v, all32, MODE_ZEROING), L + 64, 0, all32);
  simd_inst::vsts_norm(simd_inst::vdiv_0ulp_ftz_true(e2, sum_v, all32, MODE_ZEROING), L + 128, 0, all32);
  simd_inst::vsts_norm(simd_inst::vdiv_0ulp_ftz_true(e3, sum_v, all32, MODE_ZEROING), L + 192, 0, all32);
}

// Step 1c (Scalar): Integer-bit max over 8 folded candidates/block -> 64 E8M0 scales + 64 inv_scale_f32
__aicore__ inline void n8_mxfp4_scales_s(
    __ubuf__ void* abs_f32_v, __ubuf__ void* sc_u8_v, __ubuf__ void* inv_sc_v) {
  __ubuf__ uint32_t* Au = (__ubuf__ uint32_t*)abs_f32_v;
  __ubuf__ uint8_t* Sc = (__ubuf__ uint8_t*)sc_u8_v;
  __ubuf__ uint32_t* InvU = (__ubuf__ uint32_t*)inv_sc_v;

  for (int32_t b = 0; b < 64; ++b) {
    int32_t base = b * 32;
    uint32_t m0 = Au[base + 0];
    uint32_t m1 = Au[base + 1]; if (m1 > m0) m0 = m1;
    uint32_t m2 = Au[base + 2]; if (m2 > m0) m0 = m2;
    uint32_t m3 = Au[base + 3]; if (m3 > m0) m0 = m3;
    uint32_t m4 = Au[base + 4]; if (m4 > m0) m0 = m4;
    uint32_t m5 = Au[base + 5]; if (m5 > m0) m0 = m5;
    uint32_t m6 = Au[base + 6]; if (m6 > m0) m0 = m6;
    uint32_t m7 = Au[base + 7]; if (m7 > m0) m0 = m7;
    uint32_t exp_bits = (m0 >> 23) & 0xFFu;
    if (exp_bits == 0u) {
      Sc[b] = 0u;
      InvU[b] = 0u;
    } else if (exp_bits == 0xFFu) {
      Sc[b] = 0xFFu;
      InvU[b] = 0u;
    } else {
      uint32_t shared_exp = (exp_bits > 2u) ? (exp_bits - 2u) : 0u;
      Sc[b] = static_cast<uint8_t>(shared_exp);
      InvU[b] = (shared_exp >= 254u) ? 0x00400000u : ((254u - shared_exp) << 23);
    }
  }
}

// Step 1d (Vector): Scale 64 blocks -> bf16 tmp -> hardware native vcvt<float4_e2m1x2_t> + vsts_pack_quarter!
__simd_vf__ inline void n8_mxfp4_hw_pack_vf(
    __ubuf__ void* x_f32_v, __ubuf__ void* inv_sc_v, __ubuf__ void* bf_tmp_v, __ubuf__ void* out_u8_v) {
  __ubuf__ float* Xf = (__ubuf__ float*)x_f32_v;
  __ubuf__ float* Inv = (__ubuf__ float*)inv_sc_v;
  __ubuf__ bfloat16_t* Bf = (__ubuf__ bfloat16_t*)bf_tmp_v;
  __ubuf__ uint8_t* Out = (__ubuf__ uint8_t*)out_u8_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  vector_bool v8 = asc_create_mask_b8(PAT_ALL);

  // Scale each 32-elem block by exact power-of-2 inv_scale -> store as bf16 (zero mantissa loss!)
  for (int32_t b = 0; b < 64; ++b) {
    int32_t base = b * 32;
    auto x = simd_inst::vlds_norm<float>(Xf + base, 0);
    auto inv = simd_inst::vlds_brc_elem<float>(Inv + b, 0);
    auto scaled = simd_inst::vmul(x, inv, all32, MODE_ZEROING);
    auto bv = simd_inst::vcvt<bfloat16_t>(scaled, all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_pack_b32(bv, Bf + base, 0, all32);
  }
  simd_inst::mem_bar(VST_VLD);
  // 16 vector beats x 128 bf16 -> 64 packed FP4 bytes each = 1024 bytes!
  for (int32_t off = 0; off < 2048; off += 128) {
    auto bf_all = simd_inst::vlds_norm<bfloat16_t>(Bf + off, 0);
    auto fp4 = simd_inst::vcvt<float4_e2m1x2_t>(bf_all, bf16mask, ROUND_R, PART_P0, MODE_ZEROING);
    simd_inst::vsts_pack_quarter(fp4, (__ubuf__ float4_e2m1x2_t*)(Out + (off >> 1)), 0, v8);
  }
}

// Step 1e (Scalar): Fast Top-8 selection on 256 probabilities + optional renorm
__aicore__ inline void n8_topk8_select_s(
    __ubuf__ void* probs_v, __ubuf__ void* out_w_v, __ubuf__ void* out_id_v,
    int32_t renorm, float scale_factor) {
  __ubuf__ float* P = (__ubuf__ float*)probs_v;
  __ubuf__ float* W = (__ubuf__ float*)out_w_v;
  __ubuf__ int32_t* Id = (__ubuf__ int32_t*)out_id_v;

  float vals[8] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
  int32_t ids[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float thresh = -1e30f;
  for (int32_t e = 0; e < 256; ++e) {
    float v = P[e];
    if (v > thresh) {
      int32_t pos = 7;
      while (pos > 0 && v > vals[pos - 1]) {
        vals[pos] = vals[pos - 1];
        ids[pos] = ids[pos - 1];
        --pos;
      }
      vals[pos] = v;
      ids[pos] = e;
      thresh = vals[7];
    }
  }
  float denom = 1.0f;
  if (renorm) {
    float s = (vals[0] + vals[1]) + (vals[2] + vals[3]) + (vals[4] + vals[5]) + (vals[6] + vals[7]);
    denom = s + 1.0e-20f;
  }
  float mult = scale_factor / denom;
  for (int32_t k = 0; k < 8; ++k) {
    W[k] = vals[k] * mult;
    Id[k] = ids[k];
  }
}

// Stage 2 (Scalar, ZERO mod 56 division): Global counts + prefix offsets + local row_idx + scatter hit list
__aicore__ inline void n8_stage2_plan_s(
    __ubuf__ void* all_ids_v,
    __ubuf__ void* exp_cnt_v,
    __ubuf__ void* exp_off_v,
    __ubuf__ void* exp_cnt_i64_v,
    __ubuf__ void* my_row_idx_v,
    __ubuf__ void* hit_tok_v,
    __ubuf__ void* hit_dst_v,
    __ubuf__ void* meta_out_v,
    int32_t M,
    int32_t aid) {
  __ubuf__ int32_t* Ids = (__ubuf__ int32_t*)all_ids_v;
  __ubuf__ int32_t* Cnt = (__ubuf__ int32_t*)exp_cnt_v;
  __ubuf__ int32_t* Off = (__ubuf__ int32_t*)exp_off_v;
  __ubuf__ int64_t* Cnt64 = (__ubuf__ int64_t*)exp_cnt_i64_v;
  __ubuf__ int32_t* MyIdx = (__ubuf__ int32_t*)my_row_idx_v;
  __ubuf__ int32_t* HitTok = (__ubuf__ int32_t*)hit_tok_v;
  __ubuf__ int32_t* HitDst = (__ubuf__ int32_t*)hit_dst_v;
  __ubuf__ int32_t* Meta = (__ubuf__ int32_t*)meta_out_v;

  for (int32_t e = 0; e < 256; ++e) Cnt[e] = 0;
  int32_t total = M * 8;
  for (int32_t i = 0; i < total; i += 4) {
    Cnt[Ids[i + 0]] += 1;
    Cnt[Ids[i + 1]] += 1;
    Cnt[Ids[i + 2]] += 1;
    Cnt[Ids[i + 3]] += 1;
  }
  int32_t acc = 0;
  for (int32_t e = 0; e < 256; ++e) {
    Off[e] = acc;
    acc += Cnt[e];
  }
  if (aid < 32) {
    int32_t e0 = aid * 8;
    for (int32_t j = 0; j < 8; ++j) {
      Cnt64[j] = static_cast<int64_t>(Cnt[e0 + j]);
    }
  }
  int32_t e_start = (aid * 256) / 56;
  int32_t e_end = ((aid + 1) * 256) / 56;
  int32_t n_hits = 0;
  int32_t local_r = 0;
  int32_t next_my_m = aid;
  for (int32_t m = 0; m < M; ++m) {
    int32_t base = m * 8;
    if (m == next_my_m) {
      next_my_m += 56;
      int32_t rbase = local_r * 8;
      local_r += 1;
      for (int32_t k = 0; k < 8; ++k) {
        int32_t e = Ids[base + k];
        int32_t pos = Off[e];
        Off[e] = pos + 1;
        MyIdx[rbase + k] = pos;
        if (e >= e_start && e < e_end) {
          HitTok[n_hits] = m;
          HitDst[n_hits] = pos;
          n_hits += 1;
        }
      }
    } else {
      for (int32_t k = 0; k < 8; ++k) {
        int32_t e = Ids[base + k];
        int32_t pos = Off[e];
        Off[e] = pos + 1;
        if (e >= e_start && e < e_end) {
          HitTok[n_hits] = m;
          HitDst[n_hits] = pos;
          n_hits += 1;
        }
      }
    }
  }
  Meta[0] = n_hits;
  Meta[1] = local_r;
}
'''


def _detect_sync_all_impl(tl_inc: str, cann_inc: str) -> str:
    found_sync_all = False
    found_wait_flag_dev_pipe = False
    search_roots = [
        Path(tl_inc) / "tl_templates" / "ascend",
        Path(cann_inc),
        Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")) / "compiler" / "tikcpp",
    ]
    for root in search_roots:
        if not root.is_dir():
            continue
        for hdr in root.rglob("*.h"):
            try:
                txt = hdr.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if "asc_sync_all(" in txt:
                found_sync_all = True
            if "wait_flag_dev_pipe" in txt:
                found_wait_flag_dev_pipe = True
    if found_sync_all:
        return "__aicore__ inline void n8_aiv_sync_all() { asc_sync_all(); pipe_barrier(PIPE_ALL); }"
    if found_wait_flag_dev_pipe:
        return (
            "__aicore__ inline void n8_aiv_sync_all() {\n"
            "  pipe_barrier(PIPE_ALL);\n"
            "  ffts_cross_core_sync(PIPE_MTE3, (static_cast<uint64_t>(14u) << 8) | 1u);\n"
            "  wait_flag_dev_pipe(PIPE_V, 14);\n"
            "  pipe_barrier(PIPE_ALL);\n"
            "}"
        )
    return (
        "__aicore__ inline void n8_aiv_sync_all() {\n"
        "  asc_sync_inter_arrive(PIPE_MTE3, 14);\n"
        "  asc_sync_inter_wait(PIPE_V, 14);\n"
        "  pipe_barrier(PIPE_ALL);\n"
        "}"
    )


def _make_moe_init_routing_mxfp4_prim(cpp_header: str, stage_mask: int = 3) -> Any:
    import tilelang
    import tilelang.ascend.language as T

    @tilelang.jit(
        target="ascend",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
    )
    def mk():
        @T.prim_func
        def moe_gating_init_routing_mxfp4_kernel(
            X: T.Tensor((MAX_M, H_DIM), "bfloat16"),
            Logits: T.Tensor((MAX_M, NUM_EXPERTS), "bfloat16"),
            SortedFp4: T.Tensor((MAX_M * TOP_K, FP4_BYTES), "uint8"),
            DynamicScale: T.Tensor((MAX_M * TOP_K, SCALE_BYTES), "uint8"),
            ExpandedRowIdx: T.Tensor((MAX_M, TOP_K), "int32"),
            ExpertTokens: T.Tensor((NUM_EXPERTS,), "int64"),
            TopkWeights: T.Tensor((MAX_M, TOP_K), "float32"),
            QuantFp4Ws: T.Tensor((MAX_M, FP4_BYTES), "uint8"),
            QuantScaleWs: T.Tensor((MAX_M, SCALE_BYTES), "uint8"),
            TopkIdsWs: T.Tensor((MAX_M, TOP_K), "int32"),
            Params: T.Tensor((4,), "int64"),
        ) -> None:
            with T.Kernel(PROGS) as aid:
                T.import_source(cpp_header)

                M = T.Cast("int32", Params[0])
                renorm = T.Cast("int32", Params[1])

                # --- UB Allocations (~70 KB / 256 KB, ZERO spill) ---
                x_bf16_ub = T.alloc_shared((H_DIM,), "bfloat16")                 #  4.0 KB
                bf_tmp_ub = T.alloc_shared((H_DIM + 64,), "bfloat16")            #  4.1 KB
                x_f32_ub = T.alloc_shared((H_DIM + 64,), "float32")              #  8.4 KB
                abs_f32_ub = T.alloc_shared((H_DIM + 64,), "float32")            #  8.4 KB
                inv_sc_ub = T.alloc_shared((SCALE_BYTES,), "float32")            #  0.25 KB
                q_fp4_ub = T.alloc_shared((2, FP4_BYTES), "uint8")               #  2.0 KB
                q_sc_ub = T.alloc_shared((2, SCALE_BYTES), "uint8")              #  0.12 KB

                logits_bf16_ub = T.alloc_shared((NUM_EXPERTS,), "bfloat16")      #  0.5 KB
                logits_f32_ub = T.alloc_shared((NUM_EXPERTS,), "float32")        #  1.0 KB
                max_ub = T.alloc_shared((8,), "float32")                         #  32 B
                topk_w_ub = T.alloc_shared((TOP_K,), "float32")                  #  32 B
                topk_id_ub = T.alloc_shared((TOP_K,), "int32")                   #  32 B

                all_ids_ub = T.alloc_shared((MAX_M, TOP_K), "int32")             # 10.75 KB
                exp_cnt_ub = T.alloc_shared((NUM_EXPERTS,), "int32")             #  1.0 KB
                exp_off_ub = T.alloc_shared((NUM_EXPERTS,), "int32")             #  1.0 KB
                exp_cnt_i64_ub = T.alloc_shared((8,), "int64")                   #  64 B
                my_row_idx_ub = T.alloc_shared((MAX_ROWS_PER_AIV, TOP_K), "int32")  # 192 B
                hit_tok_ub = T.alloc_shared((MAX_M * TOP_K,), "int32")           # 10.75 KB
                hit_dst_ub = T.alloc_shared((MAX_M * TOP_K,), "int32")           # 10.75 KB
                meta_ub = T.alloc_shared((8,), "int32")                          #  32 B

                # =========================================================================
                # STAGE 1: 56 AIVs process M tokens (6 tokens/AIV for M=336)
                #   HW-native MXFP4 pre-quant + Vector Softmax256 + Top-8 -> L2 Workspace
                # =========================================================================
                for r in T.serial(MAX_ROWS_PER_AIV):
                    m = aid + r * PROGS
                    if m < M:
                        T.copy(X[m, 0:H_DIM], x_bf16_ub[0:H_DIM])
                        T.copy(Logits[m, 0:NUM_EXPERTS], logits_bf16_ub[0:NUM_EXPERTS])
                        T.evaluate(T.call_extern("handle", "n8_mte2_v"))

                        T.evaluate(
                            T.call_extern(
                                "handle", "n8_mxfp4_prep_abs_vf",
                                T.access_ptr(x_bf16_ub[0], "r"),
                                T.access_ptr(x_f32_ub[0], "w"),
                                T.access_ptr(abs_f32_ub[0], "w"),
                            )
                        )
                        T.evaluate(
                            T.call_extern(
                                "handle", "n8_logits_softmax256_vf",
                                T.access_ptr(logits_bf16_ub[0], "r"),
                                T.access_ptr(logits_f32_ub[0], "w"),
                                T.access_ptr(max_ub[0], "rw"),
                            )
                        )
                        T.evaluate(T.call_extern("handle", "n8_v_s"))

                        T.evaluate(
                            T.call_extern(
                                "handle", "n8_mxfp4_scales_s",
                                T.access_ptr(abs_f32_ub[0], "r"),
                                T.access_ptr(q_sc_ub[0, 0], "w"),
                                T.access_ptr(inv_sc_ub[0], "w"),
                            )
                        )
                        T.evaluate(
                            T.call_extern(
                                "handle", "n8_topk8_select_s",
                                T.access_ptr(logits_f32_ub[0], "r"),
                                T.access_ptr(topk_w_ub[0], "w"),
                                T.access_ptr(topk_id_ub[0], "w"),
                                renorm,
                                T.Cast("float32", 1.0),
                            )
                        )
                        T.evaluate(T.call_extern("handle", "n8_s_v"))

                        # HW-native FP4 quant & pack in PIPE_V!
                        T.evaluate(
                            T.call_extern(
                                "handle", "n8_mxfp4_hw_pack_vf",
                                T.access_ptr(x_f32_ub[0], "r"),
                                T.access_ptr(inv_sc_ub[0], "r"),
                                T.access_ptr(bf_tmp_ub[0], "rw"),
                                T.access_ptr(q_fp4_ub[0, 0], "w"),
                            )
                        )
                        T.evaluate(T.call_extern("handle", "n8_v_mte3"))
                        T.evaluate(T.call_extern("handle", "n8_s_mte3"))

                        T.copy(q_fp4_ub[0, 0:FP4_BYTES], QuantFp4Ws[m, 0:FP4_BYTES])
                        T.copy(q_sc_ub[0, 0:SCALE_BYTES], QuantScaleWs[m, 0:SCALE_BYTES])
                        T.copy(topk_w_ub[0:TOP_K], TopkWeights[m, 0:TOP_K])
                        T.copy(topk_id_ub[0:TOP_K], TopkIdsWs[m, 0:TOP_K])
                        T.evaluate(T.call_extern("handle", "n8_mte3_v"))
                        T.evaluate(T.call_extern("handle", "n8_mte3_s"))

                # Global AIV barrier (ONLY 1 SyncAll in entire kernel!)
                T.evaluate(T.call_extern("handle", "n8_aiv_sync_all"))

                # =========================================================================
                # STAGE 2: Lock-free expert-partitioned counts + row_idx + L2-hot scatter
                # =========================================================================
                if (stage_mask & 2) != 0:
                    T.copy(TopkIdsWs[0:MAX_M, 0:TOP_K], all_ids_ub[0:MAX_M, 0:TOP_K])
                    T.evaluate(T.call_extern("handle", "n8_mte2_s"))

                    T.evaluate(
                        T.call_extern(
                            "handle", "n8_stage2_plan_s",
                            T.access_ptr(all_ids_ub[0, 0], "r"),
                            T.access_ptr(exp_cnt_ub[0], "w"),
                            T.access_ptr(exp_off_ub[0], "w"),
                            T.access_ptr(exp_cnt_i64_ub[0], "w"),
                            T.access_ptr(my_row_idx_ub[0, 0], "w"),
                            T.access_ptr(hit_tok_ub[0], "w"),
                            T.access_ptr(hit_dst_ub[0], "w"),
                            T.access_ptr(meta_ub[0], "w"),
                            M,
                            aid,
                        )
                    )
                    T.evaluate(T.call_extern("handle", "n8_s_mte3"))

                    if aid < 32:
                        T.copy(exp_cnt_i64_ub[0:8], ExpertTokens[aid * 8 : aid * 8 + 8])

                    for r in T.serial(MAX_ROWS_PER_AIV):
                        m = aid + r * PROGS
                        if m < M:
                            T.copy(my_row_idx_ub[r, 0:TOP_K], ExpandedRowIdx[m, 0:TOP_K])

                    n_hits = meta_ub[0]
                    if n_hits > 0:
                        t0 = hit_tok_ub[0]
                        T.copy(QuantFp4Ws[t0, 0:FP4_BYTES], q_fp4_ub[0, 0:FP4_BYTES])
                        T.copy(QuantScaleWs[t0, 0:SCALE_BYTES], q_sc_ub[0, 0:SCALE_BYTES])
                        T.evaluate(T.call_extern("handle", "n8_mte2_mte3_set", 0))

                        for h in T.serial(n_hits):
                            cur_s = h % 2
                            nxt_s = (h + 1) % 2
                            if h + 1 < n_hits:
                                t_nxt = hit_tok_ub[h + 1]
                                if h >= 1:
                                    T.evaluate(T.call_extern("handle", "n8_mte3_mte2_wait", nxt_s))
                                T.copy(QuantFp4Ws[t_nxt, 0:FP4_BYTES], q_fp4_ub[nxt_s, 0:FP4_BYTES])
                                T.copy(QuantScaleWs[t_nxt, 0:SCALE_BYTES], q_sc_ub[nxt_s, 0:SCALE_BYTES])
                                T.evaluate(T.call_extern("handle", "n8_mte2_mte3_set", nxt_s))

                            T.evaluate(T.call_extern("handle", "n8_mte2_mte3_wait", cur_s))
                            d_cur = hit_dst_ub[h]
                            T.copy(q_fp4_ub[cur_s, 0:FP4_BYTES], SortedFp4[d_cur, 0:FP4_BYTES])
                            T.copy(q_sc_ub[cur_s, 0:SCALE_BYTES], DynamicScale[d_cur, 0:SCALE_BYTES])
                            if h + 2 < n_hits:
                                T.evaluate(T.call_extern("handle", "n8_mte3_mte2_set", cur_s))

        return moe_gating_init_routing_mxfp4_kernel

    return mk


def build_moe_init_routing_mxfp4_elf(out_dir: str | Path, *, stage_mask: int = 3) -> Path:
    import tilelang
    from tilelang.contrib.bisheng import compile_ascend

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"moe_gating_init_routing_mxfp4_p{PROGS}_m{MAX_M}_h{H_DIM}_s{int(stage_mask)}"
    cpp_path = out_dir / f"{tag}.cpp"
    elf_path = out_dir / f"{tag}.elf"
    meta_path = elf_path.with_suffix(".meta.json")

    tl_inc = str(Path(tilelang.__file__).resolve().parent.parent / "src")
    if not (Path(tl_inc) / "tl_templates").is_dir():
        tl_inc = str(Path(tilelang.__file__).resolve().parent / "src")
    cann_inc = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest") + "/include"

    sync_impl = _detect_sync_all_impl(tl_inc, cann_inc)
    cpp_header = _MOE_INIT_CPP_HEADER.replace("__MOE_SYNC_ALL_IMPL__", sync_impl)

    t0 = time.perf_counter()
    raw_src = _make_moe_init_routing_mxfp4_prim(cpp_header, stage_mask=stage_mask)().get_kernel_source()
    cpp_path.write_text(raw_src, encoding="utf-8")

    m = re.search(
        r"__global__\s+(?:__aicore__|__vector__|__mix__\([^)]*\))\s+void\s+(\w+)\s*\(([^)]*)\)",
        raw_src,
    )
    if not m:
        raise RuntimeError(f"Failed to locate global kernel signature ({tag})")
    sym = m.group(1)
    param_order = []
    for p in [tok.strip() for tok in m.group(2).split(",") if tok.strip()]:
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
        "progs": PROGS,
        "param_order": param_order,
        "max_m": MAX_M,
        "h_dim": H_DIM,
        "num_experts": NUM_EXPERTS,
        "top_k": TOP_K,
        "stage_mask": stage_mask,
        "elf_sha256": elf_sha,
        "build_s": round(time.perf_counter() - t0, 3),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[moe_init_mxfp4] Built {elf_path.name} ({elf_path.stat().st_size} B, sha={elf_sha[:16]}..., {meta['build_s']}s)", flush=True)
    return elf_path
