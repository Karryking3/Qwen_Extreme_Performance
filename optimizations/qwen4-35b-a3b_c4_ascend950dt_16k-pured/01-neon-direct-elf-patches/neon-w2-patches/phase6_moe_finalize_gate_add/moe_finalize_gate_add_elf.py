"""Phase 6 Path C: Fused 56-AIV Direct-ELF for MoeFinalizeRoutingV2 + shared_expert_gate_add.

Fuses:
  1. MoeFinalizeRoutingV2 (npu_moe_token_unpermute):
       routed[m] = bf16(sum_{k=0..7} fp32(permuted_tokens[sorted_indices[m, k]]) * fp32(probs[m, k]))
  2. _shared_expert_gate_add_kernel:
       scale[m]  = fp32(bf16(sigmoid(fp32(gate[m]))))
       gated[m]  = fp32(bf16(fp32(shared[m]) * scale[m]))
       out[m]    = bf16(gated[m] + fp32(routed[m]))

Architecture (Ascend 950DT / dav-3510, 56 AIV pure vector):
  - M=336 / 56 AIV = exact 6 tokens/AIV (zero tail imbalance); supports dynamic M <= MAX_M (1024).
  - Pre-loads all per-AIV metadata (sorted_indices, probs, gate) ONCE at kernel start (1 MTE2->S sync total).
  - 2-slot ping-pong double buffering (perm_ub[2, 8, 2048] + shared_ub[2, 2048] + out_ub[2, 2048] = ~84 KB / 256 KB UB, 33%).
  - Overlaps MTE2 (9 x 4 KB contiguous bursts for token i+1) with PIPE_V (token i) and MTE3 (token i-1).
  - Preserves exact BF16 intermediate rounding of both MoeFinalizeRoutingV2 and shared_expert_gate_add.
"""

import hashlib
import json
import os
from pathlib import Path

H_DIM = 2048
TOP_K = 8
PROGS_DEFAULT = 56
MAX_M_DEFAULT = 1024
MAX_ROWS_PER_CORE = 32  # supports M up to 56 * 32 = 1792

_MOE_CPP_HEADER = r'''
#include <tl_templates/ascend/simd_inst.h>

__aicore__ inline void moe_mte2_s_sync() {
  asc_sync_notify(PIPE_MTE2, PIPE_S, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_S, static_cast<event_t>(0));
}
__aicore__ inline void moe_mte2_v_set(int32_t id) {
  if (id == 0) asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  else if (id == 1) asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
  else asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(2));
}
__aicore__ inline void moe_mte2_v_wait(int32_t id) {
  if (id == 0) asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  else if (id == 1) asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
  else asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(2));
}
__aicore__ inline void moe_v_mte2_set(int32_t slot) {
  if (slot == 0) asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  else           asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
}
__aicore__ inline void moe_v_mte2_wait(int32_t slot) {
  if (slot == 0) asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  else           asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
}
__aicore__ inline void moe_v_mte3_sync(int32_t slot) {
  if (slot == 0) { asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0)); asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0)); }
  else           { asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(1)); asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1)); }
}
__aicore__ inline void moe_mte3_v_set(int32_t slot) {
  if (slot == 0) asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
  else           asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
}
__aicore__ inline void moe_mte3_v_wait(int32_t slot) {
  if (slot == 0) asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
  else           asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
}

// One-time per-AIV metadata load: indices [cnt, 8] int32, probs [cnt, 8] bf16, gate [cnt] bf16 (32B aligned!)
__aicore__ inline void moe_load_meta_once(
    __gm__ int32_t* idx_gm,
    __gm__ bfloat16_t* prob_gm,
    __gm__ bfloat16_t* gate_gm,
    __ubuf__ int32_t* idx_ub,
    __ubuf__ bfloat16_t* prob_ub,
    __ubuf__ bfloat16_t* gate_ub,
    __ubuf__ int32_t* meta_pad_ub,
    int32_t m0,
    int32_t cnt,
    int32_t gate_stride) {
  // idx_gm is [M * 8] int32 -> row m0 starts at m0 * 8 * 4 = m0 * 32 B (always 32B aligned!)
  uint32_t idx_bytes = (uint32_t)(cnt * 32);
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)idx_ub,
                       (__gm__ uint8_t*)(idx_gm + (int64_t)m0 * 8LL),
                       1U, idx_bytes, 0, 0, 0,
                       static_cast<asc_load_l2_cache_mode>(0), 0ULL, 0U);

  // prob_gm is [M, 8] bf16 -> row m0 starts at m0 * 16 B (may be 16B aligned -> pad down to 32B)
  int64_t p_off = (int64_t)m0 * 8LL;
  int32_t p_pad = (int32_t)(p_off & 15LL);
  uint32_t p_bytes = (uint32_t)(((cnt * 8 + p_pad) * 2 + 31) & ~31);
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)prob_ub,
                       (__gm__ uint8_t*)(prob_gm + (p_off - p_pad)),
                       1U, p_bytes, 0, 0, 0,
                       static_cast<asc_load_l2_cache_mode>(0), 0ULL, 0U);

  // gate_gm is [M, gate_stride] bf16 -> handle gate_stride == 1 contiguously (most common) or strided
  if (gate_stride == 1) {
    int64_t g_off = (int64_t)m0;
    int32_t g_pad = (int32_t)(g_off & 15LL);
    uint32_t g_bytes = (uint32_t)(((cnt + g_pad) * 2 + 31) & ~31);
    asc_copy_gm2ub_align((__ubuf__ uint8_t*)gate_ub,
                         (__gm__ uint8_t*)(gate_gm + (g_off - g_pad)),
                         1U, g_bytes, 0, 0, 0,
                         static_cast<asc_load_l2_cache_mode>(0), 0ULL, 0U);
    meta_pad_ub[0] = p_pad;
    meta_pad_ub[1] = g_pad;
  } else {
    for (int32_t i = 0; i < cnt; ++i) {
      gate_ub[i] = gate_gm[(int64_t)(m0 + i) * (int64_t)gate_stride];
    }
    asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(3));
    asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(3));
    meta_pad_ub[0] = p_pad;
    meta_pad_ub[1] = 0;
  }
}

// Load 8 x 4KB permuted expert rows + 1 x 4KB shared row into slot (all 4096B aligned!)
__aicore__ inline void moe_load_token_slot(
    __gm__ bfloat16_t* perm_gm,
    __gm__ bfloat16_t* shared_gm,
    __ubuf__ int32_t* idx_ub,
    __ubuf__ bfloat16_t* perm_ub,
    __ubuf__ bfloat16_t* shared_ub,
    int32_t slot,
    int32_t local_i,
    int32_t m_abs,
    int32_t total_perm,
    int64_t perm_stride,
    int64_t shared_stride) {
  __ubuf__ bfloat16_t* p_dst = perm_ub + slot * (8 * 2048);
  __ubuf__ bfloat16_t* s_dst = shared_ub + slot * 2048;
  __ubuf__ int32_t* irow = idx_ub + local_i * 8;
  for (int32_t k = 0; k < 8; ++k) {
    int32_t r = irow[k];
    if (r < 0 || r >= total_perm) r = 0;
    asc_copy_gm2ub_align((__ubuf__ uint8_t*)(p_dst + k * 2048),
                         (__gm__ uint8_t*)(perm_gm + (int64_t)r * perm_stride),
                         1U, 4096U, 0, 0, 0,
                         static_cast<asc_load_l2_cache_mode>(0), 0ULL, 0U);
  }
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)s_dst,
                       (__gm__ uint8_t*)(shared_gm + (int64_t)m_abs * shared_stride),
                       1U, 4096U, 0, 0, 0,
                       static_cast<asc_load_l2_cache_mode>(0), 0ULL, 0U);
}


#define MOE_LOAD_BF16_128_F32(ptr, out0, out1) \
  do { \
    auto _raw = simd_inst::vlds_norm<bfloat16_t>((ptr), 0); \
    auto _ev = simd_inst::vcvt<float>(_raw, bf16mask, PART_EVEN, MODE_ZEROING); \
    auto _od = simd_inst::vcvt<float>(_raw, bf16mask, PART_ODD, MODE_ZEROING); \
    auto _pr = simd_inst::vintlv(_ev, _od); \
    (out0) = _pr.v0; \
    (out1) = _pr.v1; \
  } while (0)

#define MOE_ROUND_F32_BF16_F32(v) \
  simd_inst::vcvt<float>( \
      simd_inst::vcvt<bfloat16_t>((v), all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING), \
      bf16mask, PART_EVEN, MODE_ZEROING)

// Pure PIPE_V SIMD: exact MoeFinalizeRoutingV2 + shared_expert_gate_add for 1 token (2048 bf16)
__simd_vf__ inline void moe_finalize_gate_add_vf(
    __ubuf__ void* perm_v,
    __ubuf__ void* shared_v,
    __ubuf__ void* prob_v,
    __ubuf__ void* gate_v,
    __ubuf__ void* out_v,
    __ubuf__ void* scratch_f32_v,
    int32_t slot,
    int32_t local_i,
    int32_t p_pad,
    int32_t g_pad) {
  __ubuf__ bfloat16_t* Pb = (__ubuf__ bfloat16_t*)perm_v + slot * (8 * 2048);
  __ubuf__ bfloat16_t* Sb = (__ubuf__ bfloat16_t*)shared_v + slot * 2048;
  __ubuf__ bfloat16_t* Ob = (__ubuf__ bfloat16_t*)out_v + slot * 2048;
  __ubuf__ float* pf32 = (__ubuf__ float*)scratch_f32_v;

  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  auto zero = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto one = simd_inst::vdup<float>(1.0f, all32, MODE_ZEROING);

  // Convert probs[0..7] & gate (bf16) -> broadcast fp32 vectors in PIPE_V (zero PIPE_S!)
  int32_t p_byte_off = (int32_t)((p_pad + local_i * 8) * 2);
  int32_t p_align_b = p_byte_off & ~31;
  int32_t p_lane0 = (p_byte_off - p_align_b) >> 1;
  __ubuf__ bfloat16_t* p_base = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)prob_v + p_align_b);
  decltype(zero) pr0, pr1;
  MOE_LOAD_BF16_128_F32(p_base, pr0, pr1);
  simd_inst::vsts_norm(pr0, pf32, 0, all32);

  int32_t g_byte_off = (int32_t)((g_pad + local_i) * 2);
  int32_t g_align_b = g_byte_off & ~31;
  int32_t g_lane = (g_byte_off - g_align_b) >> 1;
  __ubuf__ bfloat16_t* g_base = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)gate_v + g_align_b);
  decltype(zero) gr0, gr1;
  MOE_LOAD_BF16_128_F32(g_base, gr0, gr1);
  simd_inst::vsts_norm(gr0, pf32 + 64, 0, all32);
  simd_inst::mem_bar(VST_VLD);

  auto w0 = simd_inst::vlds_brc_elem<float>(pf32 + p_lane0 + 0, 0);
  auto w1 = simd_inst::vlds_brc_elem<float>(pf32 + p_lane0 + 1, 0);
  auto w2 = simd_inst::vlds_brc_elem<float>(pf32 + p_lane0 + 2, 0);
  auto w3 = simd_inst::vlds_brc_elem<float>(pf32 + p_lane0 + 3, 0);
  auto w4 = simd_inst::vlds_brc_elem<float>(pf32 + p_lane0 + 4, 0);
  auto w5 = simd_inst::vlds_brc_elem<float>(pf32 + p_lane0 + 5, 0);
  auto w6 = simd_inst::vlds_brc_elem<float>(pf32 + p_lane0 + 6, 0);
  auto w7 = simd_inst::vlds_brc_elem<float>(pf32 + p_lane0 + 7, 0);

  // scale = fp32(bf16(sigmoid(fp32(gate)))) matching _shared_expert_gate_add_kernel!
  auto gv = simd_inst::vlds_brc_elem<float>(pf32 + 64 + g_lane, 0);
  auto ag = simd_inst::vmax(gv, simd_inst::vmuls(gv, -1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING);
  auto eg = simd_inst::vexpdif(simd_inst::vmuls(ag, -1.0f, all32, MODE_ZEROING), zero, all32);
  auto ng = simd_inst::vcmps_lt(gv, 0.0f, all32);
  auto sig_num = simd_inst::vsel(eg, one, ng);
  auto sig_f32 = simd_inst::vdiv_0ulp_ftz_true(sig_num, simd_inst::vadd(eg, one, all32, MODE_ZEROING), all32, MODE_ZEROING);
  auto scale_v = MOE_ROUND_F32_BF16_F32(sig_f32);

  // Main vector loop: 2048 bf16 = 16 iterations of 128 bf16 (2 x 64 fp32)
  for (int32_t off = 0; off < 2048; off += 128) {
    decltype(zero) v0, v1;
    MOE_LOAD_BF16_128_F32(Pb + 0 * 2048 + off, v0, v1);
    auto a0 = simd_inst::vmul(v0, w0, all32, MODE_ZEROING);
    auto a1 = simd_inst::vmul(v1, w0, all32, MODE_ZEROING);

    MOE_LOAD_BF16_128_F32(Pb + 1 * 2048 + off, v0, v1);
    a0 = simd_inst::vadd(a0, simd_inst::vmul(v0, w1, all32, MODE_ZEROING), all32, MODE_ZEROING);
    a1 = simd_inst::vadd(a1, simd_inst::vmul(v1, w1, all32, MODE_ZEROING), all32, MODE_ZEROING);

    MOE_LOAD_BF16_128_F32(Pb + 2 * 2048 + off, v0, v1);
    a0 = simd_inst::vadd(a0, simd_inst::vmul(v0, w2, all32, MODE_ZEROING), all32, MODE_ZEROING);
    a1 = simd_inst::vadd(a1, simd_inst::vmul(v1, w2, all32, MODE_ZEROING), all32, MODE_ZEROING);

    MOE_LOAD_BF16_128_F32(Pb + 3 * 2048 + off, v0, v1);
    a0 = simd_inst::vadd(a0, simd_inst::vmul(v0, w3, all32, MODE_ZEROING), all32, MODE_ZEROING);
    a1 = simd_inst::vadd(a1, simd_inst::vmul(v1, w3, all32, MODE_ZEROING), all32, MODE_ZEROING);

    MOE_LOAD_BF16_128_F32(Pb + 4 * 2048 + off, v0, v1);
    a0 = simd_inst::vadd(a0, simd_inst::vmul(v0, w4, all32, MODE_ZEROING), all32, MODE_ZEROING);
    a1 = simd_inst::vadd(a1, simd_inst::vmul(v1, w4, all32, MODE_ZEROING), all32, MODE_ZEROING);

    MOE_LOAD_BF16_128_F32(Pb + 5 * 2048 + off, v0, v1);
    a0 = simd_inst::vadd(a0, simd_inst::vmul(v0, w5, all32, MODE_ZEROING), all32, MODE_ZEROING);
    a1 = simd_inst::vadd(a1, simd_inst::vmul(v1, w5, all32, MODE_ZEROING), all32, MODE_ZEROING);

    MOE_LOAD_BF16_128_F32(Pb + 6 * 2048 + off, v0, v1);
    a0 = simd_inst::vadd(a0, simd_inst::vmul(v0, w6, all32, MODE_ZEROING), all32, MODE_ZEROING);
    a1 = simd_inst::vadd(a1, simd_inst::vmul(v1, w6, all32, MODE_ZEROING), all32, MODE_ZEROING);

    MOE_LOAD_BF16_128_F32(Pb + 7 * 2048 + off, v0, v1);
    a0 = simd_inst::vadd(a0, simd_inst::vmul(v0, w7, all32, MODE_ZEROING), all32, MODE_ZEROING);
    a1 = simd_inst::vadd(a1, simd_inst::vmul(v1, w7, all32, MODE_ZEROING), all32, MODE_ZEROING);

    // Exact BF16 intermediate rounding for routed output (matches MoeFinalizeRoutingV2)
    auto r0 = MOE_ROUND_F32_BF16_F32(a0);
    auto r1 = MOE_ROUND_F32_BF16_F32(a1);

    // Shared expert gate + exact BF16 intermediate rounding (matches _shared_expert_gate_add_kernel)
    decltype(zero) s0, s1;
    MOE_LOAD_BF16_128_F32(Sb + off, s0, s1);
    auto g0 = MOE_ROUND_F32_BF16_F32(simd_inst::vmul(s0, scale_v, all32, MODE_ZEROING));
    auto g1 = MOE_ROUND_F32_BF16_F32(simd_inst::vmul(s1, scale_v, all32, MODE_ZEROING));

    auto y0 = simd_inst::vadd(g0, r0, all32, MODE_ZEROING);
    auto y1 = simd_inst::vadd(g1, r1, all32, MODE_ZEROING);
    auto b0 = simd_inst::vcvt<bfloat16_t>(y0, all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    auto b1 = simd_inst::vcvt<bfloat16_t>(y1, all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_pack_b32(b0, Ob + off, 0, all32);
    simd_inst::vsts_pack_b32(b1, Ob + off + 64, 0, all32);
  }
}
'''


def make_moe_finalize_gate_add_kernel(*, progs: int = PROGS_DEFAULT, max_m: int = MAX_M_DEFAULT):
    import tilelang
    import tilelang.ascend.language as T

    @tilelang.jit(
        target="ascend",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
    )
    def mk():
        @T.prim_func
        def moe_finalize_gate_add_kernel(
            Perm: T.Tensor((max_m * TOP_K, H_DIM), "bfloat16"),
            Idx: T.Tensor((max_m * TOP_K,), "int32"),
            Probs: T.Tensor((max_m * TOP_K,), "bfloat16"),
            Shared: T.Tensor((max_m, H_DIM), "bfloat16"),
            Gate: T.Tensor((max_m * 4,), "bfloat16"),
            Out: T.Tensor((max_m, H_DIM), "bfloat16"),
            Params: T.Tensor((6,), "int64"),  # [M, perm_stride, shared_stride, gate_stride, out_stride, total_perm]
        ) -> None:
            with T.Kernel(progs) as bx:
                T.import_source(_MOE_CPP_HEADER)

                M = T.Cast("int32", Params[0])
                perm_stride = Params[1]
                shared_stride = Params[2]
                gate_stride = T.Cast("int32", Params[3])
                total_perm = T.Cast("int32", Params[5])

                base_rows = M // progs
                rem_rows = M % progs
                m0 = bx * base_rows + T.min(bx, rem_rows)
                cnt = base_rows + T.if_then_else(bx < rem_rows, 1, 0)

                perm_ub = T.alloc_shared((2, TOP_K, H_DIM), "bfloat16")      # 64 KB
                shared_ub = T.alloc_shared((2, H_DIM), "bfloat16")           #  8 KB
                out_ub = T.alloc_shared((2, H_DIM), "bfloat16")              #  8 KB
                idx_ub = T.alloc_shared((MAX_ROWS_PER_CORE * TOP_K + 16,), "int32")      # ~1 KB
                prob_ub = T.alloc_shared((MAX_ROWS_PER_CORE * TOP_K + 128,), "bfloat16") # ~0.8 KB
                gate_ub = T.alloc_shared((MAX_ROWS_PER_CORE + 128,), "bfloat16")         # ~0.3 KB
                meta_pad_ub = T.alloc_shared((8,), "int32")
                scratch_f32_ub = T.alloc_shared((128,), "float32")           # 512 B

                if cnt > 0:
                    T.evaluate(
                        T.call_extern(
                            "handle",
                            "moe_load_meta_once",
                            T.access_ptr(Idx, "r"),
                            T.access_ptr(Probs, "r"),
                            T.access_ptr(Gate, "r"),
                            T.access_ptr(idx_ub, "w"),
                            T.access_ptr(prob_ub, "w"),
                            T.access_ptr(gate_ub, "w"),
                            T.access_ptr(meta_pad_ub, "w"),
                            m0,
                            cnt,
                            gate_stride,
                        )
                    )
                    T.evaluate(T.call_extern("handle", "moe_mte2_v_set", 2))
                    T.evaluate(T.call_extern("handle", "moe_mte2_s_sync"))
                    p_pad = meta_pad_ub[0]
                    g_pad = meta_pad_ub[1]

                    T.evaluate(T.call_extern("handle", "moe_v_mte2_set", 1))
                    T.evaluate(T.call_extern("handle", "moe_mte3_v_set", 0))
                    T.evaluate(T.call_extern("handle", "moe_mte3_v_set", 1))

                    T.evaluate(
                        T.call_extern(
                            "handle",
                            "moe_load_token_slot",
                            T.access_ptr(Perm, "r"),
                            T.access_ptr(Shared, "r"),
                            T.access_ptr(idx_ub, "r"),
                            T.access_ptr(perm_ub, "w"),
                            T.access_ptr(shared_ub, "w"),
                            0,
                            0,
                            m0,
                            total_perm,
                            perm_stride,
                            shared_stride,
                        )
                    )
                    T.evaluate(T.call_extern("handle", "moe_mte2_v_set", 0))
                    T.evaluate(T.call_extern("handle", "moe_mte2_v_wait", 2))

                    for i in T.serial(cnt):
                        slot = i % 2
                        nxt = i + 1
                        nslot = nxt % 2
                        if nxt < cnt:
                            T.evaluate(T.call_extern("handle", "moe_v_mte2_wait", nslot))
                            T.evaluate(
                                T.call_extern(
                                    "handle",
                                    "moe_load_token_slot",
                                    T.access_ptr(Perm, "r"),
                                    T.access_ptr(Shared, "r"),
                                    T.access_ptr(idx_ub, "r"),
                                    T.access_ptr(perm_ub, "w"),
                                    T.access_ptr(shared_ub, "w"),
                                    nslot,
                                    nxt,
                                    m0 + nxt,
                                    total_perm,
                                    perm_stride,
                                    shared_stride,
                                )
                            )
                            T.evaluate(T.call_extern("handle", "moe_mte2_v_set", nslot))

                        T.evaluate(T.call_extern("handle", "moe_mte2_v_wait", slot))
                        T.evaluate(T.call_extern("handle", "moe_mte3_v_wait", slot))
                        T.evaluate(
                            T.call_extern(
                                "handle",
                                "moe_finalize_gate_add_vf",
                                T.access_ptr(perm_ub, "r"),
                                T.access_ptr(shared_ub, "r"),
                                T.access_ptr(prob_ub, "r"),
                                T.access_ptr(gate_ub, "r"),
                                T.access_ptr(out_ub, "w"),
                                T.access_ptr(scratch_f32_ub, "rw"),
                                slot,
                                i,
                                p_pad,
                                g_pad,
                            )
                        )
                        T.evaluate(T.call_extern("handle", "moe_v_mte2_set", slot))
                        T.evaluate(T.call_extern("handle", "moe_v_mte3_sync", slot))
                        T.copy(out_ub[slot, 0:H_DIM], Out[m0 + i, 0:H_DIM])
                        T.evaluate(T.call_extern("handle", "moe_mte3_v_set", slot))

                    T.evaluate(T.call_extern("handle", "moe_v_mte2_wait", 0))
                    T.evaluate(T.call_extern("handle", "moe_v_mte2_wait", 1))
                    T.evaluate(T.call_extern("handle", "moe_mte3_v_wait", 0))
                    T.evaluate(T.call_extern("handle", "moe_mte3_v_wait", 1))

        return moe_finalize_gate_add_kernel

    return mk


def build_moe_finalize_gate_add_elf(
    out_dir: str | Path,
    *,
    progs: int = PROGS_DEFAULT,
    max_m: int = MAX_M_DEFAULT,
) -> Path:
    import re
    import shutil
    import time
    import tilelang
    from tilelang.contrib.bisheng import compile_ascend

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"moe_finalize_gate_add_p{progs}_h{H_DIM}_k{TOP_K}"
    cpp_path = out_dir / f"{tag}.cpp"
    elf_path = out_dir / f"{tag}.elf"
    meta_path = elf_path.with_suffix(".meta.json")

    tl_inc = str(Path(tilelang.__file__).resolve().parent.parent / "src")
    if not (Path(tl_inc) / "tl_templates").is_dir():
        tl_inc = str(Path(tilelang.__file__).resolve().parent / "src")
    cann_inc = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest") + "/include"

    t0 = time.time()
    src = make_moe_finalize_gate_add_kernel(progs=progs, max_m=max_m)().get_kernel_source()
    cpp_path.write_text(src, encoding="utf-8")

    m = re.search(r"__global__\s+(?:__aicore__|__vector__|__mix__\([^)]*\))\s+void\s+(\w+)\s*\(([^)]*)\)", src)
    assert m is not None, "Failed to parse kernel signature"
    sym = m.group(1)
    param_order = [tok.strip().split()[-1].lstrip("*") for tok in m.group(2).split(",") if tok.strip()]
    print(f"[MOE-EXPORT] {cpp_path} ({len(src)} B) sym={sym} params={len(param_order)} in {time.time() - t0:.2f}s", flush=True)

    t1 = time.time()
    out_bin = compile_ascend(src, target_format="aibin", options=[f"-I{tl_inc}", f"-I{cann_inc}"])
    if isinstance(out_bin, (bytes, bytearray)):
        elf_path.write_bytes(out_bin)
    elif isinstance(out_bin, str) and os.path.isfile(out_bin):
        shutil.copy2(out_bin, elf_path)
    else:
        raise RuntimeError(f"Unexpected compile_ascend return: {type(out_bin)}")

    sha = hashlib.sha256(elf_path.read_bytes()).hexdigest()
    meta_path.write_text(
        json.dumps(
            {
                "symbol": sym,
                "progs": progs,
                "param_order": param_order,
                "sha256": sha,
                "h_dim": H_DIM,
                "top_k": TOP_K,
                "max_m": max_m,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[MOE-ELF] {elf_path} ({elf_path.stat().st_size} B, sha256={sha[:16]}) in {time.time() - t1:.2f}s", flush=True)
    return elf_path
