"""Phase 5 Task N-4A (v2): 56-AIV Full-Width 8192 Burst Fused GDN Prepare + CausalConv1d Direct-ELF.

v2 upgrades over v1 (27.83 us -> target ~13-15 us/layer):
  - Unified CHUNK=4096 (8 KB) 2D row layout: 100% shape-matched T.copy for 16-48 KB contiguous bursts
    (ConvState s0..s2 = 1x48 KB MTE2; ConvState write-back = 1x32 KB + 1x48 KB MTE3; QKVZ = 3x16 KB).
  - 100% MTE3/V overlap: ConvState & BA write-backs execute concurrently with PIPE_V computing y0/y1/y2.
  - Total UB = w_ub(64 KB) + s_ub(48 KB) + x_ub(48 KB) + y_ub(16 KB) + ba_ub(0.75 KB) = 176.75 KB <= 192 KB.
"""

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

V_BLOCKS = 56
D_DIM = 8192
CHUNK = 4096          # 8 KB; divides 8192 (2), 12288 (3), 65536 (16), 626688 (153)
CONV_W = 4
MAX_Q = 3
MAX_BATCH = 128
MAX_PAGES = 8192
MAX_CONV_ROWS = MAX_PAGES * 256   # covers stride0 up to 1M bf16 elems/page in int32 safely
MAX_TOK_ROWS = 512 * 4            # covers mixed_qkvz stride0 up to 16384 in int32 safely
BA_WIDTH = 32

_N4_CPP_HEADER = r'''
#include <tl_templates/ascend/simd_inst.h>

__aicore__ inline void n4_mte2_v()    { asc_sync_notify(PIPE_MTE2, PIPE_V,    static_cast<event_t>(6)); asc_sync_wait(PIPE_MTE2, PIPE_V,    static_cast<event_t>(6)); }
__aicore__ inline void n4_mte2_mte3() { asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(6)); asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(6)); }
__aicore__ inline void n4_v_mte3()    { asc_sync_notify(PIPE_V,    PIPE_MTE3, static_cast<event_t>(6)); asc_sync_wait(PIPE_V,    PIPE_MTE3, static_cast<event_t>(6)); }
__aicore__ inline void n4_mte3_v()    { asc_sync_notify(PIPE_MTE3, PIPE_V,    static_cast<event_t>(6)); asc_sync_wait(PIPE_MTE3, PIPE_V,    static_cast<event_t>(6)); }
__aicore__ inline void n4_mte3_mte2() { asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(6)); asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(6)); }
__aicore__ inline void n4_v_mte2()    { asc_sync_notify(PIPE_V,    PIPE_MTE2, static_cast<event_t>(6)); asc_sync_wait(PIPE_V,    PIPE_MTE2, static_cast<event_t>(6)); }

#define N4_LOAD_BF16_128(ptr, o0, o1) \
  do { \
    auto _raw = simd_inst::vlds_norm<bfloat16_t>((ptr), 0); \
    auto _pr = simd_inst::vintlv(simd_inst::vcvt<float>(_raw, bf16mask, PART_EVEN, MODE_ZEROING), \
                                 simd_inst::vcvt<float>(_raw, bf16mask, PART_ODD, MODE_ZEROING)); \
    (o0) = _pr.v0; (o1) = _pr.v1; \
  } while (0)

#define N4_STORE_BF16_128(i0, i1, dst) \
  do { \
    auto _b0 = simd_inst::vcvt<bfloat16_t>((i0), all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING); \
    auto _b1 = simd_inst::vcvt<bfloat16_t>((i1), all32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING); \
    simd_inst::vsts_pack_b32(_b0, (dst), 0, all32); \
    simd_inst::vsts_pack_b32(_b1, (dst) + 64, 0, all32); \
  } while (0)

#define N4_SILU_F32(z, out_v) \
  do { \
    auto _az = simd_inst::vmax((z), simd_inst::vmuls((z), -1.0f, all32, MODE_ZEROING), all32, MODE_ZEROING); \
    auto _e = simd_inst::vexpdif(simd_inst::vmuls(_az, -1.0f, all32, MODE_ZEROING), zero, all32); \
    auto _neg = simd_inst::vcmps_lt((z), 0.0f, all32); \
    auto _num = simd_inst::vsel(simd_inst::vmul((z), _e, all32, MODE_ZEROING), (z), _neg); \
    (out_v) = simd_inst::vdiv_0ulp_ftz_true(_num, simd_inst::vadd(_e, one, all32, MODE_ZEROING), all32, MODE_ZEROING); \
  } while (0)

__simd_vf__ inline void n4_conv1d_1tok_8192_vf(
    __ubuf__ void* a_v,
    __ubuf__ void* b_v,
    __ubuf__ void* c_v,
    __ubuf__ void* d_v,
    __ubuf__ void* w_v,
    __ubuf__ void* y_v,
    int32_t use_silu) {
  __ubuf__ bfloat16_t* Ab = (__ubuf__ bfloat16_t*)a_v;
  __ubuf__ bfloat16_t* Bb = (__ubuf__ bfloat16_t*)b_v;
  __ubuf__ bfloat16_t* Cb = (__ubuf__ bfloat16_t*)c_v;
  __ubuf__ bfloat16_t* Db = (__ubuf__ bfloat16_t*)d_v;
  __ubuf__ bfloat16_t* Wb = (__ubuf__ bfloat16_t*)w_v;
  __ubuf__ bfloat16_t* Yb = (__ubuf__ bfloat16_t*)y_v;

  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  auto zero = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  auto one = simd_inst::vdup<float>(1.0f, all32, MODE_ZEROING);

  for (int32_t off = 0; off < 8192; off += 128) {
    decltype(zero) w00, w01, w10, w11, w20, w21, w30, w31;
    N4_LOAD_BF16_128(Wb + 0 * 8192 + off, w00, w01);
    N4_LOAD_BF16_128(Wb + 1 * 8192 + off, w10, w11);
    N4_LOAD_BF16_128(Wb + 2 * 8192 + off, w20, w21);
    N4_LOAD_BF16_128(Wb + 3 * 8192 + off, w30, w31);

    decltype(zero) a0, a1, b0, b1, c0, c1, d0, d1;
    N4_LOAD_BF16_128(Ab + off, a0, a1);
    N4_LOAD_BF16_128(Bb + off, b0, b1);
    N4_LOAD_BF16_128(Cb + off, c0, c1);
    N4_LOAD_BF16_128(Db + off, d0, d1);

    auto y0 = simd_inst::vadd(
        simd_inst::vadd(simd_inst::vmul(a0, w00, all32, MODE_ZEROING), simd_inst::vmul(b0, w10, all32, MODE_ZEROING), all32, MODE_ZEROING),
        simd_inst::vadd(simd_inst::vmul(c0, w20, all32, MODE_ZEROING), simd_inst::vmul(d0, w30, all32, MODE_ZEROING), all32, MODE_ZEROING),
        all32, MODE_ZEROING);
    auto y1 = simd_inst::vadd(
        simd_inst::vadd(simd_inst::vmul(a1, w01, all32, MODE_ZEROING), simd_inst::vmul(b1, w11, all32, MODE_ZEROING), all32, MODE_ZEROING),
        simd_inst::vadd(simd_inst::vmul(c1, w21, all32, MODE_ZEROING), simd_inst::vmul(d1, w31, all32, MODE_ZEROING), all32, MODE_ZEROING),
        all32, MODE_ZEROING);
    if (use_silu) {
      decltype(zero) r0, r1;
      N4_SILU_F32(y0, r0);
      N4_SILU_F32(y1, r1);
      y0 = r0; y1 = r1;
    }
    N4_STORE_BF16_128(y0, y1, Yb + off);
  }
}

__simd_vf__ inline void n4_zero_8192_vf(__ubuf__ void* y_v) {
  __ubuf__ bfloat16_t* Yb = (__ubuf__ bfloat16_t*)y_v;
  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  auto zero = simd_inst::vdup<float>(0.0f, all32, MODE_ZEROING);
  for (int32_t off = 0; off < 8192; off += 128) {
    N4_STORE_BF16_128(zero, zero, Yb + off);
  }
}
'''


def make_gdn_prepare_conv1d_kernel(*, has_bias: bool = False, use_silu: bool = True) -> Any:
    import tilelang
    import tilelang.ascend.language as T

    @tilelang.jit(target="ascend", pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False})
    def mk():
        @T.prim_func
        def gdn_n4_prepare_conv1d_kernel(
            MixedQKVZ: T.Tensor((MAX_TOK_ROWS, CHUNK), "bfloat16"),
            MixedBA: T.Tensor((512, 2 * BA_WIDTH), "bfloat16"),
            ConvState: T.Tensor((MAX_CONV_ROWS, CHUNK), "bfloat16"),
            Weight: T.Tensor((CONV_W, D_DIM), "bfloat16"),
            Bias: T.Tensor((D_DIM,), "bfloat16"),
            ConvIdx: T.Tensor((MAX_BATCH,), "int32"),
            NumAcc: T.Tensor((MAX_BATCH,), "int32"),
            Off: T.Tensor((MAX_BATCH + 1,), "int32"),
            OutQKV: T.Tensor((512 * 2, CHUNK), "bfloat16"),
            OutB: T.Tensor((512, BA_WIDTH), "bfloat16"),
            OutA: T.Tensor((512, BA_WIDTH), "bfloat16"),
            Params: T.Tensor((8,), "int64"),  # [batch, pages, qkvz_st0, out_st0, conv_st0, conv_st1, has_ba, null_id]
        ) -> None:
            with T.Kernel(V_BLOCKS) as aid:
                T.import_source(_N4_CPP_HEADER)

                batch = T.Cast("int32", Params[0])
                pages = T.Cast("int32", Params[1])
                qkvz_rst = T.Cast("int32", Params[2] // CHUNK)
                out_rst = T.Cast("int32", Params[3] // CHUNK)
                conv_p_rst = T.Cast("int32", Params[4] // CHUNK)
                conv_t_rst = T.Cast("int32", Params[5] // CHUNK)
                has_ba = T.Cast("int32", Params[6])
                null_id = T.Cast("int32", Params[7])

                # 64 + 48 + 48 + 16 + 0.75 = 176.75 KB <= 192 KB
                w_ub = T.alloc_shared((CONV_W, D_DIM), "bfloat16")
                s_ub = T.alloc_shared((6, CHUNK), "bfloat16")     # 3 tokens x 2 chunks = 48 KB
                x_ub = T.alloc_shared((6, CHUNK), "bfloat16")     # 3 tokens x 2 chunks = 48 KB
                y_ub = T.alloc_shared((2, CHUNK), "bfloat16")     # 1 token x 2 chunks = 16 KB
                ba_ub = T.alloc_shared((3, 2 * BA_WIDTH), "bfloat16")

                T.copy(Weight[0:CONV_W, 0:D_DIM], w_ub[0:CONV_W, 0:D_DIM])
                T.evaluate(T.call_extern("handle", "n4_mte2_v"))

                n_iters = (batch + V_BLOCKS - 1) // V_BLOCKS
                for it in T.serial(n_iters):
                    b = it * V_BLOCKS + aid
                    if b < batch:
                        q_start = Off[b]
                        q_end = Off[b + 1]
                        seg_len = T.min(T.max(q_end - q_start, 0), MAX_Q)
                        page = ConvIdx[b]
                        valid_page = (page != null_id) and (page >= 0) and (page < pages)
                        acc_off = T.min(T.max(NumAcc[b] - 1, 0), 2)

                        if seg_len > 0:
                            # 1) Back-to-back MTE2: 1x48 KB ConvState + 3x16 KB QKVZ + 384 B BA
                            if valid_page:
                                s_base = page * conv_p_rst + acc_off * conv_t_rst
                                T.copy(ConvState[s_base : s_base + 6, 0:CHUNK], s_ub[0:6, 0:CHUNK])
                            for p in T.unroll(MAX_Q):
                                if p < seg_len:
                                    x_r = (q_start + p) * qkvz_rst
                                    T.copy(MixedQKVZ[x_r : x_r + 2, 0:CHUNK], x_ub[2 * p : 2 * p + 2, 0:CHUNK])
                            if has_ba != 0:
                                for p in T.unroll(MAX_Q):
                                    if p < seg_len:
                                        T.copy(MixedBA[q_start + p, 0 : 2 * BA_WIDTH], ba_ub[p, 0 : 2 * BA_WIDTH])

                            T.evaluate(T.call_extern("handle", "n4_mte2_mte3"))
                            T.evaluate(T.call_extern("handle", "n4_mte2_v"))

                            # 2) Launch ConvState (32 KB + 48 KB) & BA MTE3 write-backs overlapping 100% with PIPE_V!
                            if has_ba != 0:
                                for p in T.unroll(MAX_Q):
                                    if p < seg_len:
                                        T.copy(ba_ub[p, 0:BA_WIDTH], OutB[q_start + p, 0:BA_WIDTH])
                                        T.copy(ba_ub[p, BA_WIDTH : 2 * BA_WIDTH], OutA[q_start + p, 0:BA_WIDTH])
                            if valid_page:
                                p_base = page * conv_p_rst
                                T.copy(s_ub[2:6, 0:CHUNK], ConvState[p_base : p_base + 4, 0:CHUNK])
                                if seg_len == 3:
                                    T.copy(x_ub[0:6, 0:CHUNK], ConvState[p_base + 4 : p_base + 10, 0:CHUNK])
                                else:
                                    for p in T.unroll(MAX_Q):
                                        if p < seg_len:
                                            T.copy(
                                                x_ub[2 * p : 2 * p + 2, 0:CHUNK],
                                                ConvState[p_base + (2 + p) * conv_t_rst : p_base + (2 + p) * conv_t_rst + 2, 0:CHUNK],
                                            )

                            # 3) Compute y0, y1, y2 in PIPE_V while ConvState MTE3 drains in background!
                            if valid_page:
                                T.evaluate(
                                    T.call_extern(
                                        "handle", "n4_conv1d_1tok_8192_vf",
                                        T.access_ptr(s_ub[0, 0], "r"), T.access_ptr(s_ub[2, 0], "r"),
                                        T.access_ptr(s_ub[4, 0], "r"), T.access_ptr(x_ub[0, 0], "r"),
                                        T.access_ptr(w_ub[0, 0], "r"), T.access_ptr(y_ub[0, 0], "w"),
                                        1 if use_silu else 0,
                                    )
                                )
                                T.evaluate(T.call_extern("handle", "n4_v_mte3"))
                                T.copy(y_ub[0:2, 0:CHUNK], OutQKV[(q_start + 0) * out_rst : (q_start + 0) * out_rst + 2, 0:CHUNK])
                                T.evaluate(T.call_extern("handle", "n4_mte3_v"))

                                if seg_len >= 2:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle", "n4_conv1d_1tok_8192_vf",
                                            T.access_ptr(s_ub[2, 0], "r"), T.access_ptr(s_ub[4, 0], "r"),
                                            T.access_ptr(x_ub[0, 0], "r"), T.access_ptr(x_ub[2, 0], "r"),
                                            T.access_ptr(w_ub[0, 0], "r"), T.access_ptr(y_ub[0, 0], "w"),
                                            1 if use_silu else 0,
                                        )
                                    )
                                    T.evaluate(T.call_extern("handle", "n4_v_mte3"))
                                    T.copy(y_ub[0:2, 0:CHUNK], OutQKV[(q_start + 1) * out_rst : (q_start + 1) * out_rst + 2, 0:CHUNK])
                                    T.evaluate(T.call_extern("handle", "n4_mte3_v"))

                                if seg_len >= 3:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle", "n4_conv1d_1tok_8192_vf",
                                            T.access_ptr(s_ub[4, 0], "r"), T.access_ptr(x_ub[0, 0], "r"),
                                            T.access_ptr(x_ub[2, 0], "r"), T.access_ptr(x_ub[4, 0], "r"),
                                            T.access_ptr(w_ub[0, 0], "r"), T.access_ptr(y_ub[0, 0], "w"),
                                            1 if use_silu else 0,
                                        )
                                    )
                                    T.evaluate(T.call_extern("handle", "n4_v_mte3"))
                                    T.copy(y_ub[0:2, 0:CHUNK], OutQKV[(q_start + 2) * out_rst : (q_start + 2) * out_rst + 2, 0:CHUNK])
                                    T.evaluate(T.call_extern("handle", "n4_mte3_v"))
                            else:
                                T.evaluate(T.call_extern("handle", "n4_zero_8192_vf", T.access_ptr(y_ub[0, 0], "w")))
                                T.evaluate(T.call_extern("handle", "n4_v_mte3"))
                                for p in T.unroll(MAX_Q):
                                    if p < seg_len:
                                        T.copy(y_ub[0:2, 0:CHUNK], OutQKV[(q_start + p) * out_rst : (q_start + p) * out_rst + 2, 0:CHUNK])
                                T.evaluate(T.call_extern("handle", "n4_mte3_v"))

                            T.evaluate(T.call_extern("handle", "n4_mte3_mte2"))
                            T.evaluate(T.call_extern("handle", "n4_v_mte2"))

        return gdn_n4_prepare_conv1d_kernel

    return mk


def build_gdn_n4_conv1d_elf(out_dir: str | Path, *, has_bias: bool = False, use_silu: bool = True) -> Path:
    import tilelang
    from tilelang.contrib.bisheng import compile_ascend

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"gdn_n4_conv1d_b{int(has_bias)}_s{int(use_silu)}"
    cpp_path = out_dir / f"{tag}.cpp"
    elf_path = out_dir / f"{tag}.elf"
    meta_path = elf_path.with_suffix(".meta.json")

    tl_inc = str(Path(tilelang.__file__).resolve().parent.parent / "src")
    if not (Path(tl_inc) / "tl_templates").is_dir():
        tl_inc = str(Path(tilelang.__file__).resolve().parent / "src")
    cann_inc = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest") + "/include"

    t0 = time.time()
    src = make_gdn_prepare_conv1d_kernel(has_bias=has_bias, use_silu=use_silu)().get_kernel_source()
    cpp_path.write_text(src, encoding="utf-8")
    m = re.search(r"__global__\s+(?:__aicore__|__vector__|__mix__\([^)]*\))\s+void\s+(\w+)\s*\(([^)]*)\)", src)
    assert m is not None, f"Failed to parse signature for {tag}"
    sym = m.group(1)
    param_order = [tok.strip().split()[-1].lstrip("*") for tok in m.group(2).split(",") if tok.strip()]
    print(f"[N4-EXPORT] {tag} ({len(src)} B) sym={sym} progs={V_BLOCKS} params={len(param_order)} in {time.time() - t0:.2f}s", flush=True)

    t1 = time.time()
    out_bin = compile_ascend(src, target_format="aibin", options=[f"-I{tl_inc}", f"-I{cann_inc}"])
    if isinstance(out_bin, (bytes, bytearray)):
        elf_path.write_bytes(out_bin)
    elif isinstance(out_bin, str) and os.path.isfile(out_bin):
        shutil.copy2(out_bin, elf_path)
    else:
        raise RuntimeError(f"Unexpected compile_ascend return: {type(out_bin)}")

    sha = hashlib.sha256(elf_path.read_bytes()).hexdigest()
    meta_path.write_text(json.dumps({"symbol": sym, "progs": V_BLOCKS, "param_order": param_order, "sha256": sha}, indent=2), encoding="utf-8")
    print(f"[N4-ELF] {elf_path} ({elf_path.stat().st_size} B, sha256={sha[:16]}) in {time.time() - t1:.2f}s", flush=True)
    return elf_path
