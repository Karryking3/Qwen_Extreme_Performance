#!/usr/bin/env python3
"""Pure-56-AIV Direct-ELF v5.1 Hardware-SIMD Per-Row FP8-E4M3FN quantizer for GDN Q/K probes (0 PIPE_S, 0 V_S)."""

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

HEAD_DIM = 128

FP8_QK_HW_SIMD = r'''
#include <tl_templates/ascend/simd_inst.h>

// Quantize all 16 heads (16 x 128 bf16) -> fp8_e4_t[16, 128] + float[16] scale in ONE pure PIPE_V VF call!
__simd_vf__ inline void qk_v51_quant_16rows_vf(
    __ubuf__ void* bf_v,
    __ubuf__ void* fp8_v,
    __ubuf__ void* sc_v,
    __ubuf__ void* rcp_v) {
  __ubuf__ bfloat16_t* Bf = (__ubuf__ bfloat16_t*)bf_v;
  __ubuf__ fp8_e4_t* Out = (__ubuf__ fp8_e4_t*)fp8_v;
  __ubuf__ float* Sc = (__ubuf__ float*)sc_v;
  __ubuf__ float* Rcp = (__ubuf__ float*)rcp_v;

  vector_bool all32 = asc_create_mask_b32(PAT_ALL);
  vector_bool one32 = asc_create_mask_b32(PAT_VL1);
  vector_bool bf16mask = asc_create_mask_b16(PAT_ALL);
  vector_bool m8 = asc_create_mask_b8(PAT_ALL);
  auto eps_v = simd_inst::vdup<float>(1.0e-12f, all32, MODE_ZEROING);
  auto inv448 = simd_inst::vdup<float>(1.0f / 448.0f, all32, MODE_ZEROING);
  auto one_v = simd_inst::vdup<float>(1.0f, all32, MODE_ZEROING);

  // Pass 1: compute peak/448 for all 16 rows (ZERO mem_bar inside loop!)
  for (int32_t h = 0; h < 16; ++h) {
    auto raw = simd_inst::vlds_norm<bfloat16_t>(Bf + h * 128, 0);
    auto pr = simd_inst::vintlv(
        simd_inst::vcvt<float>(raw, bf16mask, PART_EVEN, MODE_ZEROING),
        simd_inst::vcvt<float>(raw, bf16mask, PART_ODD, MODE_ZEROING));
    auto am = simd_inst::vmax(
        simd_inst::vabs(pr.v0, all32, MODE_ZEROING),
        simd_inst::vabs(pr.v1, all32, MODE_ZEROING),
        all32, MODE_ZEROING);
    auto peak = simd_inst::vmax(simd_inst::vcmax(am, all32, MODE_ZEROING), eps_v, all32, MODE_ZEROING);
    auto sc = simd_inst::vmul(peak, inv448, all32, MODE_ZEROING);
    simd_inst::vsts_1st(sc, Sc + h, 0, one32);
  }
  simd_inst::mem_bar(VST_VLD);

  // Single vectorized reciprocal for all 16 scales at once!
  auto sc16 = simd_inst::vlds_norm<float>(Sc, 0);
  auto rcp16 = simd_inst::vdiv(one_v, sc16, all32, MODE_ZEROING);
  simd_inst::vsts_norm(rcp16, Rcp, 0, all32);
  simd_inst::mem_bar(VST_VLD);

  // Pass 2: hardware 1-cycle FP32 -> E4M3 + vsts_pack_quarter (ZERO mem_bar, ZERO PIPE_S!)
  for (int32_t h = 0; h < 16; ++h) {
    auto raw = simd_inst::vlds_norm<bfloat16_t>(Bf + h * 128, 0);
    auto pr = simd_inst::vintlv(
        simd_inst::vcvt<float>(raw, bf16mask, PART_EVEN, MODE_ZEROING),
        simd_inst::vcvt<float>(raw, bf16mask, PART_ODD, MODE_ZEROING));
    auto rcp_b = simd_inst::vlds_brc_elem<float>(Rcp + h, 0);
    auto y0 = simd_inst::vmul(pr.v0, rcp_b, all32, MODE_ZEROING);
    auto y1 = simd_inst::vmul(pr.v1, rcp_b, all32, MODE_ZEROING);
    auto q0 = simd_inst::vcvt<fp8_e4_t>(y0, all32, ROUND_R, RS_ENABLE, PART_P0, MODE_ZEROING);
    auto q1 = simd_inst::vcvt<fp8_e4_t>(y1, all32, ROUND_R, RS_ENABLE, PART_P0, MODE_ZEROING);
    simd_inst::vsts_pack_quarter(q0, Out + h * 128 + 0, 0, m8);
    simd_inst::vsts_pack_quarter(q1, Out + h * 128 + 64, 0, m8);
  }
}
'''


def make_gdn_v5_quant_qk_kernel(
    *,
    hk: int = 16,
    max_tokens: int = 512,
    progs: int = 56,
) -> Any:
    """Pure-56-AIV v5.1 kernel: hardware FP8 quantize strided Q & K [tokens, hk, 128] bf16 -> fp8_e4m3fn + fp32 scale."""
    import tilelang
    import tilelang.ascend.language as T

    max_qkv_rows = max_tokens * 128

    @tilelang.jit(
        target="ascend",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
    )
    def mk():
        @T.prim_func
        def gdn_v5_quant_qk_kernel(
            Q: T.Tensor((max_qkv_rows, HEAD_DIM), "bfloat16"),
            K: T.Tensor((max_qkv_rows, HEAD_DIM), "bfloat16"),
            Q_fp8: T.Tensor((max_tokens, hk, HEAD_DIM), "uint8"),
            K_fp8: T.Tensor((max_tokens, hk, HEAD_DIM), "uint8"),
            Q_sc: T.Tensor((max_tokens, hk), "float32"),
            K_sc: T.Tensor((max_tokens, hk), "float32"),
            Params: T.Tensor((4,), "int64"),
        ) -> None:
            with T.Kernel(progs) as bx:
                T.import_source(FP8_QK_HW_SIMD)
                tokens = T.Cast("int32", Params[0])
                q_rst = T.Cast("int32", Params[1])
                k_rst = T.Cast("int32", Params[2])

                q_bf_ub = T.alloc_shared((hk, HEAD_DIM), "bfloat16")
                k_bf_ub = T.alloc_shared((hk, HEAD_DIM), "bfloat16")
                q_fp8_ub = T.alloc_shared((hk, HEAD_DIM), "uint8")
                k_fp8_ub = T.alloc_shared((hk, HEAD_DIM), "uint8")
                q_sc_ub = T.alloc_shared((64,), "float32")
                k_sc_ub = T.alloc_shared((64,), "float32")
                rcp_ub = T.alloc_shared((64,), "float32")

                n_waves = (tokens + progs - 1) // progs
                for w in T.serial(n_waves):
                    tok = w * progs + bx
                    if tok < tokens:
                        q_row0 = tok * q_rst
                        k_row0 = tok * k_rst
                        T.copy(Q[q_row0 : q_row0 + hk, 0:HEAD_DIM], q_bf_ub[0:hk, 0:HEAD_DIM])
                        T.copy(K[k_row0 : k_row0 + hk, 0:HEAD_DIM], k_bf_ub[0:hk, 0:HEAD_DIM])
                        T.ascend_set_flag("MTE2_V", 0)
                        T.ascend_wait_flag("MTE2_V", 0)

                        T.evaluate(
                            T.call_extern(
                                "handle",
                                "qk_v51_quant_16rows_vf",
                                T.access_ptr(q_bf_ub[0, 0], "r"),
                                T.access_ptr(q_fp8_ub[0, 0], "w"),
                                T.access_ptr(q_sc_ub[0], "w"),
                                T.access_ptr(rcp_ub[0], "w"),
                            )
                        )
                        T.evaluate(
                            T.call_extern(
                                "handle",
                                "qk_v51_quant_16rows_vf",
                                T.access_ptr(k_bf_ub[0, 0], "r"),
                                T.access_ptr(k_fp8_ub[0, 0], "w"),
                                T.access_ptr(k_sc_ub[0], "w"),
                                T.access_ptr(rcp_ub[0], "w"),
                            )
                        )

                        T.ascend_set_flag("V_MTE3", 0)
                        T.ascend_wait_flag("V_MTE3", 0)
                        T.copy(q_fp8_ub[0:hk, 0:HEAD_DIM], Q_fp8[tok, 0:hk, 0:HEAD_DIM])
                        T.copy(k_fp8_ub[0:hk, 0:HEAD_DIM], K_fp8[tok, 0:hk, 0:HEAD_DIM])
                        T.copy(q_sc_ub[0:hk], Q_sc[tok, 0:hk])
                        T.copy(k_sc_ub[0:hk], K_sc[tok, 0:hk])
                        T.ascend_set_flag("MTE3_MTE2", 0)
                        T.ascend_wait_flag("MTE3_MTE2", 0)

        return gdn_v5_quant_qk_kernel

    return mk


def build_quant_qk_elf(
    out_dir: Any,
    *,
    hk: int = 16,
    max_tokens: int = 512,
    progs: int = 56,
) -> Path:
    import tilelang
    from tilelang.contrib.bisheng import compile_ascend

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cpp_path = out_dir / "gdn_v5_quant_qk.cpp"
    elf_path = out_dir / "gdn_v5_quant_qk.elf"
    meta_path = elf_path.with_suffix(".meta.json")

    tl_root = Path(tilelang.__file__).resolve().parent
    tl_inc = str(tl_root / "src") if (tl_root / "src").is_dir() else str(tl_root.parent / "src")
    cann_inc = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest") + "/include"

    t0 = time.time()
    src = make_gdn_v5_quant_qk_kernel(hk=hk, max_tokens=max_tokens, progs=progs)().get_kernel_source()
    cpp_path.write_text(src, encoding="utf-8")
    m = re.search(r"__global__\s+(?:__aicore__|__vector__|__mix__\([^)]*\))\s+void\s+(\w+)\s*\(([^)]*)\)", src)
    assert m is not None, "Failed to parse quant_qk signature"
    sym = m.group(1)
    param_order = [tok.strip().split()[-1].lstrip("*&") for tok in m.group(2).split(",") if tok.strip()]

    out_bin = compile_ascend(src, target_format="aibin", options=[f"-I{tl_inc}", f"-I{cann_inc}"])
    if isinstance(out_bin, (bytes, bytearray)):
        elf_path.write_bytes(out_bin)
    else:
        shutil.copy2(out_bin, elf_path)
    sha = hashlib.sha256(elf_path.read_bytes()).hexdigest()
    meta_path.write_text(
        json.dumps({"symbol": sym, "progs": progs, "param_order": param_order, "sha256": sha}, indent=2),
        encoding="utf-8",
    )
    print(f"[V5.1-QK-ELF] {elf_path} ({elf_path.stat().st_size} B, sha256={sha[:16]}) in {time.time()-t0:.2f}s", flush=True)
    return elf_path
