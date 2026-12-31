#!/usr/bin/env python3
"""Read-only CPU probe for GDN N-1 v5 (in-place 8-bit S): simd_inst.h signatures + TileLang T.gemm int8/fp8."""

import re
from pathlib import Path


def main() -> None:
    import tilelang
    import tilelang.ascend.language as T

    tl_root = Path(tilelang.__file__).resolve().parent
    tl_src = tl_root / "src" if (tl_root / "src").is_dir() else tl_root.parent / "src"
    simd_h = tl_src / "tl_templates" / "ascend" / "simd_inst.h"
    print(f"=== simd_inst.h: {simd_h} ===", flush=True)
    if simd_h.is_file():
        lines = simd_h.read_text(encoding="utf-8", errors="ignore").splitlines()
        for kw in [r"vcvt", r"vabs", r"int8_t", r"e4m3|fp8|float8"]:
            rx = re.compile(kw, re.IGNORECASE)
            hits = [f"L{i}: {l.strip()}" for i, l in enumerate(lines, 1) if rx.search(l)][:25]
            print(f"--- [{kw}] ({len(hits)} hits) ---", flush=True)
            for h in hits:
                print("  " + h, flush=True)

    # Probe TileLang T.gemm codegen for int8 and float8_e4m3fn
    for tag, in_dt, out_dt in [
        ("int8_gemm", "int8", "int32"),
        ("fp8_e4m3_gemm", "float8_e4m3fn", "float32"),
    ]:
        print(f"\n=== TileLang T.gemm codegen probe: {tag} ({in_dt} -> {out_dt}) ===", flush=True)
        try:
            @tilelang.jit(target="ascend", pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False})
            def mk():
                @T.prim_func
                def k(
                    A: T.Tensor((32, 128), in_dt),
                    B: T.Tensor((256, 128), in_dt),
                    C: T.Tensor((32, 256), out_dt),
                ) -> None:
                    with T.Kernel(1) as bx:
                        al1 = T.alloc_l1((32, 128), in_dt)
                        bl1 = T.alloc_l1((256, 128), in_dt)
                        cl0 = T.alloc_l0c((32, 256), out_dt)
                        with T.Cube():
                            T.copy(A, al1)
                            T.copy(B, bl1)
                            T.gemm(al1, bl1, cl0, transpose_B=True, clear_accum=True)
                            T.copy(cl0, C)
                return k

            src = mk().get_kernel_source()
            gemm_lines = [l.strip() for l in src.splitlines() if "gemm" in l.lower() or "mad" in l.lower() or "mmad" in l.lower()][:10]
            print(f"  OK! src_len={len(src)}, gemm_lines={gemm_lines}", flush=True)
        except Exception as e:
            print(f"  FAIL: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
