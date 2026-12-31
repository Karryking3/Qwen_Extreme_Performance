#!/usr/bin/env python3
"""Pure-CPU probe for Ascend 950DT native hardware fp8_e4_t vcvt & vsts_pack signatures."""

import os
import re
from pathlib import Path


def main() -> None:
    import tilelang
    from tilelang.contrib.bisheng import compile_ascend

    tl_root = Path(tilelang.__file__).resolve().parent
    tl_src = tl_root / "src" if (tl_root / "src").is_dir() else tl_root.parent / "src"
    simd_h = tl_src / "tl_templates" / "ascend" / "simd_inst.h"
    cann_inc = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")) / "include"

    lines = simd_h.read_text(encoding="utf-8", errors="ignore").splitlines()
    print("=== simd_inst.h vsts_pack / vlds_ / fp8_e4_t ===", flush=True)
    for kw in [r"vsts_pack", r"fp8_e4_t|f8e4m3", r"vlds_norm"]:
        rx = re.compile(kw, re.IGNORECASE)
        hits = [f"L{i}: {l.strip()}" for i, l in enumerate(lines, 1) if rx.search(l)][:20]
        print(f"--- [{kw}] ({len(hits)} hits) ---", flush=True)
        for h in hits:
            print("  " + h, flush=True)

    # Search CANN headers for ::vcvt overloads involving vector_f8e4m3
    print("\n=== CANN vector_f8e4m3 vcvt overloads ===", flush=True)
    found = 0
    for p in sorted(cann_inc.rglob("*.h")):
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if "vector_f8e4m3" not in txt or "vcvt" not in txt:
            continue
        for i, l in enumerate(txt.splitlines(), 1):
            if "vcvt" in l and ("f8e4m3" in l or "fp8" in l):
                print(f"  {p.name}:{i}: {l.strip()}", flush=True)
                found += 1
                if found >= 30:
                    break
        if found >= 30:
            break

    # Test-compile native fp8_e4_t <-> bfloat16_t <-> float in 1 tiny kernel (pure CPU!)
    test_cpp = r'''
#include <tl_templates/ascend/simd_inst.h>
extern "C" __global__ __vector__ void probe_fp8_hw(__gm__ uint8_t* src, __gm__ uint8_t* dst) {
  __ubuf__ fp8_e4_t* ub_fp8 = (__ubuf__ fp8_e4_t*)0;
  __ubuf__ bfloat16_t* ub_bf = (__ubuf__ bfloat16_t*)4096;
  vector_bool m16 = asc_create_mask_b16(PAT_ALL);
  vector_bool m8 = asc_create_mask_b8(PAT_ALL);
  auto v_bf = simd_inst::vlds_norm<bfloat16_t>(ub_bf, 0);
  auto v_fp8_out = simd_inst::vcvt<fp8_e4_t>(v_bf, m16, ROUND_R, PART_EVEN, MODE_ZEROING);
  simd_inst::vsts_pack_b16(v_fp8_out, ub_fp8, 0, m16);
  auto v_fp8_in = simd_inst::vlds_norm<fp8_e4_t>(ub_fp8, 0);
  auto v_bf_ev = simd_inst::vcvt<bfloat16_t>(v_fp8_in, m8, PART_EVEN, MODE_ZEROING);
  auto v_bf_od = simd_inst::vcvt<bfloat16_t>(v_fp8_in, m8, PART_ODD, MODE_ZEROING);
  simd_inst::vsts_norm(v_bf_ev, ub_bf, 0, m16);
  simd_inst::vsts_norm(v_bf_od, ub_bf + 128, 0, m16);
}
'''
    print("\n=== Pure-CPU compile_ascend test: bf16 <-> fp8_e4_t ===", flush=True)
    try:
        compile_ascend(test_cpp, target_format="aibin", options=[f"-I{tl_src}", f"-I{cann_inc}"])
        print("  SUCCESS! bf16 <-> fp8_e4_t + vsts_pack_b16 compiled cleanly!", flush=True)
    except Exception as e:
        print(f"  COMPILE MSG:\n{str(e)[:1200]}", flush=True)


if __name__ == "__main__":
    main()
