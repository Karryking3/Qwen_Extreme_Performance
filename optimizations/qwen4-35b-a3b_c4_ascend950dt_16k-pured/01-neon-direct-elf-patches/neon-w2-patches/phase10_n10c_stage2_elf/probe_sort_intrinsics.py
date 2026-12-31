#!/usr/bin/env python3
"""Read-only probe for Ascend PIPE_V hardware sort intrinsics in tilelang simd_inst.h and CANN headers."""

import glob
import os
import re
from pathlib import Path


def _grep_file(path: Path, pat: str, max_hits: int = 40) -> list[str]:
    hits = []
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return hits
    rx = re.compile(pat, re.IGNORECASE)
    for i, line in enumerate(lines, 1):
        if rx.search(line):
            hits.append(f"{path}:{i}: {line.strip()}")
            if len(hits) >= max_hits:
                break
    return hits


def main() -> None:
    import tilelang

    tl_root = Path(tilelang.__file__).resolve().parent
    tl_src = tl_root / "src" if (tl_root / "src").is_dir() else tl_root.parent / "src"
    simd_h = tl_src / "tl_templates" / "ascend" / "simd_inst.h"
    print(f"=== simd_inst.h: {simd_h} (exists={simd_h.is_file()}) ===", flush=True)
    if simd_h.is_file():
        for kw in [r"sort", r"dintlv|intlv", r"vmin\b", r"vcmp"]:
            hits = _grep_file(simd_h, kw, max_hits=25)
            print(f"--- simd_inst.h [{kw}] ({len(hits)} hits) ---", flush=True)
            for h in hits:
                print("  " + h, flush=True)

    cann_inc = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")) / "include"
    print(f"\n=== CANN include sort headers under {cann_inc} ===", flush=True)
    for p in sorted(cann_inc.rglob("*sort*")):
        if p.is_file() and p.suffix in {".h", ".hpp"}:
            print(f"  {p}", flush=True)

    # Check Triton cache for already-compiled _build_block4_decode_meta_sort_kernel C++
    print("\n=== Triton cache sort kernel C++ snippet ===", flush=True)
    for root in ["/root/.triton/cache", "/tmp"]:
        for p in glob.glob(f"{root}/**/*meta_sort*.cpp", recursive=True)[:3]:
            hits = _grep_file(Path(p), r"Sort|sort|MrgSort|vbitsort|vmrgsort", max_hits=20)
            if hits:
                print(f"--- {p} ---", flush=True)
                for h in hits:
                    print("  " + h, flush=True)


if __name__ == "__main__":
    main()
