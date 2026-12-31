#!/usr/bin/env python3
"""Compile Phase 3 Route A Direct-ELF kernels (Stage 2 & Stage 3) on Ascend 950DT.

Produces:
  - stage2_decode_block4_p28_mt48.{cpp,elf,meta.json}  (pure-AIV Stage 2 metadata + nblk coalescing)
  - full16_decode_block4_p28_mt48.{cpp,elf,meta.json}  (mixed AIC/AIV Stage 3 attention)
Each .meta.json records exact ELF symbol, param_order parsed from generated C++, progs, and sha256.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from c4_decode_block4_mxfp4 import compute_resource_budget, make_kernel_decode_block4
from stage2_decode_block4 import make_kernel_stage2_decode


def _find_tl_and_cann_inc(cann_override: str | None) -> tuple[str, str]:
    import tilelang

    tl_root = Path(tilelang.__file__).resolve().parent
    tl_inc = str(tl_root / "src")
    if not os.path.isdir(tl_inc):
        tl_inc = str(tl_root.parent / "src")
    if cann_override and os.path.isdir(cann_override):
        return tl_inc, cann_override
    for cand in (
        os.environ.get("ASCEND_HOME_PATH", "") + "/include",
        os.environ.get("ASCEND_TOOLKIT_HOME", "") + "/include",
        "/usr/local/Ascend/ascend-toolkit/latest/include",
        "/usr/local/Ascend/cann/include",
    ):
        if cand and os.path.isdir(cand):
            return tl_inc, cand
    raise RuntimeError("Cannot find CANN include directory; pass --cann-inc")


def _parse_sig_and_params(cpp_src: str, kern_prefix: str) -> tuple[str, list[str]]:
    m = re.search(rf'extern "C"[^{{]+({re.escape(kern_prefix)}\w*)\s*\(([^)]*)\)', cpp_src)
    if not m:
        return f"{kern_prefix}_kernel", []
    sym = m.group(1)
    raw_params = m.group(2)
    params = []
    for part in raw_params.split(","):
        toks = part.strip().split()
        if toks:
            params.append(toks[-1].lstrip("*&"))
    return sym, params


def _compile_one(
    kern_fn,
    *,
    stem: str,
    kern_prefix: str,
    out_dir: Path,
    progs: int,
    maxtiles: int,
    fp4_type: str | None,
    tl_inc: str,
    cann_inc: str,
) -> Path:
    from tilelang.contrib.bisheng import compile_ascend

    t0 = time.time()
    src = kern_fn().get_kernel_source()
    if fp4_type and fp4_type != "float4_e2m1x2_t":
        src = f"#define TL_FP4_T {fp4_type}\n" + src
    cpp_path = out_dir / f"{stem}.cpp"
    cpp_path.write_text(src, encoding="utf-8")
    sym, param_order = _parse_sig_and_params(src, kern_prefix)
    print(f"[EXPORT] {cpp_path} ({len(src)} B) in {time.time() - t0:.2f}s", flush=True)
    print(f"[SIG]    sym={sym} params({len(param_order)})={param_order}", flush=True)

    t1 = time.time()
    out_bin = compile_ascend(
        src,
        target_format="aibin",
        options=[f"-I{tl_inc}", f"-I{cann_inc}"],
    )
    elf_path = out_dir / f"{stem}.elf"
    if isinstance(out_bin, (bytes, bytearray)):
        elf_path.write_bytes(out_bin)
    elif isinstance(out_bin, str) and os.path.isfile(out_bin):
        shutil.copy2(out_bin, elf_path)
    else:
        raise RuntimeError(f"Unexpected compile_ascend return: {type(out_bin)}")

    elf_sha = hashlib.sha256(elf_path.read_bytes()).hexdigest()
    meta = dict(
        elf=str(elf_path),
        cpp=str(cpp_path),
        symbol=sym,
        param_order=param_order,
        progs=progs,
        maxtiles=maxtiles,
        sha256=elf_sha,
    )
    meta_path = out_dir / f"{stem}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[ELF]    {elf_path} ({elf_path.stat().st_size} B, sym={sym}, sha256={elf_sha[:16]}) in {time.time() - t1:.2f}s",
        flush=True,
    )
    return elf_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(SCRIPT_DIR / "build"))
    ap.add_argument("--progs", type=int, default=28)
    ap.add_argument("--ng", type=int, default=128)
    ap.add_argument("--tq", type=int, default=512)
    ap.add_argument("--maxtiles", type=int, default=48)
    ap.add_argument("--pages", type=int, default=131072)
    ap.add_argument("--fp4-type", default="float4_e2m1x2_t")
    ap.add_argument("--cann-inc", default=None)
    ap.add_argument("--stage2-only", action="store_true")
    ap.add_argument("--stage3-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tl_inc, cann_inc = _find_tl_and_cann_inc(args.cann_inc)
    print(f"[INC]    tl_inc={tl_inc}, cann_inc={cann_inc}", flush=True)

    if not args.stage3_only:
        s2_progs = args.progs * 2
        _compile_one(
            make_kernel_stage2_decode(PROGS=s2_progs, NG=args.ng, MAXTILES=args.maxtiles),
            stem=f"stage2_decode_block4_p{args.progs}_mt{args.maxtiles}",
            kern_prefix="kern_stage2_decode_block4",
            out_dir=out_dir,
            progs=s2_progs,
            maxtiles=args.maxtiles,
            fp4_type=None,
            tl_inc=tl_inc,
            cann_inc=cann_inc,
        )

    if not args.stage2_only:
        budget = compute_resource_budget(dict(MAXTILES=args.maxtiles, PROGS=args.progs, NG=args.ng, Tq=args.tq))
        print(
            f"[BUDGET] L1={budget['l1_bytes']}/{budget['l1_limit']} B "
            f"({budget['l1_bytes'] / budget['l1_limit'] * 100:.1f}%), "
            f"UB={budget['ub_bytes']}/{budget['ub_limit']} B "
            f"({budget['ub_bytes'] / budget['ub_limit'] * 100:.1f}%)",
            flush=True,
        )
        _compile_one(
            make_kernel_decode_block4(
                Tq=args.tq, PROGS=args.progs, MAXTILES=args.maxtiles, NG=args.ng, PAGES=args.pages
            ),
            stem=f"full16_decode_block4_p{args.progs}_mt{args.maxtiles}",
            kern_prefix="kern_c4_decode_block4",
            out_dir=out_dir,
            progs=args.progs,
            maxtiles=args.maxtiles,
            fp4_type=args.fp4_type,
            tl_inc=tl_inc,
            cann_inc=cann_inc,
        )


if __name__ == "__main__":
    main()
