#!/usr/bin/env python3
"""Gate 1 bit-exact accuracy & NPUGraph P50 benchmark: Stage 2 Pure-56-AIV Direct-ELF v6 vs Triton sort."""

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import sys
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

THIS_DIR = Path(__file__).resolve().parent
for cand in [
    THIS_DIR,
    THIS_DIR.parent / "phase3_route_a_block4_elf",
    Path("/tmp/phase3_route_a_block4_elf"),
]:
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from route_a_runtime import (
    DirectElfLauncher,
    MAX_LOGICAL_BLKS,
    MAX_NG,
    MAX_U,
    MAXTILES,
    MAXTOK,
    NBH,
    _STAGE2_DEFAULT_ORDER,
    _build_block4_decode_meta_sort_kernel,
    _get_stage2_params_ptr,
)
from stage2_decode_block4 import make_stage2_kernel


def _build_stage2_elf(out_dir: Path, progs: int = 56) -> Path:
    import tilelang
    from tilelang.contrib.bisheng import compile_ascend

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"stage2_decode_block4_p{progs}_mt{MAXTILES}_v6"
    cpp_path = out_dir / f"{stem}.cpp"
    elf_path = out_dir / f"{stem}.elf"
    meta_path = elf_path.with_suffix(".meta.json")

    tl_root = Path(tilelang.__file__).resolve().parent
    tl_inc = str(tl_root / "src") if (tl_root / "src").is_dir() else str(tl_root.parent / "src")
    cann_inc = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest") + "/include"

    t0 = time.time()
    src = make_stage2_kernel(NG=MAX_NG, MAXTILES=MAXTILES, NBH=NBH, MAXTOK=MAXTOK, PROGS=progs)().get_kernel_source()
    cpp_path.write_text(src, encoding="utf-8")
    m = re.search(r"__global__\s+(?:__aicore__|__mix__\([^)]*\))\s+void\s+(\w+)\s*\(([^)]*)\)", src)
    assert m is not None, "Failed to parse kernel signature"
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
    print(f"[S2-ELF] {elf_path} ({elf_path.stat().st_size} B, sha256={sha[:16]}) in {time.time()-t0:.2f}s", flush=True)
    return elf_path


def _bench_graph_us(fn, warmup: int = 10, iters: int = 80, inner: int = 20) -> float:
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        for _ in range(inner):
            fn()
    torch.npu.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.npu.synchronize()
    times = []
    for _ in range(iters):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.npu.synchronize()
        times.append(s.elapsed_time(e) * 1000.0 / inner)
    return statistics.median(times)


def _expand_pieces(pieces_cpu: torch.Tensor, pcnt_cpu: torch.Tensor, hdr_cpu: torch.Tensor, num_reqs: int) -> list[list[int]]:
    """Expand RLE pieces into flat list of (pg<<5 | blk_in_page) per request for exact comparison."""
    out = []
    for g in range(num_reqs):
        nt = int(hdr_cpu[g, 0].item())
        seq = []
        for t in range(nt):
            for half in range(2):
                cnt = int(pcnt_cpu[g, half, t].item())
                for p in range(cnt):
                    dsc = int(pieces_cpu[g, half, t, p].item())
                    lo32 = dsc & 0xFFFFFFFF
                    nblk = ((dsc >> 48) & 0xFFFF) + 1
                    for k in range(nblk):
                        seq.append(lo32 + k)
        out.append(seq)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--batch", type=int, default=112)
    ap.add_argument("--ql", type=int, default=3)
    ap.add_argument("--k-blk", type=int, default=512)
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--elf-dir", type=str, default="/tmp/stage2_v6_gate1")
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    B, QL, K_BLK, SEQ_LEN = args.batch, args.ql, args.k_blk, args.seq_len
    TQ = B * QL
    MAX_BT_COLS = 160

    elf_path = _build_stage2_elf(Path(args.elf_dir), progs=56)
    launcher = DirectElfLauncher(elf_path, block_dim=56)

    gen = torch.Generator(device=device)
    gen.manual_seed(2026)

    # Realistic 16K decode indices with ~60% overlap across 3 MTP queries (typical U ~ 650-850 blocks)
    n_log = SEQ_LEN // 4
    base_idx = torch.randint(0, n_log - 4, (B, K_BLK), device=device, dtype=torch.int32, generator=gen)
    compact = torch.full((TQ, K_BLK + 3), -1, device=device, dtype=torch.int32)
    for g_i in range(B):
        for qi in range(QL):
            row = g_i * QL + qi
            if qi == 0:
                compact[row, :K_BLK] = base_idx[g_i]
            else:
                keep = torch.rand((K_BLK,), device=device, generator=gen) < 0.7
                alt = torch.randint(0, n_log - 4, (K_BLK,), device=device, dtype=torch.int32, generator=gen)
                compact[row, :K_BLK] = torch.where(keep, base_idx[g_i], alt)
            compact[row, K_BLK] = SEQ_LEN - QL + qi

    seq_lens = torch.full((B,), SEQ_LEN, device=device, dtype=torch.int32)
    cu_q = torch.arange(0, TQ + 1, QL, device=device, dtype=torch.int64)
    lpos = torch.empty((TQ,), device=device, dtype=torch.int32)
    for g_i in range(B):
        for qi in range(QL):
            lpos[g_i * QL + qi] = SEQ_LEN - QL + qi
    bt = torch.randint(1, 4000, (B, MAX_BT_COLS), device=device, dtype=torch.int32, generator=gen)
    q_scale = torch.randint(0, 256, (TQ, 16, 8), device=device, dtype=torch.uint8, generator=gen)

    def _alloc_out():
        return {
            "tmp_b": torch.zeros((MAX_NG, 2056), device=device, dtype=torch.int32),
            "tmp_q": torch.zeros((MAX_NG, 2056), device=device, dtype=torch.int32),
            "uidx": torch.zeros((MAX_NG, MAX_U), device=device, dtype=torch.int32),
            "qmask": torch.zeros((MAX_NG, MAX_U), device=device, dtype=torch.int32),
            "pieces": torch.zeros((MAX_NG, 2, MAXTILES, NBH), device=device, dtype=torch.int64),
            "pcnt": torch.zeros((MAX_NG, 2, MAXTILES), device=device, dtype=torch.int32),
            "mask": torch.zeros((MAX_NG, 4, MAXTOK), device=device, dtype=torch.uint16),
            "hdr": torch.zeros((MAX_NG, 8), device=device, dtype=torch.int32),
            "qsg": torch.zeros((MAX_NG, 2, 32, 8), device=device, dtype=torch.uint8),
        }

    ws_tri = _alloc_out()
    ws_elf = _alloc_out()
    params_ptr = _get_stage2_params_ptr(
        device, B, K_BLK, int(compact.stride(0)), int(bt.stride(0)), 1, int(q_scale.stride(0))
    )

    def _run_triton(ws):
        _build_block4_decode_meta_sort_kernel[(MAX_NG,)](
            compact, compact.stride(0), lpos, seq_lens, cu_q, bt, bt.stride(0),
            q_scale, q_scale.stride(0),
            ws["tmp_b"], ws["tmp_q"], ws["uidx"], ws["qmask"],
            ws["pieces"], ws["pcnt"], ws["mask"], ws["hdr"], ws["qsg"],
            B, K_BLK=K_BLK, HAS_CU_Q=True, MAX_BT_COLS=MAX_BT_COLS,
            C_MAX_NG=MAX_NG, C_MAX_LOGICAL_BLKS=MAX_LOGICAL_BLKS,
            C_MAX_U=MAX_U, C_MAXTILES=MAXTILES, C_NBH=NBH, C_MAXTOK=MAXTOK,
        )

    def _run_elf(ws):
        launcher.launch_named(
            {
                "PARAMS": params_ptr,
                "COMPACT": compact,
                "LPOS": lpos,
                "SEQ_LENS": seq_lens,
                "CU_Q": cu_q,
                "BT": bt,
                "Q_SCALE": q_scale,
                "PIECES": ws["pieces"],
                "PIECE_CNT": ws["pcnt"],
                "MASK": ws["mask"],
                "HDR": ws["hdr"],
                "QSG": ws["qsg"],
            },
            _STAGE2_DEFAULT_ORDER,
        )

    _run_triton(ws_tri)
    _run_elf(ws_elf)
    torch.npu.synchronize()

    print("=== Gate 1 Bit-Exact Accuracy (Stage 2 v6 ELF vs Triton sort) ===", flush=True)
    hdr_tri = ws_tri["hdr"][:B, :3].cpu()
    hdr_elf = ws_elf["hdr"][:B, :3].cpu()
    hdr_eq = bool(torch.equal(hdr_tri, hdr_elf))
    qsg_eq = bool(torch.equal(ws_tri["qsg"][:B].cpu(), ws_elf["qsg"][:B].cpu()))
    mask_mismatches = 0
    mask_total = 0
    m_tri = ws_tri["mask"][:B].cpu()
    m_elf = ws_elf["mask"][:B].cpu()
    for g_i in range(B):
        nt = int(hdr_tri[g_i, 0].item())
        tok_n = nt * 128
        mask_total += QL * tok_n
        mask_mismatches += int((m_tri[g_i, :QL, :tok_n] != m_elf[g_i, :QL, :tok_n]).sum().item())
    exp_tri = _expand_pieces(ws_tri["pieces"].cpu(), ws_tri["pcnt"].cpu(), ws_tri["hdr"].cpu(), B)
    exp_elf = _expand_pieces(ws_elf["pieces"].cpu(), ws_elf["pcnt"].cpu(), ws_elf["hdr"].cpu(), B)
    pieces_eq = (exp_tri == exp_elf)
    avg_u = sum(len(x) for x in exp_tri) / B
    avg_pc_tri = float(ws_tri["pcnt"][:B].cpu().sum().item()) / B
    avg_pc_elf = float(ws_elf["pcnt"][:B].cpu().sum().item()) / B
    print(f"  [ACC] hdr[:3]_exact={hdr_eq}  qsg_exact={qsg_eq}  mask_mismatch={mask_mismatches}/{mask_total}  pieces_rle_exact={pieces_eq}", flush=True)
    print(f"  [STAT] avg_U={avg_u:.1f}  avg_pieces_tri={avg_pc_tri:.1f}  avg_pieces_elf_rle={avg_pc_elf:.1f}", flush=True)
    assert hdr_eq and qsg_eq and mask_mismatches == 0 and pieces_eq, "Stage 2 v6 ELF accuracy mismatch!"

    us_tri = _bench_graph_us(lambda: _run_triton(ws_tri))
    us_elf = _bench_graph_us(lambda: _run_elf(ws_elf))
    delta = us_elf - us_tri
    print(
        f"[PERF Stage2 B={B} QL={QL} SEQ={SEQ_LEN}] Triton_sort={us_tri:.2f} us  |  v6_ELF={us_elf:.2f} us  "
        f"(delta={delta:+.2f} us/layer, 12L={delta*12/1000:+.3f} ms/step)",
        flush=True,
    )


if __name__ == "__main__":
    main()
