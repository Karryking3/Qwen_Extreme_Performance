"""Runtime launcher & ACLGraph-safe cache for Phase 7 TGR M=336 Single-Kernel Direct-ELF (v4).

Environment variables:
  VLLM_ASCEND_TGR_N2_ELF=1         Enable Phase 7 single-kernel fused ELF on M=336 decode shapes.
  VLLM_ASCEND_TGR_N2_ELF_DIR=...   Directory for cached/prebuilt .elf & .meta.json files.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
from typing import Any

import torch

from .tgr_m336_single_fused_elf import (
    C_CH,
    D_DIM,
    H_DIM,
    M_TOTAL,
    R_DIM,
    build_tgr_single_fused_elf,
)

_LAUNCHERS: dict[tuple[bool, float], "_TgrElfLauncher"] = {}
_WEIGHT_CACHE: dict[tuple[int, int, int, int, int, int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_WORKSPACES: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_LOGGED_HITS: set[bool] = set()


class _TgrElfLauncher:
    def __init__(self, elf_path: Path) -> None:
        meta_path = elf_path.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.elf_path = elf_path
        self.symbol = str(meta["symbol"])
        self.block_dim = int(meta["progs"])
        self.param_order = list(meta["param_order"])
        self.elf_sha256 = str(meta.get("elf_sha256", ""))
        self._acl = ctypes.CDLL("libascendcl.so")
        self._bin = ctypes.c_void_p()
        self._fn = ctypes.c_void_p()

        load_fn = self._acl.aclrtBinaryLoadFromFile
        load_fn.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        load_fn.restype = ctypes.c_int
        ret = load_fn(str(elf_path).encode("utf-8"), None, ctypes.byref(self._bin))
        if ret != 0:
            raise RuntimeError(f"aclrtBinaryLoadFromFile({elf_path}) failed: {ret}")

        get_fn = self._acl.aclrtBinaryGetFunction
        get_fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        get_fn.restype = ctypes.c_int
        for cand in (
            self.symbol,
            self.symbol + "_kernel",
            self.symbol[:-7] if self.symbol.endswith("_kernel") else "",
        ):
            if cand and get_fn(self._bin, cand.encode("utf-8"), ctypes.byref(self._fn)) == 0:
                self.symbol = cand
                break
        else:
            raise RuntimeError(f"aclrtBinaryGetFunction failed for {self.symbol}")

        self._launch = self._acl.aclrtLaunchKernelWithHostArgs
        self._launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        self._launch.restype = ctypes.c_int
        self._arr_type = ctypes.c_void_p * len(self.param_order)

    def launch(self, arg_map: dict[str, torch.Tensor], stream_ptr: int) -> None:
        arr = self._arr_type(*(ctypes.c_void_p(arg_map[k].data_ptr()) for k in self.param_order))
        ret = self._launch(
            self._fn,
            ctypes.c_uint32(self.block_dim),
            ctypes.c_void_p(stream_ptr),
            None,
            ctypes.byref(arr),
            ctypes.sizeof(arr),
            None,
            0,
        )
        if ret != 0:
            raise RuntimeError(f"aclrtLaunchKernelWithHostArgs({self.symbol}) failed: {ret}")


def _get_elf_dir() -> Path:
    d = os.environ.get("VLLM_ASCEND_TGR_N2_ELF_DIR", "/tmp/tgr_m336_n2_elf_cache")
    return Path(d)


def _get_launcher(has_prev: bool, eps: float) -> _TgrElfLauncher:
    key = (bool(has_prev), float(eps))
    launcher = _LAUNCHERS.get(key)
    if launcher is not None:
        return launcher

    elf_dir = _get_elf_dir()
    tag = f"tgr_m336_single_p{int(has_prev)}_g1_gt1_m7"
    elf_path = elf_dir / f"{tag}.elf"
    meta_path = elf_path.with_suffix(".meta.json")
    need_build = True
    if elf_path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if abs(float(meta.get("eps", -1.0)) - float(eps)) <= 1e-12:
                need_build = False
        except Exception:
            need_build = True
    if need_build:
        elf_path = build_tgr_single_fused_elf(
            elf_dir,
            has_prev=has_prev,
            has_gamma=True,
            has_gate=True,
            eps=eps,
            stage_mask=7,
        )
    launcher = _TgrElfLauncher(elf_path)
    _LAUNCHERS[key] = launcher
    return launcher


def _get_cached_weights(
    w_down: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    gamma: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (
        id(w_down),
        int(w_down.data_ptr()),
        id(w_gate),
        int(w_gate.data_ptr()),
        id(w_up),
        int(w_up.data_ptr()),
        id(gamma),
        int(gamma.data_ptr()),
    )
    cached = _WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached

    w_down_c = w_down if w_down.is_contiguous() else w_down.contiguous()
    w_gate_pad32 = torch.zeros((32, D_DIM), device=w_gate.device, dtype=torch.bfloat16)
    w_gate_pad32[:C_CH].copy_(w_gate)
    w_up_3d = (w_up if w_up.is_contiguous() else w_up.contiguous()).view(C_CH, H_DIM, R_DIM)
    gamma_f32 = (
        gamma.contiguous()
        if (gamma.dtype == torch.float32 and gamma.is_contiguous())
        else gamma.float().contiguous()
    ).view(C_CH, H_DIM)
    cached = (w_down_c, w_gate_pad32, w_up_3d, gamma_f32)
    _WEIGHT_CACHE[key] = cached
    return cached


def _get_workspaces(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_idx = 0 if device.index is None else int(device.index)
    ws = _WORKSPACES.get(dev_idx)
    if ws is not None:
        return ws
    xn_ws = torch.empty((M_TOTAL, D_DIM), device=device, dtype=torch.bfloat16)
    act_ws = torch.empty((M_TOTAL, R_DIM), device=device, dtype=torch.bfloat16)
    dummy_pblk = torch.empty((M_TOTAL, H_DIM), device=device, dtype=torch.bfloat16)
    dummy_pinj = torch.empty((M_TOTAL, C_CH), device=device, dtype=torch.bfloat16)
    ws = (xn_ws, act_ws, dummy_pblk, dummy_pinj)
    _WORKSPACES[dev_idx] = ws
    return ws


def try_tgr_m336_n2_elf(
    hidden_states: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor | None,
    gamma: torch.Tensor | None,
    *,
    channels: int,
    lowrank: int,
    eps: float,
    prev_block_output: torch.Tensor | None = None,
    prev_injection: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Try launching Phase 7 TGR M=336 single-kernel fused Direct-ELF.

    Returns (hidden_states, mixed, injection) on hit, or None to fall back cleanly.
    When prev_block_output is provided, hidden_states is updated in-place matching W1-B contract.
    """
    if (
        channels != C_CH
        or lowrank != R_DIM
        or hidden_states.ndim != 2
        or hidden_states.shape != (M_TOTAL, D_DIM)
        or not hidden_states.is_contiguous()
        or hidden_states.dtype != torch.bfloat16
        or gamma is None
        or gamma.ndim != 1
        or gamma.numel() != D_DIM
        or w_gate is None
        or w_down.shape != (R_DIM, D_DIM)
        or w_up.shape != (D_DIM, R_DIM)
        or w_gate.shape != (C_CH, D_DIM)
        or w_down.dtype != torch.bfloat16
        or w_up.dtype != torch.bfloat16
        or w_gate.dtype != torch.bfloat16
    ):
        return None

    has_prev = prev_block_output is not None
    if has_prev:
        if (
            prev_injection is None
            or prev_block_output.dtype != torch.bfloat16
            or prev_block_output.shape[0] != M_TOTAL
            or prev_block_output.numel() != M_TOTAL * H_DIM
            or prev_injection.shape[0] != M_TOTAL
            or prev_injection.numel() != M_TOTAL * C_CH
        ):
            return None

    device = hidden_states.device
    launcher = _get_launcher(has_prev=has_prev, eps=float(eps))
    w_down_c, w_gate_pad32, w_up_3d, gamma_f32 = _get_cached_weights(w_down, w_gate, w_up, gamma)
    xn_ws, act_ws, dummy_pblk, dummy_pinj = _get_workspaces(device)

    if has_prev:
        p_blk = (
            prev_block_output
            if prev_block_output.is_contiguous()
            else prev_block_output.contiguous()
        ).view(M_TOTAL, H_DIM)
        p_inj = (
            prev_injection
            if (prev_injection.dtype == torch.bfloat16 and prev_injection.is_contiguous())
            else prev_injection.to(dtype=torch.bfloat16).contiguous()
        ).view(M_TOTAL, C_CH)
    else:
        p_blk = dummy_pblk
        p_inj = dummy_pinj

    mixed = torch.empty((M_TOTAL, H_DIM), device=device, dtype=torch.bfloat16)
    injection = torch.empty((M_TOTAL, C_CH), device=device, dtype=torch.bfloat16)

    arg_map = {
        "X": hidden_states.view(M_TOTAL, C_CH, H_DIM),
        "Gamma": gamma_f32,
        "PrevBlk": p_blk,
        "PrevInj": p_inj,
        "WDown": w_down_c,
        "WGate": w_gate_pad32,
        "WUp": w_up_3d,
        "XnWs": xn_ws,
        "ActWs": act_ws,
        "Mixed": mixed,
        "Inject": injection,
    }
    stream_ptr = int(torch.npu.current_stream().npu_stream)
    launcher.launch(arg_map, stream_ptr)

    if has_prev not in _LOGGED_HITS:
        _LOGGED_HITS.add(has_prev)
        print(
            f"[TGR-P7-ELF] HIT has_prev={has_prev} M={M_TOTAL} elf={launcher.elf_path.name} "
            f"sha={launcher.elf_sha256[:16]}",
            flush=True,
        )

    return hidden_states, mixed, injection
