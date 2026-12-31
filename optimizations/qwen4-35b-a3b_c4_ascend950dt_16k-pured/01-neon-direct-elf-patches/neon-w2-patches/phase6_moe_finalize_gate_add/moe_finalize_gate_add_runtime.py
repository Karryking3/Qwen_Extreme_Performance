"""ACLGraph-safe Direct-ELF runtime for Phase 6 Path C (MoeFinalizeRoutingV2 + shared_expert_gate_add)."""

import ctypes
import json
import os
from pathlib import Path
from typing import Any

import torch

H_DIM = 2048
TOP_K = 8

_ACL_LIB: ctypes.CDLL | None = None
_LAUNCHER_CACHE: dict[tuple[int, str], "MoeFinalizeElfLauncher"] = {}
_PARAMS_PTR_CACHE: dict[tuple[int, int, int, int, int, int, int], int] = {}
_LOGGED_HIT: set[tuple[int, int]] = set()
_LOGGED_SKIP: set[str] = set()
_DEFAULT_ELF_PATH = os.environ.get(
    "VLLM_ASCEND_MOE_FINALIZE_GATE_ADD_ELF_PATH",
    "/tmp/moe_finalize_gate_add_elf/moe_finalize_gate_add_p56_h2048_k8.elf",
)


def _log_skip(reason: str) -> None:
    if reason not in _LOGGED_SKIP:
        _LOGGED_SKIP.add(reason)
        print(f"[MOE_FIN_GATE_ADD_ELF] SKIP {reason}", flush=True)


def _get_acl() -> ctypes.CDLL:
    global _ACL_LIB
    if _ACL_LIB is None:
        lib = ctypes.CDLL("libascendcl.so")
        lib.aclrtMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int]
        lib.aclrtMalloc.restype = ctypes.c_int
        lib.aclrtMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        lib.aclrtMemcpy.restype = ctypes.c_int
        _ACL_LIB = lib
    return _ACL_LIB


def _get_static_params_ptr(
    dev_idx: int,
    m: int,
    perm_st: int,
    shared_st: int,
    gate_st: int,
    out_st: int,
    total_perm: int,
) -> int:
    key = (dev_idx, m, perm_st, shared_st, gate_st, out_st, total_perm)
    ptr = _PARAMS_PTR_CACHE.get(key)
    if ptr is not None:
        return ptr
    acl = _get_acl()
    arr = (ctypes.c_int64 * 6)(m, perm_st, shared_st, gate_st, out_st, total_perm)
    nbytes = ctypes.sizeof(arr)
    dev_ptr = ctypes.c_void_p()
    ret = acl.aclrtMalloc(ctypes.byref(dev_ptr), nbytes, 0)
    if ret != 0:
        raise RuntimeError(f"aclrtMalloc(moe params) failed: {ret}")
    ret = acl.aclrtMemcpy(dev_ptr, nbytes, ctypes.byref(arr), nbytes, 1)
    if ret != 0:
        raise RuntimeError(f"aclrtMemcpy(moe params H2D) failed: {ret}")
    ptr = int(dev_ptr.value)
    _PARAMS_PTR_CACHE[key] = ptr
    return ptr


class MoeFinalizeElfLauncher:
    def __init__(self, elf_path: str | Path) -> None:
        elf_path = Path(elf_path)
        meta = json.loads(elf_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        self.symbol = meta["symbol"]
        self.block_dim = int(meta["progs"])
        self.param_order = list(meta["param_order"])
        self.max_m = int(meta.get("max_m", 1024))
        self._acl = _get_acl()
        self._bin_handle = ctypes.c_void_p()
        self._func_handle = ctypes.c_void_p()

        load_fn = self._acl.aclrtBinaryLoadFromFile
        load_fn.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        load_fn.restype = ctypes.c_int
        ret = load_fn(str(elf_path).encode("utf-8"), None, ctypes.byref(self._bin_handle))
        if ret != 0:
            raise RuntimeError(f"aclrtBinaryLoadFromFile({elf_path}) failed: {ret}")

        get_fn = self._acl.aclrtBinaryGetFunction
        get_fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        get_fn.restype = ctypes.c_int
        cands = [self.symbol, self.symbol + "_kernel", self.symbol[:-7] if self.symbol.endswith("_kernel") else ""]
        matched = None
        for c in cands:
            if c and get_fn(self._bin_handle, c.encode("utf-8"), ctypes.byref(self._func_handle)) == 0:
                matched = c
                break
        if matched is None:
            raise RuntimeError(f"aclrtBinaryGetFunction failed for {cands}")
        self.symbol = matched

        self._launch = self._acl.aclrtLaunchKernelWithHostArgs
        self._launch.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ]
        self._launch.restype = ctypes.c_int

    def launch(self, arg_map: dict[str, torch.Tensor | int], stream_ptr: int) -> None:
        arr = (ctypes.c_void_p * len(self.param_order))(
            *(
                ctypes.c_void_p(arg_map[k].data_ptr() if isinstance(arg_map[k], torch.Tensor) else int(arg_map[k]))
                for k in self.param_order
            )
        )
        ret = self._launch(
            self._func_handle,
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


def get_moe_finalize_launcher(device: torch.device, elf_path: str | None = None) -> MoeFinalizeElfLauncher | None:
    path = elf_path or os.environ.get("VLLM_ASCEND_MOE_FINALIZE_GATE_ADD_ELF_PATH", _DEFAULT_ELF_PATH)
    if not path or not os.path.isfile(path):
        _log_skip(f"elf_missing path={path}")
        return None
    key = (device.index if device.index is not None else 0, path)
    launcher = _LAUNCHER_CACHE.get(key)
    if launcher is None:
        launcher = MoeFinalizeElfLauncher(path)
        _LAUNCHER_CACHE[key] = launcher
    return launcher


def try_run_moe_finalize_gate_add_elf(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor,
    shared: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor | None = None,
    elf_path: str | None = None,
) -> torch.Tensor | None:
    """Fast-path 56-AIV Direct-ELF fusing MoeFinalizeRoutingV2 + shared_expert_gate_add."""
    if os.environ.get("VLLM_ASCEND_MOE_FINALIZE_GATE_ADD_ELF", "0") != "1" and elf_path is None:
        return None
    if shared.ndim != 2 or permuted_tokens.ndim != 2:
        _log_skip(f"ndim shared={shared.shape} perm={permuted_tokens.shape}")
        return None
    m, h = shared.shape
    if m <= 0 or h != H_DIM:
        _log_skip(f"shape m={m} h={h}")
        return None
    if shared.dtype != torch.bfloat16 or permuted_tokens.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16:
        _log_skip(f"dtype shared={shared.dtype} perm={permuted_tokens.dtype} gate={gate.dtype}")
        return None
    if shared.stride(1) != 1 or permuted_tokens.stride(1) != 1 or shared.stride(0) % 16 != 0 or permuted_tokens.stride(0) % 16 != 0:
        _log_skip(f"stride shared={shared.stride()} perm={permuted_tokens.stride()}")
        return None
    if probs.shape != (m, TOP_K) or not probs.is_contiguous():
        _log_skip(f"probs shape={probs.shape} contig={probs.is_contiguous()}")
        return None
    if sorted_indices.numel() != m * TOP_K or sorted_indices.dtype != torch.int32 or not sorted_indices.is_contiguous():
        _log_skip(f"idx numel={sorted_indices.numel()} dtype={sorted_indices.dtype} contig={sorted_indices.is_contiguous()}")
        return None
    if gate.shape[0] != m or (gate.ndim == 2 and gate.shape[1] != 1) or gate.ndim not in (1, 2):
        _log_skip(f"gate shape={gate.shape}")
        return None

    device = shared.device
    launcher = get_moe_finalize_launcher(device, elf_path=elf_path)
    if launcher is None or m > launcher.max_m:
        return None

    probs_bf16 = probs if probs.dtype == torch.bfloat16 else probs.to(torch.bfloat16).contiguous()
    out_t = torch.empty((m, h), device=device, dtype=torch.bfloat16) if out is None else out
    if out_t.shape != (m, h) or out_t.dtype != torch.bfloat16 or out_t.stride(1) != 1 or out_t.stride(0) != h:
        _log_skip(f"out layout shape={out_t.shape} dtype={out_t.dtype} stride={out_t.stride()}")
        return None

    dev_idx = device.index if device.index is not None else 0
    gate_st = int(gate.stride(0))
    params_ptr = _get_static_params_ptr(
        dev_idx,
        m,
        int(permuted_tokens.stride(0)),
        int(shared.stride(0)),
        gate_st,
        int(out_t.stride(0)),
        int(permuted_tokens.shape[0]),
    )
    arg_map: dict[str, Any] = {
        "Perm": permuted_tokens,
        "Idx": sorted_indices,
        "Probs": probs_bf16,
        "Shared": shared,
        "Gate": gate,
        "Out": out_t,
        "Params": params_ptr,
    }
    launcher.launch(arg_map, torch.npu.current_stream().npu_stream)
    hit_key = (m, gate_st)
    if hit_key not in _LOGGED_HIT:
        _LOGGED_HIT.add(hit_key)
        print(
            f"[MOE_FIN_GATE_ADD_ELF] HIT M={m} H={h} top_k={TOP_K} gate_st={gate_st} sym={launcher.symbol}",
            flush=True,
        )
    return out_t


_DEFER_BOX: list[Any] | None = None


def set_defer_box(box: list[Any] | None) -> None:
    global _DEFER_BOX
    _DEFER_BOX = box


def get_defer_box() -> list[Any] | None:
    return _DEFER_BOX
