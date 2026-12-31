"""ACLGraph-safe Direct-ELF runtime for Phase 5 Task N-6 (MXFP4 QuantLightningIndexerV2)."""

import ctypes
import json
import os
from pathlib import Path
from typing import Any

import torch

MAX_SCORES_K = 4096
HQ = 16

_ACL_LIB: ctypes.CDLL | None = None
_LAUNCHER_CACHE: dict[tuple[int, str], "N6QliElfLauncher"] = {}
_PARAMS_PTR_CACHE: dict[tuple[int, int, int, int, int], int] = {}
_SCORES_WS_CACHE: dict[int, torch.Tensor] = {}
_LOGGED_HIT: set[tuple[int, int]] = set()
_LOGGED_SKIP: set[str] = set()
_DEFAULT_ELF_PATH = os.environ.get(
    "VLLM_ASCEND_QLI_N6_ELF_PATH",
    "/tmp/n6_qli_elf_v1/qli_n6_mxfp4_scores.elf",
)


def _log_skip(reason: str) -> None:
    if reason not in _LOGGED_SKIP:
        _LOGGED_SKIP.add(reason)
        print(f"[QLI_N6_ELF] SKIP {reason}", flush=True)


def _get_acl() -> ctypes.CDLL:
    global _ACL_LIB
    if _ACL_LIB is None:
        _ACL_LIB = ctypes.CDLL("libascendcl.so")
        _ACL_LIB.aclrtMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int]
        _ACL_LIB.aclrtMalloc.restype = ctypes.c_int
        _ACL_LIB.aclrtMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        _ACL_LIB.aclrtMemcpy.restype = ctypes.c_int
    return _ACL_LIB


def _get_static_params_ptr(dev_idx: int, batch: int, pages: int, bt_cols: int, max_k_pad: int) -> int:
    key = (dev_idx, batch, pages, bt_cols, max_k_pad)
    ptr = _PARAMS_PTR_CACHE.get(key)
    if ptr is not None:
        return ptr
    acl = _get_acl()
    arr = (ctypes.c_int64 * 4)(batch, pages, bt_cols, max_k_pad)
    nbytes = ctypes.sizeof(arr)
    dev_ptr = ctypes.c_void_p()
    assert acl.aclrtMalloc(ctypes.byref(dev_ptr), nbytes, 0) == 0
    assert acl.aclrtMemcpy(dev_ptr, nbytes, ctypes.byref(arr), nbytes, 1) == 0
    ptr = int(dev_ptr.value)
    _PARAMS_PTR_CACHE[key] = ptr
    return ptr


class N6QliElfLauncher:
    def __init__(self, elf_path: str | Path) -> None:
        elf_path = Path(elf_path)
        meta = json.loads(elf_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        self.symbol = meta["symbol"]
        self.block_dim = int(meta["progs"])
        self.param_order = list(meta["param_order"])
        self._acl = _get_acl()
        self._bin_handle = ctypes.c_void_p()
        self._func_handle = ctypes.c_void_p()

        load_fn = self._acl.aclrtBinaryLoadFromFile
        load_fn.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        load_fn.restype = ctypes.c_int
        assert load_fn(str(elf_path).encode("utf-8"), None, ctypes.byref(self._bin_handle)) == 0

        get_fn = self._acl.aclrtBinaryGetFunction
        get_fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        get_fn.restype = ctypes.c_int
        cands = [self.symbol, self.symbol + "_kernel", self.symbol[:-7] if self.symbol.endswith("_kernel") else ""]
        matched = None
        for c in cands:
            if c and get_fn(self._bin_handle, c.encode("utf-8"), ctypes.byref(self._func_handle)) == 0:
                matched = c
                break
        assert matched is not None, f"aclrtBinaryGetFunction failed for {cands}"
        self.symbol = matched

        self._launch = self._acl.aclrtLaunchKernelWithHostArgs
        self._launch.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ]
        self._launch.restype = ctypes.c_int

    def launch(self, arg_map: dict[str, Any], stream_ptr: int) -> None:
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


def get_n6_launcher(device: torch.device, elf_path: str | None = None) -> N6QliElfLauncher | None:
    path = elf_path or os.environ.get("VLLM_ASCEND_QLI_N6_ELF_PATH", _DEFAULT_ELF_PATH)
    dev_idx = device.index if device.index is not None else 0
    key = (dev_idx, path)
    cached = _LAUNCHER_CACHE.get(key)
    if cached is not None:
        return cached
    if not Path(path).is_file():
        _log_skip(f"elf_missing path={path}")
        return None
    launcher = N6QliElfLauncher(path)
    _LAUNCHER_CACHE[key] = launcher
    return launcher


def try_run_qli_n6_elf(
    q_in: torch.Tensor,         # [T, 16, 64] uint8 (MXFP4)
    q_scale: torch.Tensor,      # [T, 16, 2, 2] float8_e8m0fnu
    k_cache: torch.Tensor,      # [P, 64, 1, 64] uint8 (MXFP4 paired pages)
    k_scale: torch.Tensor,      # [P, 64, 1, 2, 2] float8_e8m0fnu
    weights: torch.Tensor,      # [T, 16] float32/bfloat16
    block_table: torch.Tensor,  # [B, bt_cols] int32
    cu_seqlens_q: torch.Tensor, # [B+1] int32
    seqused_k: torch.Tensor,    # [B] int32
    cmp_residual_k: torch.Tensor,  # [B] int32
    block_topk: int,
    *,
    elf_path: str | None = None,
) -> torch.Tensor | None:
    """Direct-ELF MXFP4 QLI scores + torch.topk(block_topk). Returns [T, 1, block_topk] int32 or None."""
    if os.environ.get("VLLM_ASCEND_QLI_N6_ELF", "0") != "1" and elf_path is None:
        return None
    if q_in.ndim != 3 or q_in.shape[1] != HQ or q_in.shape[2] != 64 or q_in.dtype != torch.uint8:
        _log_skip(f"q_shape={q_in.shape} dtype={q_in.dtype}")
        return None
    if k_cache.ndim != 4 or k_cache.shape[1:] != (64, 1, 64) or k_cache.dtype != torch.uint8:
        _log_skip(f"k_shape={k_cache.shape} dtype={k_cache.dtype}")
        return None
    if not (q_in.is_contiguous() and q_scale.is_contiguous() and k_cache.is_contiguous() and k_scale.is_contiguous()):
        _log_skip("qk_contig")
        return None

    rows = int(q_in.shape[0])
    batch = int(seqused_k.shape[0])
    pages = int(k_cache.shape[0])
    bt_cols = int(block_table.shape[1])
    if rows <= 0 or rows > 512 or batch <= 0 or batch > 128 or pages <= 0 or pages > 16384 or bt_cols > 128:
        _log_skip(f"bounds rows={rows} batch={batch} pages={pages} bt_cols={bt_cols}")
        return None

    device = q_in.device
    launcher = get_n6_launcher(device, elf_path=elf_path)
    if launcher is None:
        return None

    dev_idx = device.index if device.index is not None else 0
    scores_ws = _SCORES_WS_CACHE.get(dev_idx)
    if scores_ws is None:
        scores_ws = torch.full((512, MAX_SCORES_K), -1.0e30, device=device, dtype=torch.float32)
        _SCORES_WS_CACHE[dev_idx] = scores_ws
    else:
        scores_ws[:rows].fill_(-1.0e30)

    w_f32 = weights if (weights.dtype == torch.float32 and weights.is_contiguous()) else weights.float().contiguous()
    bt_i32 = block_table if (block_table.dtype == torch.int32 and block_table.is_contiguous()) else block_table.to(torch.int32).contiguous()
    cuq_i32 = cu_seqlens_q if (cu_seqlens_q.dtype == torch.int32 and cu_seqlens_q.is_contiguous()) else cu_seqlens_q.to(torch.int32).contiguous()
    sk_i32 = seqused_k if (seqused_k.dtype == torch.int32 and seqused_k.is_contiguous()) else seqused_k.to(torch.int32).contiguous()
    rk_i32 = cmp_residual_k if (cmp_residual_k.dtype == torch.int32 and cmp_residual_k.is_contiguous()) else cmp_residual_k.to(torch.int32).contiguous()

    params_ptr = _get_static_params_ptr(dev_idx, batch, pages, bt_cols, MAX_SCORES_K)
    arg_map: dict[str, Any] = {
        "Q": q_in,
        "QScale": q_scale,
        "KCache": k_cache,
        "KScale": k_scale,
        "Weights": w_f32,
        "BlockTable": bt_i32,
        "CuQ": cuq_i32,
        "SeqUsedK": sk_i32,
        "CmpResK": rk_i32,
        "Scores": scores_ws,
        "Params": params_ptr,
    }
    launcher.launch(arg_map, torch.npu.current_stream().npu_stream)
    _, topk_idx = torch.topk(scores_ws[:rows], k=block_topk, dim=-1, largest=True, sorted=False)
    out = topk_idx.to(torch.int32).unsqueeze(1)
    hit_key = (rows, batch)
    if hit_key not in _LOGGED_HIT:
        _LOGGED_HIT.add(hit_key)
        print(f"[QLI_N6_ELF] HIT rows={rows} batch={batch} pages={pages} topk={block_topk} sym={launcher.symbol}", flush=True)
    return out
