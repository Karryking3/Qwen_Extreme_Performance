"""ACLGraph-safe Direct-ELF runtime for Phase 5 Task N-4A (Fused GDN Prepare + CausalConv1d)."""

import ctypes
import json
import os
from pathlib import Path
from typing import Any

import torch

D_DIM = 8192
TILE_D = 1024
CONV_W = 4
BA_WIDTH = 32

_ACL_LIB: ctypes.CDLL | None = None
_LAUNCHER_CACHE: dict[tuple[int, str], "N4ConvElfLauncher"] = {}
_PARAMS_PTR_CACHE: dict[tuple[int, ...], int] = {}
_DUMMY_BUF_CACHE: dict[int, torch.Tensor] = {}
_LOGGED_HIT: set[tuple[int, int]] = set()
_LOGGED_SKIP: set[str] = set()
_DEFAULT_ELF_PATH = os.environ.get(
    "VLLM_ASCEND_GDN_N4_CONV_ELF_PATH",
    "/tmp/n4_gdn_conv1d_elf_v1/gdn_n4_conv1d_b0_s1.elf",
)


def _log_skip(reason: str) -> None:
    if reason not in _LOGGED_SKIP:
        _LOGGED_SKIP.add(reason)
        print(f"[GDN_CONV_ELF] SKIP {reason}", flush=True)


def _get_acl() -> ctypes.CDLL:
    global _ACL_LIB
    if _ACL_LIB is None:
        _ACL_LIB = ctypes.CDLL("libascendcl.so")
        _ACL_LIB.aclrtMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int]
        _ACL_LIB.aclrtMalloc.restype = ctypes.c_int
        _ACL_LIB.aclrtMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        _ACL_LIB.aclrtMemcpy.restype = ctypes.c_int
    return _ACL_LIB


def _get_static_params_ptr(
    dev_idx: int,
    batch: int,
    pages: int,
    qkvz_st0: int,
    out_st0: int,
    conv_st0: int,
    conv_st1: int,
    has_ba: int,
    null_id: int,
) -> int:
    key = (dev_idx, batch, pages, qkvz_st0, out_st0, conv_st0, conv_st1, has_ba, null_id)
    ptr = _PARAMS_PTR_CACHE.get(key)
    if ptr is not None:
        return ptr
    acl = _get_acl()
    arr = (ctypes.c_int64 * 8)(batch, pages, qkvz_st0, out_st0, conv_st0, conv_st1, has_ba, null_id)
    nbytes = ctypes.sizeof(arr)
    dev_ptr = ctypes.c_void_p()
    ret = acl.aclrtMalloc(ctypes.byref(dev_ptr), nbytes, 0)
    if ret != 0:
        raise RuntimeError(f"aclrtMalloc(n4 params) failed: {ret}")
    ret = acl.aclrtMemcpy(dev_ptr, nbytes, ctypes.byref(arr), nbytes, 1)
    if ret != 0:
        raise RuntimeError(f"aclrtMemcpy(n4 params H2D) failed: {ret}")
    ptr = int(dev_ptr.value)
    _PARAMS_PTR_CACHE[key] = ptr
    return ptr


class N4ConvElfLauncher:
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


def get_n4_launcher(device: torch.device, elf_path: str | None = None) -> N4ConvElfLauncher | None:
    path = elf_path or os.environ.get("VLLM_ASCEND_GDN_N4_CONV_ELF_PATH", _DEFAULT_ELF_PATH)
    dev_idx = device.index if device.index is not None else 0
    key = (dev_idx, path)
    cached = _LAUNCHER_CACHE.get(key)
    if cached is not None:
        return cached
    if not Path(path).is_file():
        _log_skip(f"elf_missing path={path}")
        return None
    launcher = N4ConvElfLauncher(path)
    _LAUNCHER_CACHE[key] = launcher
    return launcher


def try_run_gdn_prepare_conv1d_elf(
    mixed_qkvz: torch.Tensor,
    conv_state: torch.Tensor,
    weight_t: torch.Tensor,
    *,
    conv_state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
    max_query_len: int,
    out_qkv: torch.Tensor,
    mixed_ba: torch.Tensor | None = None,
    out_b: torch.Tensor | None = None,
    out_a: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    null_block_id: int = 0,
    elf_path: str | None = None,
) -> bool:
    """Fused strided-QKVZ CausalConv1d + optional mixed_ba split. Returns True on HIT, False to fallback."""
    if os.environ.get("VLLM_ASCEND_GDN_N4_CONV_ELF", "0") != "1" and elf_path is None:
        return False
    if bias is not None or activation not in ("silu", "swish") or max_query_len != 3:
        _log_skip(f"cfg bias={bias is not None} act={activation} mql={max_query_len}")
        return False
    if mixed_qkvz.ndim != 2 or out_qkv.ndim != 2 or conv_state.ndim != 3 or weight_t.ndim != 2:
        _log_skip(f"ndim qkvz={mixed_qkvz.shape} out={out_qkv.shape} cs={conv_state.shape} w={weight_t.shape}")
        return False
    if mixed_qkvz.dtype != torch.bfloat16 or out_qkv.dtype != torch.bfloat16 or conv_state.dtype != torch.bfloat16 or weight_t.dtype != torch.bfloat16:
        _log_skip(f"dtype qkvz={mixed_qkvz.dtype} cs={conv_state.dtype} w={weight_t.dtype}")
        return False
    if out_qkv.shape[1] != D_DIM or mixed_qkvz.shape[1] < D_DIM or weight_t.shape != (CONV_W, D_DIM):
        _log_skip(f"shape qkvz={mixed_qkvz.shape} out={out_qkv.shape} w={weight_t.shape}")
        return False
    if conv_state.shape[2] != D_DIM or conv_state.shape[1] < 5:
        _log_skip(f"conv_shape={conv_state.shape}")
        return False
    if mixed_qkvz.stride(1) != 1 or mixed_qkvz.stride(0) % TILE_D != 0 or out_qkv.stride(1) != 1 or out_qkv.stride(0) % TILE_D != 0:
        _log_skip(f"qkv_stride in={mixed_qkvz.stride()} out={out_qkv.stride()}")
        return False
    if conv_state.stride(2) != 1 or conv_state.stride(1) % TILE_D != 0 or conv_state.stride(0) % TILE_D != 0:
        _log_skip(f"conv_stride={conv_state.stride()}")
        return False
    if not weight_t.is_contiguous():
        _log_skip(f"weight_contig={weight_t.is_contiguous()}")
        return False

    batch = int(conv_state_indices.numel())
    pages = int(conv_state.shape[0])
    tokens = int(out_qkv.shape[0])
    if batch <= 0 or batch > 128 or pages <= 1 or pages > 8192 or tokens > 512:
        _log_skip(f"bounds batch={batch} pages={pages} tokens={tokens}")
        return False

    has_ba = 1 if (mixed_ba is not None and out_b is not None and out_a is not None) else 0
    if has_ba:
        if (
            mixed_ba.shape != (tokens, 2 * BA_WIDTH)
            or out_b.shape != (tokens, BA_WIDTH)
            or out_a.shape != (tokens, BA_WIDTH)
            or mixed_ba.dtype != torch.bfloat16
            or out_b.dtype != torch.bfloat16
            or out_a.dtype != torch.bfloat16
            or not (mixed_ba.is_contiguous() and out_b.is_contiguous() and out_a.is_contiguous())
        ):
            _log_skip("ba_layout")
            return False

    device = out_qkv.device
    launcher = get_n4_launcher(device, elf_path=elf_path)
    if launcher is None:
        return False

    dev_idx = device.index if device.index is not None else 0
    dummy = _DUMMY_BUF_CACHE.get(dev_idx)
    if dummy is None:
        dummy = torch.zeros((D_DIM,), device=device, dtype=torch.bfloat16)
        _DUMMY_BUF_CACHE[dev_idx] = dummy

    idx_i32 = conv_state_indices.reshape(-1)
    if idx_i32.dtype != torch.int32 or not idx_i32.is_contiguous():
        idx_i32 = idx_i32.to(torch.int32).contiguous()
    acc_i32 = num_accepted_tokens.reshape(-1)
    if acc_i32.dtype != torch.int32 or not acc_i32.is_contiguous():
        acc_i32 = acc_i32.to(torch.int32).contiguous()
    off_i32 = query_start_loc.reshape(-1)
    if off_i32.dtype != torch.int32 or not off_i32.is_contiguous():
        off_i32 = off_i32.to(torch.int32).contiguous()

    params_ptr = _get_static_params_ptr(
        dev_idx,
        batch,
        pages,
        int(mixed_qkvz.stride(0)),
        int(out_qkv.stride(0)),
        int(conv_state.stride(0)),
        int(conv_state.stride(1)),
        has_ba,
        int(null_block_id),
    )

    arg_map: dict[str, Any] = {
        "MixedQKVZ": mixed_qkvz,
        "MixedBA": mixed_ba if has_ba else dummy,
        "ConvState": conv_state,
        "Weight": weight_t,
        "Bias": dummy,
        "ConvIdx": idx_i32,
        "NumAcc": acc_i32,
        "Off": off_i32,
        "OutQKV": out_qkv,
        "OutB": out_b if has_ba else dummy,
        "OutA": out_a if has_ba else dummy,
        "Params": params_ptr,
    }
    launcher.launch(arg_map, torch.npu.current_stream().npu_stream)
    hit_key = (batch, pages)
    if hit_key not in _LOGGED_HIT:
        _LOGGED_HIT.add(hit_key)
        print(
            f"[GDN_CONV_ELF] HIT batch={batch} pages={pages} qkvz_st0={mixed_qkvz.stride(0)} "
            f"conv_st0={conv_state.stride(0)} has_ba={has_ba} sym={launcher.symbol}",
            flush=True,
        )
    return True
