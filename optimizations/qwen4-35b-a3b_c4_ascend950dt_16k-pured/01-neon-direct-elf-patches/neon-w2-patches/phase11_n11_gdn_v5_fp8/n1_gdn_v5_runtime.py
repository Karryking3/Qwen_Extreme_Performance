"""ACLGraph-safe Direct-ELF runtime for Phase 4 Task N-1 (GDN Lazy Verify v2.8.1)."""

import ctypes
import json
import os
from pathlib import Path
from typing import Any

import torch

HEAD_DIM = 128
PROBE_ROWS = 16
REPLAY_DIM = 257

_ACL_LIB: ctypes.CDLL | None = None
_LAUNCHER_CACHE: dict[tuple[int, str], "N1ElfLauncher"] = {}
_WS_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_PARAMS_PTR_CACHE: dict[tuple[int, int, int, int, int, int, int, int, int, int, int, int], int] = {}
_WEIGHT_FP32_PTR_CACHE: dict[tuple[int, int, int], int] = {}
_LOGGED_HIT: set[tuple[int, int]] = set()
_LOGGED_SKIP: set[str] = set()
_DEFAULT_ELF_PATH = os.environ.get(
    "VLLM_ASCEND_GDN_N1_ELF_PATH",
    "/tmp/n1_gdn_elf_v281/gdn_n1_verify_only.elf",
)


def _log_skip(reason: str) -> None:
    if reason not in _LOGGED_SKIP:
        _LOGGED_SKIP.add(reason)
        print(f"[GDN_N1_ELF] SKIP {reason}", flush=True)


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


def _get_static_fp32_weight_ptr(t: torch.Tensor) -> int:
    """Return a static ACLGraph-safe FP32 device pointer for small 1D weights (A_log / dt_bias)."""
    if t.dtype == torch.float32 and t.is_contiguous():
        return int(t.data_ptr())
    dev_idx = t.device.index if t.device.index is not None else 0
    key = (dev_idx, int(t.data_ptr()), int(t.numel()))
    ptr = _WEIGHT_FP32_PTR_CACHE.get(key)
    if ptr is not None:
        return ptr
    # One-time conversion to static aclrtMalloc FP32 buffer (safe across all ACLGraph captures/replays)
    host_f32 = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
    nbytes = host_f32.numel() * 4
    acl = _get_acl()
    dev_ptr = ctypes.c_void_p()
    ret = acl.aclrtMalloc(ctypes.byref(dev_ptr), nbytes, 0)
    if ret != 0:
        raise RuntimeError(f"aclrtMalloc(n1 weight fp32) failed: {ret}")
    ret = acl.aclrtMemcpy(dev_ptr, nbytes, ctypes.c_void_p(host_f32.data_ptr()), nbytes, 1)
    if ret != 0:
        raise RuntimeError(f"aclrtMemcpy(n1 weight fp32 H2D) failed: {ret}")
    ptr = int(dev_ptr.value)
    _WEIGHT_FP32_PTR_CACHE[key] = ptr
    return ptr


def _get_static_params_ptr(
    dev_idx: int,
    rows: int,
    pages: int,
    q_st: int,
    k_st: int,
    v_st: int,
    g_st: int,
    b_st: int,
    o_st: int,
    s_st0: int,
    r_st0: int,
    z_st: int,
) -> int:
    key = (dev_idx, rows, pages, q_st, k_st, v_st, g_st, b_st, o_st, s_st0, r_st0, z_st)
    ptr = _PARAMS_PTR_CACHE.get(key)
    if ptr is not None:
        return ptr
    acl = _get_acl()
    arr = (ctypes.c_int64 * 11)(rows, pages, q_st, k_st, v_st, g_st, b_st, o_st, s_st0, r_st0, z_st)
    nbytes = ctypes.sizeof(arr)
    dev_ptr = ctypes.c_void_p()
    ret = acl.aclrtMalloc(ctypes.byref(dev_ptr), nbytes, 0)
    if ret != 0:
        raise RuntimeError(f"aclrtMalloc(n1 params) failed: {ret}")
    ret = acl.aclrtMemcpy(dev_ptr, nbytes, ctypes.byref(arr), nbytes, 1)
    if ret != 0:
        raise RuntimeError(f"aclrtMemcpy(n1 params H2D) failed: {ret}")
    ptr = int(dev_ptr.value)
    _PARAMS_PTR_CACHE[key] = ptr
    return ptr


class N1ElfLauncher:
    """ACL Direct-ELF launcher using verified aclrtLaunchKernelWithHostArgs."""

    def __init__(self, elf_path: str | Path) -> None:
        elf_path = Path(elf_path)
        meta = json.loads(elf_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        self.symbol = meta["symbol"]
        self.block_dim = int(meta["progs"])
        self.param_order = list(meta["param_order"])
        self.has_gated_norm = bool(meta.get("has_gated_norm", False))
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


def get_n1_launcher(device: torch.device, elf_path: str | None = None) -> N1ElfLauncher | None:
    path = elf_path or os.environ.get("VLLM_ASCEND_GDN_N1_ELF_PATH", _DEFAULT_ELF_PATH)
    if not path or not os.path.isfile(path):
        _log_skip(f"elf_missing path={path}")
        return None
    key = (device.index if device.index is not None else 0, path)
    launcher = _LAUNCHER_CACHE.get(key)
    if launcher is None:
        launcher = N1ElfLauncher(path)
        _LAUNCHER_CACHE[key] = launcher
    return launcher


def get_n1_workspace(device: torch.device, blocks: int = 28) -> tuple[torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else 0
    key = (dev_idx, blocks)
    ws = _WS_CACHE.get(key)
    if ws is None:
        proj_ws = torch.empty((blocks, 2, PROBE_ROWS, 2 * HEAD_DIM), device=device, dtype=torch.float32)
        gram_ws = torch.empty((blocks, 2, PROBE_ROWS, PROBE_ROWS), device=device, dtype=torch.float32)
        ws = (proj_ws, gram_ws)
        _WS_CACHE[key] = ws
    return ws



_V5_QK_LAUNCHERS: dict[tuple[int, str], N1ElfLauncher] = {}
_V5_MAIN_LAUNCHERS: dict[tuple[int, str], N1ElfLauncher] = {}
_V5_QK_WS: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_V5_QK_PARAMS_CACHE: dict[tuple[int, int, int, int], torch.Tensor] = {}


def _get_v5_qk_workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_id = device.index if device.index is not None else 0
    ws = _V5_QK_WS.get(dev_id)
    if ws is None:
        ws = (
            torch.empty((512, 16, HEAD_DIM), device=device, dtype=torch.uint8),
            torch.empty((512, 16, HEAD_DIM), device=device, dtype=torch.uint8),
            torch.empty((512, 16), device=device, dtype=torch.float32),
            torch.empty((512, 16), device=device, dtype=torch.float32),
        )
        _V5_QK_WS[dev_id] = ws
    return ws


def _get_v5_qk_params_ptr(device: torch.device, tokens: int, q_rst: int, k_rst: int) -> int:
    dev_id = device.index if device.index is not None else 0
    key = (dev_id, tokens, q_rst, k_rst)
    buf = _V5_QK_PARAMS_CACHE.get(key)
    if buf is None:
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError(f"v5 qk_params cache miss during ACLGraph capture: {key}")
        buf = torch.tensor([tokens, q_rst, k_rst, 0], device=device, dtype=torch.int64)
        _V5_QK_PARAMS_CACHE[key] = buf
    return int(buf.data_ptr())


def _get_v5_launchers(device: torch.device) -> tuple[N1ElfLauncher, N1ElfLauncher] | None:
    dev_id = device.index if device.index is not None else 0
    qk_path = os.environ.get("VLLM_ASCEND_GDN_N1_V5_QK_ELF", "/tmp/n1_gdn_elf_v5_fp8/gdn_v5_quant_qk.elf")
    main_path = os.environ.get("VLLM_ASCEND_GDN_N1_V5_ELF", "/tmp/n1_gdn_elf_v5_fp8/gdn_n1_v5_fp8_norm.elf")
    if not (os.path.isfile(qk_path) and os.path.isfile(main_path)):
        _log_skip(f"v5_elf_missing qk={qk_path} main={main_path}")
        return None
    k_qk = (dev_id, qk_path)
    k_main = (dev_id, main_path)
    l_qk = _V5_QK_LAUNCHERS.get(k_qk)
    if l_qk is None:
        l_qk = N1ElfLauncher(qk_path)
        _V5_QK_LAUNCHERS[k_qk] = l_qk
    l_main = _V5_MAIN_LAUNCHERS.get(k_main)
    if l_main is None:
        l_main = N1ElfLauncher(main_path)
        _V5_MAIN_LAUNCHERS[k_main] = l_main
    return l_qk, l_main

def try_run_gdn_n1_elf(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    checkpoint_state: torch.Tensor,
    replay_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    pending_commit_lens: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    elf_path: str | None = None,
    z: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    fused_norm_out: list[bool] | None = None,
) -> torch.Tensor | None:
    """Fast-path Direct-ELF execution for GDN Lazy Verify. Returns None to fall back to tl_verify."""
    if os.environ.get("VLLM_ASCEND_GDN_N1_ELF", "0") != "1" and elf_path is None:
        return None
    if pending_commit_lens is None or spec_query_len != 3:
        _log_skip(f"lazy_or_win pending={pending_commit_lens is not None} win={spec_query_len}")
        return None

    q3 = q.squeeze(0) if q.ndim == 4 else q
    k3 = k.squeeze(0) if k.ndim == 4 else k
    v3 = v.squeeze(0) if v.ndim == 4 else v
    a2 = a.squeeze(0) if a.ndim == 3 else a
    b2 = b.squeeze(0) if b.ndim == 3 else b
    if q3.ndim != 3 or k3.ndim != 3 or v3.ndim != 3 or a2.ndim != 2 or b2.ndim != 2:
        _log_skip(f"ndim q={q.shape} k={k.shape} v={v.shape} a={a.shape} b={b.shape}")
        return None
    tokens, hk, dk = q3.shape
    _, hv, dv = v3.shape
    if hk != 16 or hv != 32 or dk != HEAD_DIM or dv != HEAD_DIM or tokens > 512:
        _log_skip(f"shape tokens={tokens} hk={hk} hv={hv} dk={dk} dv={dv}")
        return None
    if q3.dtype != torch.bfloat16 or k3.dtype != torch.bfloat16 or v3.dtype != torch.bfloat16:
        _log_skip(f"qkv_dtype q={q3.dtype} k={k3.dtype} v={v3.dtype}")
        return None
    if a2.dtype != torch.bfloat16 or b2.dtype != torch.bfloat16:
        _log_skip(f"ab_dtype a={a2.dtype} b={b2.dtype}")
        return None
    s_inner_ok = (
        checkpoint_state.ndim == 4
        and checkpoint_state.stride(1) == HEAD_DIM * HEAD_DIM
        and checkpoint_state.stride(2) == HEAD_DIM
        and checkpoint_state.stride(3) == 1
        and checkpoint_state.stride(0) % HEAD_DIM == 0
    )
    r_inner_ok = (
        replay_cache.ndim == 4
        and replay_cache.stride(1) == spec_query_len * REPLAY_DIM
        and replay_cache.stride(2) == REPLAY_DIM
        and replay_cache.stride(3) == 1
    )
    if not (s_inner_ok and r_inner_ok and pending_commit_lens.is_contiguous()):
        _log_skip(
            f"cache_layout S_st={checkpoint_state.stride()} R_st={replay_cache.stride()} P={pending_commit_lens.is_contiguous()}"
        )
        return None
    if pending_commit_lens.dtype != torch.int32:
        _log_skip(f"pending_dtype={pending_commit_lens.dtype}")
        return None
    if q3.stride(1) != HEAD_DIM or q3.stride(2) != 1 or q3.stride(0) % HEAD_DIM != 0:
        _log_skip(f"q_stride={q3.stride()}")
        return None
    if k3.stride(1) != HEAD_DIM or k3.stride(2) != 1 or k3.stride(0) % HEAD_DIM != 0:
        _log_skip(f"k_stride={k3.stride()}")
        return None
    if v3.stride(1) != HEAD_DIM or v3.stride(2) != 1 or v3.stride(0) % HEAD_DIM != 0:
        _log_skip(f"v_stride={v3.stride()}")
        return None
    if a2.stride(1) != 1 or b2.stride(1) != 1 or a2.stride(0) % hv != 0 or b2.stride(0) % hv != 0:
        _log_skip(f"ab_stride a={a2.stride()} b={b2.stride()}")
        return None

    rows = int(state_indices.shape[0])
    pages = int(checkpoint_state.shape[0])
    if rows <= 0 or rows > 128 or pages <= 1 or pages > 8192:
        _log_skip(f"bounds rows={rows} pages={pages}")
        return None

    device = v3.device
    launcher = get_n1_launcher(device, elf_path=elf_path)
    if launcher is None:
        return None

    if out is None:
        out_t = torch.empty((1, tokens, hv, HEAD_DIM), device=device, dtype=torch.bfloat16) if q.ndim == 4 else torch.empty_like(v3)
    else:
        out_t = out
    o3 = out_t.squeeze(0) if out_t.ndim == 4 else out_t
    if o3.stride(1) != HEAD_DIM or o3.stride(2) != 1 or o3.stride(0) % HEAD_DIM != 0:
        _log_skip(f"o_stride={o3.stride()}")
        return None

    # Normalize small index tensors (e.g., strided state_indices[:, 0] or int64 query_start_loc)
    off_i32 = query_start_loc if (query_start_loc.dtype == torch.int32 and query_start_loc.is_contiguous()) else query_start_loc.to(torch.int32).contiguous()
    ids_i32 = state_indices if (state_indices.dtype == torch.int32 and state_indices.is_contiguous()) else state_indices.to(torch.int32).contiguous()

    # Static ACLGraph-safe FP32 pointers for A_log / dt_bias (handles bf16 dt_bias in Qwen4!)
    a_log_ptr = _get_static_fp32_weight_ptr(A_log)
    dt_bias_ptr = _get_static_fp32_weight_ptr(dt_bias)

    if launcher.has_gated_norm:
        if z is None or norm_weight is None:
            _log_skip(f"fused_norm_missing z={z is not None} w={norm_weight is not None}")
            return None
        if abs(float(norm_eps) - 1e-6) > 1e-9:
            _log_skip(f"fused_norm_eps={norm_eps}")
            return None
        z3 = z.squeeze(0) if z.ndim == 4 else z
        if (
            z3.ndim != 3
            or z3.shape != (tokens, hv, HEAD_DIM)
            or z3.dtype != torch.bfloat16
            or z3.stride(1) != HEAD_DIM
            or z3.stride(2) != 1
            or z3.stride(0) % HEAD_DIM != 0
        ):
            _log_skip(f"z_layout shape={z3.shape} dtype={z3.dtype} stride={z3.stride()}")
            return None
        if norm_weight.numel() != HEAD_DIM:
            _log_skip(f"norm_w_numel={norm_weight.numel()}")
            return None
        z_arg = z3
        z_st0 = int(z3.stride(0))
        norm_w_ptr = _get_static_fp32_weight_ptr(norm_weight.reshape(HEAD_DIM))
    else:
        z_arg = v3
        z_st0 = int(v3.stride(0))
        norm_w_ptr = a_log_ptr

    proj_ws, gram_ws = get_n1_workspace(device, blocks=launcher.block_dim)
    dev_idx = device.index if device.index is not None else 0
    if os.environ.get("VLLM_ASCEND_GDN_N1_V5_FP8", "0") == "1" and elf_path is None and launcher.has_gated_norm:
        v5_pair = _get_v5_launchers(device)
        if v5_pair is not None:
            l_qk, l_v5 = v5_pair
            q_fp8, k_fp8, q_sc, k_sc = _get_v5_qk_workspace(device)
            qk_params_ptr = _get_v5_qk_params_ptr(device, tokens, int(q3.stride(0)) // HEAD_DIM, int(k3.stride(0)) // HEAD_DIM)
            params_ptr = _get_static_params_ptr(
                device,
                rows,
                pages,
                int(q3.stride(0)),
                int(k3.stride(0)),
                int(v3.stride(0)),
                int(a2.stride(0)),
                int(b2.stride(0)),
                int(o3.stride(0)),
                int(checkpoint_state.stride(0)),
                int(replay_cache.stride(0)),
                int(z3.stride(0)),
            )
            stream_ptr = int(torch.npu.current_stream(device).npu_stream)
            l_qk.launch(
                {
                    "Q": q3.data_ptr(),
                    "K": k3.data_ptr(),
                    "Q_fp8": q_fp8.data_ptr(),
                    "K_fp8": k_fp8.data_ptr(),
                    "Q_sc": q_sc.data_ptr(),
                    "K_sc": k_sc.data_ptr(),
                    "Params": qk_params_ptr,
                },
                stream_ptr,
            )
            l_v5.launch(
                {
                    "A": a_log_ptr,
                    "G": a2.data_ptr(),
                    "B": b2.data_ptr(),
                    "Bias": dt_bias_ptr,
                    "Q": q3.data_ptr(),
                    "K": k3.data_ptr(),
                    "V": v3.data_ptr(),
                    "Q_fp8": q_fp8.data_ptr(),
                    "K_fp8": k_fp8.data_ptr(),
                    "Q_sc": q_sc.data_ptr(),
                    "K_sc": k_sc.data_ptr(),
                    "S_bf16": checkpoint_state.data_ptr(),
                    "S_fp8": checkpoint_state.data_ptr(),
                    "S_sc": checkpoint_state.data_ptr(),
                    "R": replay_cache.data_ptr(),
                    "Off": off_i32.data_ptr(),
                    "PageIds": ids_i32.data_ptr(),
                    "PendingLens": pending_commit_lens.data_ptr(),
                    "Z": z3.data_ptr(),
                    "NormW": norm_w_ptr,
                    "Out": o3.data_ptr(),
                    "Params": params_ptr,
                },
                stream_ptr,
            )
            if fused_norm_out is not None and len(fused_norm_out) > 0:
                fused_norm_out[0] = True
            return out_t

    params_ptr = _get_static_params_ptr(
        dev_idx,
        rows,
        pages,
        int(q3.stride(0)),
        int(k3.stride(0)),
        int(v3.stride(0)),
        int(a2.stride(0)),
        int(b2.stride(0)),
        int(o3.stride(0)),
        int(checkpoint_state.stride(0)),
        int(replay_cache.stride(0)),
        z_st0,
    )
    arg_map: dict[str, Any] = {
        "A": a_log_ptr,
        "G": a2,
        "B": b2,
        "Bias": dt_bias_ptr,
        "Q": q3,
        "K": k3,
        "V": v3,
        "S": checkpoint_state,
        "R": replay_cache,
        "Off": off_i32,
        "PageIds": ids_i32,
        "PendingLens": pending_commit_lens,
        "Z": z_arg,
        "NormW": norm_w_ptr,
        "Out": o3,
        "ProjWs": proj_ws,
        "GramWs": gram_ws,
        "Params": params_ptr,
    }
    launcher.launch(arg_map, torch.npu.current_stream().npu_stream)
    if launcher.has_gated_norm and fused_norm_out is not None:
        fused_norm_out[0] = True
    hit_key = (rows, pages)
    if hit_key not in _LOGGED_HIT:
        _LOGGED_HIT.add(hit_key)
        print(
            f"[GDN_N1_ELF] HIT rows={rows} pages={pages} q_st={q3.stride(0)} v_st={v3.stride(0)} "
            f"z_st={z_st0} S_st0={checkpoint_state.stride(0)} R_st0={replay_cache.stride(0)} "
            f"dt_bias={dt_bias.dtype} fused_norm={launcher.has_gated_norm} sym={launcher.symbol}",
            flush=True,
        )
    return out_t
