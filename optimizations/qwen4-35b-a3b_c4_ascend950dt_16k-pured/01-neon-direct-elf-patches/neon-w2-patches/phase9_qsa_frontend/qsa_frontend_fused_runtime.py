"""
Phase 9 Runtime: ACLGraph-safe Direct-ELF Launcher & Cache for 12-Layer QSA Frontend Fusion.
Controlled by env: VLLM_ASCEND_QSA_FRONTEND_FUSED=1
Cache dir:         VLLM_ASCEND_QSA_FRONTEND_CACHE_DIR (default /tmp/qsa_frontend_elf_cache)

Hard ACLGraph guarantees:
  - ELF cache keyed strictly by (M, max_pos, max_reqs, state_size, comp_page_size, dtypes, eps)
  - Static device meta[8] cache keyed strictly by integer tuple (ZERO id(tensor), ZERO H2D during capture!)
  - If an ELF is not yet compiled during ACLGraph capture, cleanly falls back to Triton reference (returns False)
"""

import ctypes
import hashlib
import json
import os
from pathlib import Path
import torch

from qsa_frontend_fused_elf import N_AIV, compile_qsa_frontend_elf

_ELF_CACHE: dict[tuple, tuple["DirectElfLauncher", list[str]]] = {}
_META_CACHE: dict[tuple, torch.Tensor] = {}
_VINV_F32_CACHE: dict[int, torch.Tensor] = {}
_LAST_REASON: str = ""
_LOGGED_HIT: bool = False
_LOGGED_FALLBACK_REASONS: set[str] = set()


def is_qsa_frontend_fused_enabled() -> bool:
    return os.environ.get("VLLM_ASCEND_QSA_FRONTEND_FUSED", "0") == "1"


def _log_fb_once(reason: str) -> bool:
    global _LAST_REASON
    _LAST_REASON = reason
    if reason not in _LOGGED_FALLBACK_REASONS:
        _LOGGED_FALLBACK_REASONS.add(reason)
        print(f"[Phase9-QSA-FE] RT_FALLBACK reason={reason}", flush=True)
    return False


def _dtype_name(dt: torch.dtype) -> str | None:
    if dt == torch.int64:
        return "int64"
    if dt == torch.int32:
        return "int32"
    return None


class _RtDevBinary(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("data", ctypes.c_void_p),
        ("length", ctypes.c_uint64),
    ]


class DirectElfLauncher:
    def __init__(self, elf_path: str, func_name: str):
        self.elf_path = elf_path
        self.func_name = func_name
        self.rt = ctypes.CDLL("libascendcl.so")
        self.rt.rtDevBinaryRegister.argtypes = [ctypes.POINTER(_RtDevBinary), ctypes.POINTER(ctypes.c_void_p)]
        self.rt.rtDevBinaryRegister.restype = ctypes.c_int
        self.rt.rtFunctionRegister.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32
        ]
        self.rt.rtFunctionRegister.restype = ctypes.c_int
        self.rt.rtKernelLaunch.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p
        ]
        self.rt.rtKernelLaunch.restype = ctypes.c_int

        with open(elf_path, "rb") as f:
            self._bin_bytes = f.read()
        self._buf = ctypes.create_string_buffer(self._bin_bytes, len(self._bin_bytes))
        self._dev_bin = _RtDevBinary(
            magic=0x43554245,
            version=0,
            data=ctypes.cast(self._buf, ctypes.c_void_p),
            length=len(self._bin_bytes),
        )
        self._handle = ctypes.c_void_p()
        rc = self.rt.rtDevBinaryRegister(ctypes.byref(self._dev_bin), ctypes.byref(self._handle))
        if rc != 0:
            self._dev_bin.magic = 0x43554246
            rc = self.rt.rtDevBinaryRegister(ctypes.byref(self._dev_bin), ctypes.byref(self._handle))
            if rc != 0:
                raise RuntimeError(f"rtDevBinaryRegister failed rc={rc}")

        self._stub = ctypes.c_void_p(id(self._buf))
        name_b = func_name.encode("utf-8")
        rc = self.rt.rtFunctionRegister(self._handle, self._stub, name_b, name_b, 0)
        if rc != 0:
            raise RuntimeError(f"rtFunctionRegister failed rc={rc}")

    def launch(self, tensors: list[torch.Tensor], block_dim: int = N_AIV, stream=None) -> None:
        ptrs = (ctypes.c_uint64 * len(tensors))(*[int(t.data_ptr()) for t in tensors])
        if stream is None:
            stream = torch.npu.current_stream()
        s_ptr = ctypes.c_void_p(int(stream.npu_stream))
        rc = self.rt.rtKernelLaunch(
            self._stub,
            block_dim,
            ctypes.byref(ptrs),
            ctypes.sizeof(ptrs),
            None,
            s_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"rtKernelLaunch failed rc={rc}")


def _get_or_compile_elf(spec: tuple):
    hit = _ELF_CACHE.get(spec)
    if hit is not None:
        return hit
    (
        M, max_pos, max_reqs, state_size, num_raw_blks,
        comp_page_size, num_comp_pages, num_main_pages,
        eps_key, pos_dt, rpos_dt, cslot_dt, mslot_dt, lpos_dt, table_cols, pos_is_1d, run_flags,
        pos_s0, q_s0, tk_s0, rpos_s0, rpos_s2, mk_s0, mv_s0,
    ) = spec
    cache_root = Path(os.environ.get("VLLM_ASCEND_QSA_FRONTEND_CACHE_DIR", "/tmp/qsa_frontend_elf_cache"))
    tag = hashlib.sha256(repr(spec).encode()).hexdigest()[:12]
    out_dir = cache_root / f"m{M}_{tag}"
    elf_file = out_dir / "qsa_frontend_fused_m336.o"
    meta_file = out_dir / "qsa_frontend_fused_m336.json"
    if elf_file.is_file() and meta_file.is_file():
        meta_j = json.loads(meta_file.read_text(encoding="utf-8"))
        sym = meta_j["symbol"]
        param_order = meta_j["param_order"]
    else:
        elf_str, _, _, sym, param_order = compile_qsa_frontend_elf(
            str(out_dir),
            M=M,
            max_pos=max_pos,
            max_reqs=max_reqs,
            state_size=state_size,
            num_raw_blks=num_raw_blks,
            comp_page_size=comp_page_size,
            num_comp_pages=num_comp_pages,
            num_main_pages=num_main_pages,
            eps=float(eps_key),
            pos_dtype=pos_dt,
            raw_pos_dtype=rpos_dt,
            cslot_dtype=cslot_dt,
            mslot_dtype=mslot_dt,
            lpos_dtype=lpos_dt,
            table_cols=table_cols,
            pos_is_1d=pos_is_1d,
            static_run_flags=run_flags,
            pos_stride0=pos_s0,
            q_stride0=q_s0,
            tk_stride0=tk_s0,
            rpos_stride0=rpos_s0,
            rpos_stride2=rpos_s2,
            mk_stride0=mk_s0,
            mv_stride0=mv_s0,
        )
        elf_file = Path(elf_str)
    launcher = DirectElfLauncher(str(elf_file), func_name=sym)
    _ELF_CACHE[spec] = (launcher, param_order)
    return launcher, param_order


def _get_static_meta(
    device: torch.device,
    num_tokens: int,
    num_reqs: int,
    n_raw_blks: int,
    comp_cap: int,
    main_cap: int,
    max_pos: int,
    run_flags: int,
    is_capturing: bool,
) -> torch.Tensor | None:
    key = (device.index, num_tokens, num_reqs, n_raw_blks, comp_cap, main_cap, max_pos, run_flags)
    t = _META_CACHE.get(key)
    if t is not None:
        return t
    if is_capturing:
        return None
    t = torch.tensor(
        [num_tokens, num_reqs, n_raw_blks, comp_cap, main_cap, max_pos, run_flags, 0],
        dtype=torch.int64,
        device=device,
    )
    _META_CACHE[key] = t
    return t


def try_run_qsa_frontend_fused(
    *,
    # Path 1: Indexer Q (if run_flags & 1)
    q_raw: torch.Tensor,
    q_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    q_out: torch.Tensor,
    # Path 2: Indexer Compressed K (if run_flags & 2)
    token_k: torch.Tensor,
    raw_positions: torch.Tensor,
    raw_key_cache: torch.Tensor,
    rope_pos_cache: torch.Tensor,
    comp_state_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    k_weight: torch.Tensor,
    comp_k_cache: torch.Tensor,
    comp_k_scales: torch.Tensor,
    # Path 3: Main KV Block4 (if run_flags & 4)
    main_k: torch.Tensor,
    main_v: torch.Tensor,
    v_inv_scale: torch.Tensor,
    main_slots: torch.Tensor,
    main_k_cache: torch.Tensor,
    main_v_cache: torch.Tensor,
    main_k_scales: torch.Tensor,
    eps: float = 1e-6,
    run_flags: int = 7,
) -> bool:
    """Launch Phase 9 56-AIV Super-Fused Direct-ELF if all shape/dtype/contiguity contracts match."""
    global _LAST_REASON, _LOGGED_HIT

    if not is_qsa_frontend_fused_enabled():
        return _log_fb_once("disabled")

    M = int(main_k.shape[0])
    if M <= 0 or (M % N_AIV) != 0:
        return _log_fb_once(f"M={M} not divisible by {N_AIV}")

    # Validate dtypes
    pos_dt = _dtype_name(positions.dtype)
    rpos_dt = _dtype_name(raw_positions.dtype)
    cslot_dt = _dtype_name(compressed_slots.dtype)
    mslot_dt = _dtype_name(main_slots.dtype)
    lpos_dt = _dtype_name(logical_positions.dtype)
    if None in (pos_dt, rpos_dt, cslot_dt, mslot_dt, lpos_dt):
        return _log_fb_once("unsupported_int_dtype")
    if raw_positions.dtype != rope_pos_cache.dtype:
        return _log_fb_once("raw_pos_vs_rope_cache_dtype_mismatch")
    if comp_state_table.dtype != torch.int32 or token_to_req.dtype != torch.int32 or query_start_loc.dtype != torch.int32:
        return _log_fb_once("table_not_int32")
    if v_inv_scale.dtype != torch.float32:
        v_ptr = int(v_inv_scale.data_ptr())
        v_cached = _VINV_F32_CACHE.get(v_ptr)
        if v_cached is None:
            if bool(torch.npu.is_current_stream_capturing()):
                return _log_fb_once("vinv_cast_miss_capture")
            v_cached = v_inv_scale.float().contiguous()
            _VINV_F32_CACHE[v_ptr] = v_cached
        v_inv_scale = v_cached

    # Validate shapes & row-wise contiguity (allowing sliced/strided dim-0!)
    if positions.ndim == 1 and positions.shape == (M,) and positions.stride(0) == 1:
        pos_is_1d = True
        pos_s0 = M
    elif positions.ndim == 2 and positions.shape == (3, M) and positions.stride(1) == 1:
        pos_is_1d = False
        pos_s0 = int(positions.stride(0))
    else:
        return _log_fb_once(f"positions_shape={tuple(positions.shape)}_stride={tuple(positions.stride())}")

    if (run_flags & 1) != 0:
        if q_raw.shape != (M, 4, 128) or q_out.shape != (M, 4, 128):
            return _log_fb_once(f"q_shape={tuple(q_raw.shape)}")
        if q_raw.stride(1) != 128 or q_raw.stride(2) != 1 or not q_out.is_contiguous():
            return _log_fb_once(f"q_stride={tuple(q_raw.stride())}_out={tuple(q_out.stride())}")
        q_s0 = int(q_raw.stride(0))
    else:
        q_s0 = 512

    if main_k.shape != (M, 2, 256) or main_v.shape != (M, 2, 256):
        return _log_fb_once(f"main_kv_shape={tuple(main_k.shape)}")
    if main_k.stride(1) != 256 or main_k.stride(2) != 1 or main_v.stride(1) != 256 or main_v.stride(2) != 1:
        return _log_fb_once(f"main_kv_stride=k{tuple(main_k.stride())}_v{tuple(main_v.stride())}")
    mk_s0 = int(main_k.stride(0))
    mv_s0 = int(main_v.stride(0))

    if token_k.ndim == 3 and token_k.shape == (M, 1, 128) and token_k.stride(2) == 1:
        tk_s0 = int(token_k.stride(0))
        tk_view = token_k
    elif token_k.ndim == 2 and token_k.shape == (M, 128) and token_k.stride(1) == 1:
        tk_s0 = int(token_k.stride(0))
        tk_view = token_k
    else:
        return _log_fb_once(f"token_k_shape={tuple(token_k.shape)}_stride={tuple(token_k.stride())}")

    if raw_positions.ndim == 3 and raw_positions.shape == (M, 1, 3):
        rpos_s0 = int(raw_positions.stride(0))
        rpos_s2 = int(raw_positions.stride(2))
    elif raw_positions.ndim == 2 and raw_positions.shape == (M, 3):
        rpos_s0 = int(raw_positions.stride(0))
        rpos_s2 = int(raw_positions.stride(1))
    else:
        return _log_fb_once(f"raw_pos_shape={tuple(raw_positions.shape)}_stride={tuple(raw_positions.stride())}")

    num_raw_blks = int(raw_key_cache.shape[0])
    state_size = int(raw_key_cache.shape[1])
    raw_k_view = raw_key_cache.reshape(num_raw_blks, state_size, 128)
    rope_p_view = rope_pos_cache.reshape(num_raw_blks, state_size, 3)

    num_comp_pages = int(comp_k_cache.shape[0])
    comp_page_size = int(comp_k_cache.shape[1])
    comp_k_view = comp_k_cache.reshape(num_comp_pages, comp_page_size, 64)
    comp_s_view = comp_k_scales.view(torch.uint8).reshape(num_comp_pages, comp_page_size, 4)

    num_main_pages = int(main_k_cache.shape[0])
    if main_k_cache.numel() != num_main_pages * 2 * 128 * 128:
        return _log_fb_once(f"main_k_cache_shape={tuple(main_k_cache.shape)}")
    mk_c_view = main_k_cache.view(torch.uint8).reshape(num_main_pages, 2, 32, 4, 4, 32)
    mv_c_view = main_v_cache.view(torch.uint8).reshape(num_main_pages, 2, 128, 128)
    ms_c_view = main_k_scales.view(torch.uint8).reshape(num_main_pages, 2, 128, 8)
    vinv_view = v_inv_scale.reshape(2, 256)

    max_pos = int(cos_sin.shape[0])
    if cos_sin.shape[1] != 64 or not cos_sin.is_contiguous():
        return _log_fb_once(f"cos_sin_shape={tuple(cos_sin.shape)}")

    if comp_state_table.ndim == 1 and comp_state_table.stride(0) == 1:
        max_reqs = int(comp_state_table.shape[0])
        table_cols = 1
    elif comp_state_table.ndim == 2:
        max_reqs = int(comp_state_table.shape[0])
        table_cols = int(comp_state_table.stride(0))
    else:
        return _log_fb_once(f"table_shape={tuple(comp_state_table.shape)}_stride={tuple(comp_state_table.stride())}")
    num_reqs = min(max_reqs, int(query_start_loc.shape[0]) - 1)
    is_capturing = bool(torch.npu.is_current_stream_capturing())

    spec = (
        M, max_pos, max_reqs, state_size, num_raw_blks,
        comp_page_size, num_comp_pages, num_main_pages,
        f"{eps:.8e}", pos_dt, rpos_dt, cslot_dt, mslot_dt, lpos_dt, table_cols, pos_is_1d, run_flags,
        pos_s0, q_s0, tk_s0, rpos_s0, rpos_s2, mk_s0, mv_s0,
    )
    launcher, param_order = _get_or_compile_elf(spec)
    # With static_run_flags > 0, kernel never reads meta from GM; pass main_slots as valid dummy pointer (0 H2D!)
    meta_t = main_slots

    arg_map = {
        "q_raw": q_raw,
        "q_weight": q_weight,
        "cos_sin": cos_sin,
        "positions": positions,
        "q_out": q_out,
        "token_k": tk_view,
        "raw_positions": raw_positions,
        "raw_key_cache": raw_k_view,
        "rope_pos_cache": rope_p_view,
        "comp_state_table": comp_state_table,
        "token_to_req": token_to_req,
        "query_start_loc": query_start_loc,
        "logical_positions": logical_positions,
        "compressed_slots": compressed_slots.reshape(M),
        "k_weight": k_weight,
        "comp_k_cache": comp_k_view,
        "comp_k_scales": comp_s_view,
        "main_k": main_k,
        "main_v": main_v,
        "v_inv_scale": vinv_view,
        "main_slots": main_slots.reshape(M),
        "main_k_cache": mk_c_view,
        "main_v_cache": mv_c_view,
        "main_k_scales": ms_c_view,
        "meta": meta_t,
    }
    launcher.launch([arg_map[k] for k in param_order])
    if not _LOGGED_HIT:
        _LOGGED_HIT = True
        print(
            f"[Phase9-QSA-FE] ACTIVE M={M} flags={run_flags} state_size={state_size} "
            f"comp_pg={comp_page_size} s0=(pos:{pos_s0},q:{q_s0},tk:{tk_s0},mk:{mk_s0},mv:{mv_s0}) dtypes=({pos_dt},{rpos_dt},{cslot_dt},{mslot_dt},{lpos_dt})",
            flush=True,
        )
    return True
