"""
Phase 9 Gate 2 Wiring Script:
Applies non-invasive QSA Frontend Super-Fused Direct-ELF (v2.3) wiring onto an isolated
vllm_ascend tree (e.g. a copy of Champion #14 tgr-ch14-ba5bd732/isolated-tree).

Usage:
  python3 apply_qsa_frontend_wiring.py --tree /path/to/isolated-tree [--src-dir /tmp/phase9_qsa_frontend]
"""

import argparse
import ast
import shutil
from pathlib import Path

MARKER = "# [PHASE9_QSA_FRONTEND_FUSED_WIRED]"

PATCH_PREPARE_Q_ANCHOR = """        q = q_raw.reshape(-1, self.index_n_heads, self.index_head_dim)
        if self._fused_norm_rope_eligible(q, positions):
            q = self._fused_norm_rope(q, self.q_layernorm, positions)"""

PATCH_PREPARE_Q_NEW = """        q = q_raw.reshape(-1, self.index_n_heads, self.index_head_dim)
        if self._fused_norm_rope_eligible(q, positions):
            # [PHASE9_QSA_FRONTEND_FUSED_WIRED] Defer Q norm+mrope into 56-AIV super-fused kernel when eligible
            if getattr(self, "_qsa_fe_pending_main", None) is not None and q.shape[0] % 56 == 0 and q.shape[1:] == (4, 128):
                q_out = torch.empty_like(q)
                self._qsa_fe_pending_q = (q, q_out, positions)
                q = q_out
            else:
                q = self._fused_norm_rope(q, self.q_layernorm, positions)"""

PATCH_UPDATE_ANCHOR = """        if not fused:
            if packed_rows is not None:"""

PATCH_UPDATE_NEW = """        if not fused and packed and packed_rows is None and source_row_map is None and pcp_context is None and self.compress_ratio == 4:
            _fe_main = getattr(self, "_qsa_fe_pending_main", None)
            _fe_q = getattr(self, "_qsa_fe_pending_q", None)
            if (
                _fe_main is not None
                and rope_position_cache is not None
                and isinstance(compressed_cache, (tuple, list))
                and len(compressed_cache) >= 2
            ):
                from vllm_ascend.models.qwen4_exp.qsa_frontend_fused_runtime import (
                    is_qsa_frontend_fused_enabled,
                    try_run_qsa_frontend_fused,
                )
                if is_qsa_frontend_fused_enabled():
                    _wk, _wv, _vinv, _mkv, _mslots = _fe_main
                    _rot_cache = self.rotary_emb._match_cos_sin_cache_dtype(raw_rows)  # noqa: SLF001
                    if _fe_q is not None:
                        _q_raw_fe, _q_out_fe, _q_pos_fe = _fe_q
                        _run_flags = 7
                    else:
                        _q_raw_fe = _wk
                        _q_out_fe = _q_raw_fe
                        _q_pos_fe = positions
                        _run_flags = 6
                    _ok_fe = try_run_qsa_frontend_fused(
                        q_raw=_q_raw_fe,
                        q_weight=self.q_layernorm.weight,
                        cos_sin=_rot_cache,
                        positions=_q_pos_fe,
                        q_out=_q_out_fe,
                        token_k=raw_rows,
                        raw_positions=position_rows,
                        raw_key_cache=raw_key_cache,
                        rope_pos_cache=rope_position_cache,
                        comp_state_table=raw_metadata.block_table,
                        token_to_req=raw_metadata.token_to_req,
                        query_start_loc=raw_metadata.query_start_loc,
                        logical_positions=raw_metadata.logical_positions,
                        compressed_slots=compressed_slots,
                        k_weight=self.k_layernorm.weight,
                        comp_k_cache=compressed_cache[0],
                        comp_k_scales=compressed_cache[1],
                        main_k=_wk,
                        main_v=_wv,
                        v_inv_scale=_vinv,
                        main_slots=_mslots,
                        main_k_cache=_mkv[0],
                        main_v_cache=_mkv[1],
                        main_k_scales=_mkv[2],
                        eps=float(self.k_layernorm.variance_epsilon),
                        run_flags=_run_flags,
                    )
                    if _ok_fe:
                        fused = True
                        self._qsa_fe_main_done = True
                        self._qsa_fe_pending_q = None
        elif os.environ.get("VLLM_ASCEND_QSA_FRONTEND_FUSED", "0") == "1" and not getattr(self, "_qsa_fe_upd_logged", False):
            self._qsa_fe_upd_logged = True
            print(
                f"[Phase9-QSA-FE] UPD_SKIP fused={fused} packed={packed} pr={packed_rows is not None} "
                f"srm={source_row_map is not None} pcp={pcp_context is not None} cr={self.compress_ratio}",
                flush=True,
            )
        _fe_q_rem = getattr(self, "_qsa_fe_pending_q", None)
        if _fe_q_rem is not None:
            _q_raw_fb, _q_out_fb, _q_pos_fb = _fe_q_rem
            _q_out_fb.copy_(self._fused_norm_rope(_q_raw_fb, self.q_layernorm, _q_pos_fb))
            self._qsa_fe_pending_q = None
        if not fused:
            if packed_rows is not None:"""

PATCH_RUN_QSA_PRE_ANCHOR = """        else:
            selected = self.indexer("""

PATCH_RUN_QSA_PRE_NEW = """        else:
            self.indexer._qsa_fe_main_done = False
            self.indexer._qsa_fe_pending_q = None
            if (
                not can_fuse_main_store
                and not hisparse
                and source_row_map is None
                and rotated is None
                and os.environ.get("VLLM_ASCEND_QSA_FRONTEND_FUSED", "0") == "1"
                and os.environ.get("VLLM_ASCEND_QSA_BLOCK4_ELF", "0") == "1"
                and os.environ.get("VLLM_ASCEND_QSA_BLOCK4_ROLE", "").upper() == "D"
                and layer_kv_format(self) is QSAKVCacheFormat.MXFP4_C4
                and write_key.ndim == 3
                and write_key.shape[1:] == (2, 256)
                and write_value.shape == write_key.shape
            ):
                self.indexer._qsa_fe_pending_main = (
                    write_key,
                    write_value,
                    self.v_cache_scale_reciprocal,
                    self.kv_cache,
                    main_metadata.slot_mapping,
                )
            else:
                if os.environ.get("VLLM_ASCEND_QSA_FRONTEND_FUSED", "0") == "1" and not getattr(self.indexer, "_qsa_fe_pre_logged", False):
                    self.indexer._qsa_fe_pre_logged = True
                    print(
                        f"[Phase9-QSA-FE] PRE_SKIP can_fuse={can_fuse_main_store} hisparse={hisparse} "
                        f"srm={source_row_map is not None} rot={rotated is not None} "
                        f"kv_fmt={layer_kv_format(self)} wk={tuple(write_key.shape)} wv={tuple(write_value.shape)}",
                        flush=True,
                    )
                self.indexer._qsa_fe_pending_main = None
            selected = self.indexer("""

PATCH_RUN_QSA_POST_ANCHOR = """        if not can_fuse_main_store:
            cache_update_args = ("""

PATCH_RUN_QSA_POST_NEW = """        self.indexer._qsa_fe_pending_main = None
        _fe_skip_main_kv = bool(getattr(self.indexer, "_qsa_fe_main_done", False))
        self.indexer._qsa_fe_main_done = False
        if not can_fuse_main_store and not _fe_skip_main_kv:
            cache_update_args = ("""


def apply_wiring(tree_root: Path, src_dir: Path) -> None:
    qwen4_dir = tree_root / "vllm_ascend" / "models" / "qwen4_exp"
    qsa_path = qwen4_dir / "qsa.py"
    if not qsa_path.is_file():
        raise FileNotFoundError(f"Target qsa.py not found: {qsa_path}")

    # Copy runtime + elf generator into qwen4_exp package (and fix relative import)
    for fname in ("qsa_frontend_fused_elf.py", "qsa_frontend_fused_runtime.py"):
        src_file = src_dir / fname
        if not src_file.is_file():
            raise FileNotFoundError(f"Missing source file: {src_file}")
        dst_file = qwen4_dir / fname
        text = src_file.read_text(encoding="utf-8")
        if fname == "qsa_frontend_fused_runtime.py":
            text = text.replace(
                "from qsa_frontend_fused_elf import N_AIV, compile_qsa_frontend_elf",
                "from vllm_ascend.models.qwen4_exp.qsa_frontend_fused_elf import N_AIV, compile_qsa_frontend_elf",
            )
        dst_file.write_text(text, encoding="utf-8")
        ast.parse(text)

    src = qsa_path.read_text(encoding="utf-8")
    if MARKER in src:
        print(f"[apply_qsa_frontend_wiring] Already wired: {qsa_path}")
        ast.parse(src)
        return

    replacements = [
        ("prepare_projected_qk", PATCH_PREPARE_Q_ANCHOR, PATCH_PREPARE_Q_NEW),
        ("_update_and_compress", PATCH_UPDATE_ANCHOR, PATCH_UPDATE_NEW),
        ("_run_qsa_pre", PATCH_RUN_QSA_PRE_ANCHOR, PATCH_RUN_QSA_PRE_NEW),
        ("_run_qsa_post", PATCH_RUN_QSA_POST_ANCHOR, PATCH_RUN_QSA_POST_NEW),
    ]
    for name, old, new in replacements:
        cnt = src.count(old)
        if cnt != 1:
            raise RuntimeError(f"Anchor '{name}' expected 1 match in {qsa_path}, found {cnt}")
        src = src.replace(old, new, 1)

    ast.parse(src)
    qsa_path.write_text(src, encoding="utf-8")
    print(f"[apply_qsa_frontend_wiring] Successfully wired {qsa_path} (AST verified)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True, help="Path to isolated vllm_ascend tree")
    ap.add_argument("--src-dir", default=str(Path(__file__).resolve().parent))
    args = ap.parse_args()
    apply_wiring(Path(args.tree), Path(args.src_dir))


if __name__ == "__main__":
    main()
