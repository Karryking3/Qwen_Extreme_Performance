#!/usr/bin/env python3
"""Idempotent wiring patch for Phase 8 TGR v5a.1 (7x4 + Linear NZ).

Supports both:
  - Upgrading an existing Champion #12 worktree (already patched with v4 # [NEON_TGR_P7_SINGLE_FUSED_V4])
  - Freshly patching an unpatched Champion #11 worktree
"""

import argparse
from pathlib import Path

V4_MARKER = "# [NEON_TGR_P7_SINGLE_FUSED_V4]"
V5_MARKER = "# [NEON_TGR_P8_V5A_NZ]"

FRESH_PATCHES = [
    (
        '''        outputs = torch.ops.cann_ops_transformer.text_gated_residual(
            hidden_states.unsqueeze(0),
            w_down,
            self.input_mix_weight_up.weight.detach(),
            w_gate=w_gate,
            channels=self.hc_count,
            gamma=self._textgr_gamma,
            eps=self.config.rms_norm_eps,
            need_backward=False,
        )''',
        '''        # [NEON_TGR_P8_V5A_NZ]
        import os as _os
        if _os.environ.get("VLLM_ASCEND_TGR_N2_ELF", "0") == "1" and self.use_combine:
            from vllm_ascend.models.qwen4_exp.tgr_m336_v5_nz_runtime import (
                try_tgr_m336_n2_elf as _try_tgr_p7,
            )
            _p7_res = _try_tgr_p7(
                hidden_states,
                w_down,
                self.input_mix_weight_up.weight.detach(),
                w_gate,
                self._textgr_gamma,
                channels=self.hc_count,
                lowrank=self.config.hc_lowrank,
                eps=self.config.rms_norm_eps,
                prev_block_output=None,
                prev_injection=None,
            )
            if _p7_res is not None:
                return _p7_res
        outputs = torch.ops.cann_ops_transformer.text_gated_residual(
            hidden_states.unsqueeze(0),
            w_down,
            self.input_mix_weight_up.weight.detach(),
            w_gate=w_gate,
            channels=self.hc_count,
            gamma=self._textgr_gamma,
            eps=self.config.rms_norm_eps,
            need_backward=False,
        )''',
    ),
    (
        '''            return self.mix_textgr_decomposed(combined, use_nz=True, normalized=normalized, fuse_down_activation=True)''',
        '''            return self.mix_textgr_decomposed(combined, use_nz=True, normalized=normalized, fuse_down_activation=True)
        # [NEON_TGR_P8_V5A_NZ]
        import os as _os
        if _os.environ.get("VLLM_ASCEND_TGR_N2_ELF", "0") == "1" and self.use_combine:
            from vllm_ascend.models.qwen4_exp.tgr_m336_v5_nz_runtime import (
                try_tgr_m336_n2_elf as _try_tgr_p7,
            )
            _down = self.input_mix_weight_down_block_inject
            _merged = _down.weight.detach()
            _p7_res = _try_tgr_p7(
                hidden_states,
                _merged[: self.config.hc_lowrank],
                self.input_mix_weight_up.weight.detach(),
                _merged[self.config.hc_lowrank : self.config.hc_lowrank + self.hc_count],
                self._textgr_gamma,
                channels=self.hc_count,
                lowrank=self.config.hc_lowrank,
                eps=self.config.rms_norm_eps,
                prev_block_output=prev_block_output,
                prev_injection=prev_injection,
            )
            if _p7_res is not None:
                return _p7_res''',
    ),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm-ascend-root", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    fpath = args.vllm_ascend_root / "models/qwen4_exp/hc_fused.py"
    if not fpath.is_file():
        raise FileNotFoundError(f"Target not found: {fpath}")
    src = fpath.read_text(encoding="utf-8")

    if V5_MARKER in src:
        print(f"[SKIP] {fpath} already patched with {V5_MARKER}")
        return

    if V4_MARKER in src:
        old_imp = "vllm_ascend.models.qwen4_exp.tgr_m336_single_fused_runtime"
        new_imp = "vllm_ascend.models.qwen4_exp.tgr_m336_v5_nz_runtime"
        cnt = src.count(old_imp)
        if cnt != 2:
            raise RuntimeError(f"Expected 2 v4 imports in {fpath}, found {cnt}")
        src = src.replace(old_imp, new_imp).replace(V4_MARKER, V5_MARKER)
        mode = "UPGRADE_V4_TO_V5A"
    else:
        for idx, (old, new) in enumerate(FRESH_PATCHES):
            cnt = src.count(old)
            if cnt != 1:
                raise RuntimeError(f"Anchor #{idx} matched {cnt} times (expected 1)")
            src = src.replace(old, new, 1)
        mode = "FRESH_PATCH_V5A"

    compile(src, str(fpath), "exec")
    if args.dry_run:
        print(f"[DRY-RUN OK] {mode} {fpath} (syntax OK)")
    else:
        fpath.write_text(src, encoding="utf-8")
        print(f"[APPLIED] {mode} {fpath} (syntax OK)")


if __name__ == "__main__":
    main()
