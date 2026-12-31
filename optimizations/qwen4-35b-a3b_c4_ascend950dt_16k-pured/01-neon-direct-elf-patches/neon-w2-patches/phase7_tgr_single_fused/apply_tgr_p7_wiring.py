#!/usr/bin/env python3
"""Idempotent, reversible wiring patch for Phase 7 TGR M=336 Single-Kernel Direct-ELF (v4).

Patches 2 sites in vllm_ascend/models/qwen4_exp/hc_fused.py:
  1. mix(): intercept M=336 (has_prev=False, 1 call/step) under VLLM_ASCEND_TGR_N2_ELF=1.
  2. combine_and_mix(): intercept M=336 (has_prev=True, 83 calls/step) under VLLM_ASCEND_TGR_N2_ELF=1.
Non-M=336 shapes or any unmet guard fall back cleanly to online W1-B / decomposed path.
"""

import argparse
from pathlib import Path

MARKER = "# [NEON_TGR_P7_SINGLE_FUSED_V4]"

PATCHES = [
    (
        "models/qwen4_exp/hc_fused.py",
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
        '''        # [NEON_TGR_P7_SINGLE_FUSED_V4]
        import os as _os
        if _os.environ.get("VLLM_ASCEND_TGR_N2_ELF", "0") == "1" and self.use_combine:
            from vllm_ascend.models.qwen4_exp.tgr_m336_single_fused_runtime import (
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
        "models/qwen4_exp/hc_fused.py",
        '''            return self.mix_textgr_decomposed(combined, use_nz=True, normalized=normalized, fuse_down_activation=True)''',
        '''            return self.mix_textgr_decomposed(combined, use_nz=True, normalized=normalized, fuse_down_activation=True)
        # [NEON_TGR_P7_SINGLE_FUSED_V4]
        import os as _os
        if _os.environ.get("VLLM_ASCEND_TGR_N2_ELF", "0") == "1" and self.use_combine:
            from vllm_ascend.models.qwen4_exp.tgr_m336_single_fused_runtime import (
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
    ap.add_argument("--vllm-ascend-root", type=Path, required=True, help="Path to vllm_ascend package root")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()

    by_file: dict[Path, list[tuple[str, str]]] = {}
    for rel, old, new in PATCHES:
        by_file.setdefault(args.vllm_ascend_root / rel, []).append((old, new))

    for fpath, edits in by_file.items():
        if not fpath.is_file():
            raise FileNotFoundError(f"Target file not found: {fpath}")
        src = fpath.read_text(encoding="utf-8")
        if args.revert:
            for old, new in reversed(edits):
                if new in src:
                    src = src.replace(new, old, 1)
            action = "REVERT"
        else:
            if MARKER in src:
                print(f"[SKIP] {fpath} already patched with {MARKER}")
                continue
            for idx, (old, new) in enumerate(edits):
                cnt = src.count(old)
                if cnt != 1:
                    raise RuntimeError(f"Anchor #{idx} in {fpath} matched {cnt} times (expected 1)")
                src = src.replace(old, new, 1)
            action = "PATCH"

        compile(src, str(fpath), "exec")
        if args.dry_run:
            print(f"[DRY-RUN OK] {action} {fpath} ({len(edits)} anchors verified, syntax OK)")
        else:
            fpath.write_text(src, encoding="utf-8")
            print(f"[APPLIED] {action} {fpath} ({len(edits)} anchors applied, syntax OK)")


if __name__ == "__main__":
    main()
