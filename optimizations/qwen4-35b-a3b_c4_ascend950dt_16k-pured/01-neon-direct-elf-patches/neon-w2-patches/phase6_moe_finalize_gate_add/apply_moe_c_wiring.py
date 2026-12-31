#!/usr/bin/env python3
"""Idempotent, reversible wiring patch for Phase 6 Path C (MoeFinalizeRoutingV2 + shared_expert_gate_add ELF).

Patches 3 sites in vllm_ascend/ops/fused_moe/:
  1. token_dispatcher.py: defer npu_moe_token_unpermute into defer_box when Path C fusion is active.
  2. fused_moe.py: arm defer_box around routed_experts.forward_impl when single-card TP=1/EP=1 & fuse_gate_add=True,
     and forward deferred bundle to ascend_shared_experts.
  3. shared_experts.py: in _apply_output_gate (after wait_event(ready)), launch fused 56-AIV Direct-ELF
     with full fallback to npu_moe_token_unpermute + shared_expert_gate_add.
"""

import argparse
from pathlib import Path

MARKER = "# [NEON_MOE_FINALIZE_GATE_ADD_V1]"

PATCHES = [
    (
        "ops/fused_moe/token_dispatcher.py",
        '''        else:
            final_hidden_states = DeviceOperator.npu_moe_token_unpermute(
                permuted_tokens=hidden_states,
                sorted_indices=combine_metadata.expanded_row_idx,
                probs=combine_metadata.topk_weights.to(hidden_states.dtype),
            )''',
        '''        else:
            # [NEON_MOE_FINALIZE_GATE_ADD_V1]
            import os as _os
            _moe_c_deferred = False
            if _os.environ.get("VLLM_ASCEND_MOE_FINALIZE_GATE_ADD_ELF", "0") == "1":
                from vllm_ascend.ops.fused_moe.moe_finalize_gate_add_runtime import get_defer_box as _get_moe_c_box
                _box = _get_moe_c_box()
                if (
                    _box is not None
                    and hidden_states.ndim == 2
                    and hidden_states.shape[1] == 2048
                    and hidden_states.dtype == torch.bfloat16
                    and combine_metadata.topk_weights.ndim == 2
                    and combine_metadata.topk_weights.shape[1] == 8
                    and combine_metadata.topk_weights.is_contiguous()
                    and combine_metadata.expanded_row_idx.dtype == torch.int32
                    and combine_metadata.expanded_row_idx.is_contiguous()
                    and len(combine_metadata.restore_shape) == 2
                ):
                    _box[0] = (hidden_states, combine_metadata.expanded_row_idx, combine_metadata.topk_weights)
                    final_hidden_states = hidden_states[: combine_metadata.topk_weights.shape[0]]
                    _moe_c_deferred = True
            if not _moe_c_deferred:
                final_hidden_states = DeviceOperator.npu_moe_token_unpermute(
                    permuted_tokens=hidden_states,
                    sorted_indices=combine_metadata.expanded_row_idx,
                    probs=combine_metadata.topk_weights.to(hidden_states.dtype),
                )''',
    ),
    (
        "ops/fused_moe/fused_moe.py",
        '''            routed_out, milestones = self.routed_experts.forward_impl(
                hidden_states=hidden_states,
                router_logits=router_logits,
                input_ids=input_ids,
            )''',
        '''            # [NEON_MOE_FINALIZE_GATE_ADD_V1]
            import os as _os
            _moe_c_box = None
            if (
                _os.environ.get("VLLM_ASCEND_MOE_FINALIZE_GATE_ADD_ELF", "0") == "1"
                and self._shared_gate_add_enabled
                and not self._megamoe_shared_expert_fused
                and self.moe_config.tp_group.world_size == 1
                and self.moe_config.ep_size == 1
                and latent_width is None
                and self.routed_output_transform is None
                and getattr(self.routed_experts, "post_gemm2_hook", None) is None
                and hidden_states.ndim == 2
                and hidden_states.shape[1] == 2048
                and hidden_states.dtype == torch.bfloat16
                and 0 < hidden_states.shape[0] <= 1024
                and hasattr(self.ascend_shared_experts.layer, "expert_gate")
                and self.ascend_shared_experts.layer.expert_gate is not None
            ):
                from vllm_ascend.ops.fused_moe.moe_finalize_gate_add_runtime import set_defer_box as _set_moe_c_box
                _moe_c_box = [None]
                _set_moe_c_box(_moe_c_box)
            try:
                routed_out, milestones = self.routed_experts.forward_impl(
                    hidden_states=hidden_states,
                    router_logits=router_logits,
                    input_ids=input_ids,
                )
            finally:
                if _moe_c_box is not None:
                    from vllm_ascend.ops.fused_moe.moe_finalize_gate_add_runtime import set_defer_box as _set_moe_c_box
                    _set_moe_c_box(None)
            self.ascend_shared_experts._neon_moe_c_bundle = _moe_c_box[0] if _moe_c_box is not None else None''',
    ),
    (
        "ops/fused_moe/shared_experts.py",
        '''                torch.npu.current_stream().wait_event(ready)
                if self.parallel_mode() is SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY:
                    row_offset = self.moe_config.tp_group.rank_in_group * shared_out.shape[0]
                    return shared_expert_gate_add(shared_out, gate_out, routed_tensor, row_offset)
                return shared_expert_gate_add(shared_out, gate_out, routed_tensor)''',
        '''                torch.npu.current_stream().wait_event(ready)
                # [NEON_MOE_FINALIZE_GATE_ADD_V1]
                _moe_c_bundle = getattr(self, "_neon_moe_c_bundle", None)
                self._neon_moe_c_bundle = None
                if _moe_c_bundle is not None:
                    from vllm_ascend.ops.fused_moe.moe_finalize_gate_add_runtime import try_run_moe_finalize_gate_add_elf
                    _perm, _idx, _probs = _moe_c_bundle
                    _fused_out = try_run_moe_finalize_gate_add_elf(_perm, _idx, _probs, shared_out, gate_out)
                    if _fused_out is not None:
                        return _fused_out
                    import torch_npu as _torch_npu
                    routed_tensor = _torch_npu.npu_moe_token_unpermute(
                        permuted_tokens=_perm,
                        sorted_indices=_idx,
                        probs=_probs.to(_perm.dtype),
                    )
                if self.parallel_mode() is SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY:
                    row_offset = self.moe_config.tp_group.rank_in_group * shared_out.shape[0]
                    return shared_expert_gate_add(shared_out, gate_out, routed_tensor, row_offset)
                return shared_expert_gate_add(shared_out, gate_out, routed_tensor)''',
    ),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm-ascend-root", required=True, help="Path to vllm_ascend package dir")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()

    root = Path(args.vllm_ascend_root)
    for rel, old, new in PATCHES:
        fp = root / rel
        text = fp.read_text(encoding="utf-8")
        if args.revert:
            if new not in text:
                print(f"[SKIP-REVERT] {rel} (not patched)")
                continue
            updated = text.replace(new, old, 1)
            compile(updated, str(fp), "exec")
            if not args.dry_run:
                fp.write_text(updated, encoding="utf-8")
            print(f"[REVERT{'-DRY' if args.dry_run else ''}] {rel} OK")
        else:
            if MARKER in text:
                print(f"[ALREADY] {rel}")
                continue
            assert text.count(old) == 1, f"{rel}: expected 1 anchor match, got {text.count(old)}"
            updated = text.replace(old, new, 1)
            compile(updated, str(fp), "exec")
            if not args.dry_run:
                fp.write_text(updated, encoding="utf-8")
            print(f"[PATCH{'-DRY' if args.dry_run else ''}] {rel} OK")


if __name__ == "__main__":
    main()
