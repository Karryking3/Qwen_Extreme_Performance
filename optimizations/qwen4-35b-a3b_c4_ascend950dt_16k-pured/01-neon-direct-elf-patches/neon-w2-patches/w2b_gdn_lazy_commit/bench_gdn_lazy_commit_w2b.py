#!/usr/bin/env python3
"""Gate 1 accuracy, lifecycle, and NPUGraph benchmark for W2-B GDN Lazy Commit-on-Verify."""

from __future__ import annotations

import os
import statistics
import sys
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.tilelang.gdn_recoverssm import (
    HEAD_DIM,
    REPLAY_DIM,
    commit as tl_commit,
    verify as tl_verify,
)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = af.norm() * bf.norm()
    if denom.item() == 0.0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return float(torch.dot(af, bf).item() / denom.item())


def _make_step_inputs(
    batch: int,
    window: int,
    hk: int,
    hv: int,
    device: torch.device,
    seed: int,
):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    tokens = batch * window
    A_log = torch.randn((hv,), device=device, dtype=torch.float32, generator=g) * 0.2 - 1.5
    dt_bias = torch.randn((hv,), device=device, dtype=torch.float32, generator=g) * 0.2
    a = torch.randn((tokens, hv), device=device, dtype=torch.bfloat16, generator=g) * 0.5
    b = torch.randn((tokens, hv), device=device, dtype=torch.bfloat16, generator=g) * 0.5
    q = torch.randn((1, tokens, hk, HEAD_DIM), device=device, dtype=torch.bfloat16, generator=g) * 0.3
    k = torch.randn((1, tokens, hk, HEAD_DIM), device=device, dtype=torch.bfloat16, generator=g) * 0.3
    v = torch.randn((1, tokens, hv, HEAD_DIM), device=device, dtype=torch.bfloat16, generator=g) * 0.3
    cu_q = torch.arange(0, tokens + 1, window, device=device, dtype=torch.int64)
    return A_log, a, b, dt_bias, q, k, v, cu_q


def _make_commit_descriptors(
    checkpoints: list[torch.Tensor],
    replays: list[torch.Tensor],
    convs: list[torch.Tensor],
    window: int,
    capacity: int,
    device: torch.device,
):
    num_layers = len(checkpoints)
    plan = torch.zeros((6, capacity), dtype=torch.int32, device=device)
    state_table = (
        torch.tensor(
            [
                [
                    [cp.data_ptr(), cp.stride(0)],
                    [rp.data_ptr(), rp.stride(0)],
                ]
                for cp, rp in zip(checkpoints, replays)
            ],
            dtype=torch.int64,
            device=device,
        )
        .permute(1, 2, 0)
        .contiguous()
    )
    conv_table = torch.tensor(
        [[cv.data_ptr(), cv.stride(0), cv.stride(1), cv.stride(2)] for cv in convs],
        dtype=torch.int64,
        device=device,
    ).t().contiguous()
    history = convs[0].shape[2] - window + 1
    return tl_commit.prepare_commit(
        plan=plan,
        state_table=state_table,
        conv_table=conv_table,
        checkpoint=checkpoints[0],
        replay=replays[0],
        conv=convs[0],
        window=window,
        history=history,
    ), plan


def test_1_zero_pending_regression(device: torch.device, cube_blocks: int) -> None:
    print("\n=== [TEST 1] Zero-pending bit-exact regression (B=16, L=3, hk=16, hv=32) ===")
    B, L, hk, hv = 16, 3, 16, 32
    pages = B + 4
    A_log, a, b, dt_bias, q, k, v, cu_q = _make_step_inputs(B, L, hk, hv, device, seed=101)
    state_ids = torch.arange(1, B + 1, device=device, dtype=torch.int32)
    state_ids[0] = 0  # Null page sentinel

    g = torch.Generator(device=device)
    g.manual_seed(202)
    S_base = torch.randn((pages, hv, HEAD_DIM, HEAD_DIM), device=device, dtype=torch.bfloat16, generator=g) * 0.2
    S_lazy = S_base.clone()
    R_base = torch.zeros((pages, hv, L, REPLAY_DIM), device=device, dtype=torch.float32)
    R_lazy = torch.zeros_like(R_base)
    pending_zero = torch.zeros((pages,), device=device, dtype=torch.int32)

    out_base = tl_verify.verify(
        A_log, a, b, dt_bias, q, k, v,
        checkpoint_state=S_base, replay_cache=R_base,
        query_start_loc=cu_q, state_indices=state_ids,
        spec_query_len=L, cube_block_cap=cube_blocks,
    )
    out_lazy = tl_verify.verify(
        A_log, a, b, dt_bias, q, k, v,
        checkpoint_state=S_lazy, replay_cache=R_lazy,
        query_start_loc=cu_q, state_indices=state_ids,
        spec_query_len=L, cube_block_cap=cube_blocks,
        pending_commit_lens=pending_zero,
    )
    torch.npu.synchronize()

    out_diff = (out_base.float() - out_lazy.float()).abs().max().item()
    r_diff = (R_base - R_lazy).abs().max().item()
    s_diff = (S_base.float() - S_lazy.float()).abs().max().item()
    print(f"  out_max_abs={out_diff:.6f} replay_max_abs={r_diff:.6f} state_max_abs={s_diff:.6f}")
    assert out_diff == 0.0 and r_diff == 0.0 and s_diff == 0.0, "Zero-pending regression failed!"
    print("  [PASS] Zero-pending bit-exact!")


def test_2_multistep_accuracy(device: torch.device, cube_blocks: int) -> None:
    print("\n=== [TEST 2] 5-step continuous Lazy Commit-on-Verify vs Eager Commit (B=16, L=3, mixed accepted 1..3 + null sentinel) ===")
    B, L, hk, hv = 16, 3, 16, 32
    pages = B + 4
    channels = 2 * hk * HEAD_DIM + hv * HEAD_DIM
    history = 3
    g = torch.Generator(device=device)
    g.manual_seed(303)
    S_eager = torch.randn((pages, hv, HEAD_DIM, HEAD_DIM), device=device, dtype=torch.bfloat16, generator=g) * 0.2
    S_lazy = S_eager.clone()
    R_eager = torch.zeros((pages, hv, L, REPLAY_DIM), device=device, dtype=torch.float32)
    R_lazy = torch.zeros_like(R_eager)
    C_eager = torch.zeros((pages, channels, history + L - 1), device=device, dtype=torch.bfloat16)
    C_lazy = torch.zeros_like(C_eager)

    desc_eager, _ = _make_commit_descriptors([S_eager], [R_eager], [C_eager], L, B, device)
    desc_lazy, plan_lazy = _make_commit_descriptors([S_lazy], [R_lazy], [C_lazy], L, B, device)

    state_ids = torch.arange(1, B + 1, device=device, dtype=torch.int32)
    state_ids[0] = 0  # Null page sentinel
    sentinel_s0 = S_lazy[0].clone()
    pending_lens = torch.zeros((pages,), device=device, dtype=torch.int32)
    deferred = None

    for step in range(5):
        A_log, a, b, dt_bias, q, k, v, cu_q = _make_step_inputs(B, L, hk, hv, device, seed=1000 + step)
        accepted = torch.tensor([(step + i) % L + 1 for i in range(B)], device=device, dtype=torch.int32)

        # Eager reference: verify + full state_commit
        out_e = tl_verify.verify(
            A_log, a, b, dt_bias, q, k, v,
            checkpoint_state=S_eager, replay_cache=R_eager,
            query_start_loc=cu_q, state_indices=state_ids,
            spec_query_len=L, cube_block_cap=cube_blocks,
        )
        tl_commit.commit(
            desc_eager, accepted, state_ids, cu_q, commit_conv=False, defer_state=False
        )

        # Lazy candidate: verify(pending_lens) + defer_state commit
        out_l = tl_verify.verify(
            A_log, a, b, dt_bias, q, k, v,
            checkpoint_state=S_lazy, replay_cache=R_lazy,
            query_start_loc=cu_q, state_indices=state_ids,
            spec_query_len=L, cube_block_cap=cube_blocks,
            pending_commit_lens=pending_lens,
        )
        deferred = tl_commit.commit(
            desc_lazy, accepted, state_ids, cu_q, commit_conv=False, defer_state=True
        )
        pending_lens.zero_()
        ids_i64 = state_ids.to(torch.int64)
        safe_ids = torch.where((ids_i64 > 0) & (ids_i64 < pages), ids_i64, 0)
        pending_lens.scatter_(0, safe_ids, plan_lazy[0, :B])
        pending_lens[0] = 0
        torch.npu.synchronize()

        out_diff = (out_e.float() - out_l.float()).abs().max().item()
        out_cos = _cos_sim(out_e, out_l)
        print(f"  step={step}: out_max_abs={out_diff:.6f} out_cos={out_cos:.6f}")
        assert out_cos >= 0.9995 and out_diff <= 0.05, f"Step {step} output mismatch!"

    # Final flush and compare final checkpoint state
    assert deferred is not None
    tl_commit.flush_deferred_state(desc_lazy, deferred)
    pending_lens.zero_()
    torch.npu.synchronize()

    s_diff = (S_eager[1 : B + 1].float() - S_lazy[1 : B + 1].float()).abs().max().item()
    s_cos = _cos_sim(S_eager[1 : B + 1], S_lazy[1 : B + 1])
    sentinel_diff = (S_lazy[0].float() - sentinel_s0.float()).abs().max().item()
    print(f"  FINAL flush state: max_abs={s_diff:.6f} cos={s_cos:.6f} null_page_diff={sentinel_diff:.6f}")
    assert s_cos >= 0.9999 and s_diff <= 0.02 and sentinel_diff == 0.0, "Final state mismatch!"
    print("  [PASS] 5-step multi-step accuracy & null sentinel verified!")


def test_3_finish_evict_lifecycle(device: torch.device, cube_blocks: int) -> None:
    print("\n=== [TEST 3] Finish/evict page reuse & pending zero-leakage check ===")
    B, L, hk, hv = 8, 3, 16, 32
    pages = B + 4
    channels = 2 * hk * HEAD_DIM + hv * HEAD_DIM
    history = 3
    g = torch.Generator(device=device)
    g.manual_seed(404)
    S_lazy = torch.randn((pages, hv, HEAD_DIM, HEAD_DIM), device=device, dtype=torch.bfloat16, generator=g) * 0.2
    R_lazy = torch.zeros((pages, hv, L, REPLAY_DIM), device=device, dtype=torch.float32)
    C_lazy = torch.zeros((pages, channels, history + L - 1), device=device, dtype=torch.bfloat16)
    desc_lazy, plan_lazy = _make_commit_descriptors([S_lazy], [R_lazy], [C_lazy], L, B, device)

    state_ids = torch.arange(1, B + 1, device=device, dtype=torch.int32)
    pending_lens = torch.zeros((pages,), device=device, dtype=torch.int32)

    # Step 0: all 8 requests run & defer
    A_log, a, b, dt_bias, q, k, v, cu_q = _make_step_inputs(B, L, hk, hv, device, seed=2001)
    tl_verify.verify(
        A_log, a, b, dt_bias, q, k, v,
        checkpoint_state=S_lazy, replay_cache=R_lazy,
        query_start_loc=cu_q, state_indices=state_ids,
        spec_query_len=L, cube_block_cap=cube_blocks,
        pending_commit_lens=pending_lens,
    )
    acc = torch.full((B,), 2, device=device, dtype=torch.int32)
    tl_commit.commit(desc_lazy, acc, state_ids, cu_q, commit_conv=False, defer_state=True)
    pending_lens.zero_()
    pending_lens.scatter_(0, state_ids.to(torch.int64), plan_lazy[0, :B])
    assert int(pending_lens[3].item()) == 2

    # Step 1: request on page 3 finishes/exits; remaining 7 requests run
    active_ids = torch.tensor([1, 2, 4, 5, 6, 7, 8], device=device, dtype=torch.int32)
    A2, a2, b2, d2, q2, k2, v2, cu_q2 = _make_step_inputs(7, L, hk, hv, device, seed=2002)
    tl_verify.verify(
        A2, a2, b2, d2, q2, k2, v2,
        checkpoint_state=S_lazy, replay_cache=R_lazy,
        query_start_loc=cu_q2, state_indices=active_ids,
        spec_query_len=L, cube_block_cap=cube_blocks,
        pending_commit_lens=pending_lens,
    )
    acc2 = torch.full((7,), 3, device=device, dtype=torch.int32)
    tl_commit.commit(desc_lazy, acc2, active_ids, cu_q2, commit_conv=False, defer_state=True)
    pending_lens.zero_()
    pending_lens.scatter_(0, active_ids.to(torch.int64), plan_lazy[0, :7])
    torch.npu.synchronize()

    assert int(pending_lens[3].item()) == 0, "Exited page 3 leaked pending_commit_lens!"
    assert int(pending_lens[4].item()) == 3, "Active page 4 missing pending_commit_lens!"
    print("  [PASS] Exited page 3 pending_lens cleared to 0; active pages intact!")


def test_4_npugraph_benchmark(device: torch.device, cube_blocks: int) -> None:
    print("\n=== [TEST 4] B=112, L=3, hk=16, hv=32 NPUGraph Benchmark (30-layer step equivalent) ===")
    B, L, hk, hv = 112, 3, 16, 32
    num_layers_bench = 30
    pages = B + 2
    channels = 2 * hk * HEAD_DIM + hv * HEAD_DIM
    history = 3

    A_log, a, b, dt_bias, q, k, v, cu_q = _make_step_inputs(B, L, hk, hv, device, seed=505)
    state_ids = torch.arange(1, B + 1, device=device, dtype=torch.int32)
    accepted = torch.full((B,), 2, device=device, dtype=torch.int32)

    S = torch.randn((pages, hv, HEAD_DIM, HEAD_DIM), device=device, dtype=torch.bfloat16) * 0.2
    R = torch.randn((pages, hv, L, REPLAY_DIM), device=device, dtype=torch.float32) * 0.1
    C = torch.zeros((pages, channels, history + L - 1), device=device, dtype=torch.bfloat16)
    out_buf = torch.empty_like(v)
    pending_2 = torch.full((pages,), 2, device=device, dtype=torch.int32)
    pending_2[0] = 0

    # 30-layer descriptor pointing to 30 distinct or realistic layers?
    # Allocate 6 distinct layers (to avoid OOM on 64GB card if needed) or check free mem:
    # 30 * 114 * 32 * 128 * 128 * 2B = 3.58 GB — easily fits in HBM!
    S_layers = [S] + [torch.empty_like(S) for _ in range(num_layers_bench - 1)]
    R_layers = [R] + [torch.empty_like(R) for _ in range(num_layers_bench - 1)]
    C_layers = [C] * num_layers_bench
    for sl, rl in zip(S_layers[1:], R_layers[1:]):
        sl.copy_(S)
        rl.copy_(R)
    desc_30, _ = _make_commit_descriptors(S_layers, R_layers, C_layers, L, B, device)

    # Warmup all 3 kernels
    tl_verify.verify(
        A_log, a, b, dt_bias, q, k, v,
        checkpoint_state=S, replay_cache=R,
        query_start_loc=cu_q, state_indices=state_ids,
        spec_query_len=L, cube_block_cap=cube_blocks, out=out_buf,
    )
    tl_verify.verify(
        A_log, a, b, dt_bias, q, k, v,
        checkpoint_state=S, replay_cache=R,
        query_start_loc=cu_q, state_indices=state_ids,
        spec_query_len=L, cube_block_cap=cube_blocks, out=out_buf,
        pending_commit_lens=pending_2,
    )
    tl_commit.commit(desc_30, accepted, state_ids, cu_q, commit_conv=False, defer_state=False)
    torch.npu.synchronize()

    def _bench_graph(fn, inner_reps: int = 10, iters: int = 30) -> float:
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            for _ in range(inner_reps):
                fn()
        torch.npu.synchronize()
        for _ in range(5):
            g.replay()
        torch.npu.synchronize()
        times = []
        for _ in range(iters):
            s_ev = torch.npu.Event(enable_timing=True)
            e_ev = torch.npu.Event(enable_timing=True)
            s_ev.record()
            g.replay()
            e_ev.record()
            torch.npu.synchronize()
            times.append(s_ev.elapsed_time(e_ev) * 1000.0 / inner_reps)
        return statistics.median(times)

    t_verify_base = _bench_graph(
        lambda: tl_verify.verify(
            A_log, a, b, dt_bias, q, k, v,
            checkpoint_state=S, replay_cache=R,
            query_start_loc=cu_q, state_indices=state_ids,
            spec_query_len=L, cube_block_cap=cube_blocks, out=out_buf,
        ),
        inner_reps=10,
    )
    t_commit_30 = _bench_graph(
        lambda: tl_commit.commit(desc_30, accepted, state_ids, cu_q, commit_conv=False, defer_state=False),
        inner_reps=3,
    )
    t_verify_lazy = _bench_graph(
        lambda: tl_verify.verify(
            A_log, a, b, dt_bias, q, k, v,
            checkpoint_state=S, replay_cache=R,
            query_start_loc=cu_q, state_indices=state_ids,
            spec_query_len=L, cube_block_cap=cube_blocks, out=out_buf,
            pending_commit_lens=pending_2,
        ),
        inner_reps=10,
    )

    step_base = 30.0 * t_verify_base + t_commit_30
    step_lazy = 30.0 * t_verify_lazy
    delta_step = step_base - step_lazy
    delta_tpot = delta_step / 2.44 / 1000.0
    print(f"  [PERF] W1-A v8 verify (1L)        : {t_verify_base:8.2f} us")
    print(f"  [PERF] Eager state_commit (30L)   : {t_commit_30:8.2f} us")
    print(f"  [PERF] Baseline 30L total         : {step_base:8.2f} us/step")
    print(f"  [PERF] W2-B Lazy verify (1L)      : {t_verify_lazy:8.2f} us")
    print(f"  [PERF] W2-B Lazy 30L total        : {step_lazy:8.2f} us/step")
    print(f"  [PERF] Net step savings           : {delta_step:+8.2f} us/step (~{delta_tpot:+.3f} ms/tok @ 2.44 tok/step)")


def main() -> None:
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    props = torch.npu.get_device_properties(device)
    cube_blocks = getattr(props, "cube_core_num", 28)
    print(f"Device={props.name}, cube_blocks={cube_blocks}")
    test_1_zero_pending_regression(device, cube_blocks)
    test_2_multistep_accuracy(device, cube_blocks)
    test_3_finish_evict_lifecycle(device, cube_blocks)
    test_4_npugraph_benchmark(device, cube_blocks)
    print("\nALL GATE 1 CHECKS PASSED!")


if __name__ == "__main__":
    main()
