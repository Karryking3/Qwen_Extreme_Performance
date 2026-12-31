#!/usr/bin/env python3
"""W1-A standalone microbenchmark & elementwise accuracy verification for gdn_recoverssm_verify_chunked.

Run inside container `cc_qwen4_35b_rc_1225_rsi` on an idle Ascend 950DT NPU (e.g. ASCEND_RT_VISIBLE_DEVICES=3):
    python3 bench_verify_w1a.py --device npu:0 --iters 200
"""

from __future__ import annotations

import argparse
import math
import statistics

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from vllm_ascend.ops.tilelang.gdn_recoverssm.verify import verify


def fp64_reference(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    checkpoint: torch.Tensor,
    offsets: list[int],
    page_ids: list[int],
    window: int,
    *,
    normalize: bool = True,
    scale: float | None = None,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 reference matching docs/gdn_recoverssm.md."""
    _, T_len, hk, D = q.shape
    hv = v.shape[2]
    ratio = hv // hk
    scale_val = (D**-0.5) if scale is None else float(scale)

    A_f = A_log.detach().cpu().to(torch.float64)
    a_f = a.detach().cpu().reshape(T_len, hv).to(torch.float64)
    b_f = b.detach().cpu().reshape(T_len, hv).to(torch.float64)
    bias_f = dt_bias.detach().cpu().to(torch.float64)
    q_f = q.detach().cpu()[0].to(torch.float64)
    k_f = k.detach().cpu()[0].to(torch.float64)
    v_f = v.detach().cpu()[0].to(torch.float64)
    S_f = checkpoint.detach().cpu().to(torch.float64)
    pages = S_f.shape[0]

    out = torch.zeros((1, T_len, hv, D), dtype=torch.float64)
    replay = torch.zeros((pages, hv, window, 2 * D + 1), dtype=torch.float64)

    for r_idx, page in enumerate(page_ids):
        begin, end = offsets[r_idx], offsets[r_idx + 1]
        if begin >= end:
            continue
        if page <= 0 or page >= pages:
            out[0, begin:end] = 0.0
            continue
        state = S_f[page].clone()  # [hv, D, D]
        for pos, tok in enumerate(range(begin, end)):
            for h in range(hv):
                kh = h // ratio
                q_vec = q_f[tok, kh]
                k_vec = k_f[tok, kh]
                v_vec = v_f[tok, h]
                if normalize:
                    k_hat = k_vec / math.sqrt(float((k_vec * k_vec).sum()) + eps)
                    q_hat = q_vec / math.sqrt(float((q_vec * q_vec).sum()) + eps)
                else:
                    k_hat = k_vec
                    q_hat = q_vec
                gi = a_f[tok, h] + bias_f[h]
                sp = F.softplus(gi, beta=softplus_beta, threshold=softplus_threshold)
                g = math.exp(-math.exp(float(A_f[h])) * float(sp))
                beta = 1.0 / (1.0 + math.exp(-float(b_f[tok, h])))
                pred = g * (state[h] @ k_hat)
                delta = beta * (v_vec - pred)
                state[h] = g * state[h] + torch.outer(delta, k_hat)
                out[0, tok, h] = scale_val * (state[h] @ q_hat)
                replay[page, h, pos, :D] = delta
                replay[page, h, pos, D : 2 * D] = k_hat
                replay[page, h, pos, 2 * D] = g
    return out.to(torch.bfloat16), replay.to(torch.float32)


def make_inputs(device: torch.device, tokens: int, hk: int, hv: int, packed: bool = True, seed: int = 20261228):
    torch.manual_seed(seed)
    D = 128
    if packed:
        qkv = torch.randn((tokens, (2 * hk + hv) * D), device=device, dtype=torch.bfloat16) * 0.05
        q_raw, k_raw, v_raw = qkv.split((hk * D, hk * D, hv * D), dim=-1)
        q = q_raw.view(1, tokens, hk, D)
        k = k_raw.view(1, tokens, hk, D)
        v = v_raw.view(1, tokens, hv, D)
    else:
        q = torch.randn((1, tokens, hk, D), device=device, dtype=torch.bfloat16) * 0.05
        k = torch.randn((1, tokens, hk, D), device=device, dtype=torch.bfloat16) * 0.05
        v = torch.randn((1, tokens, hv, D), device=device, dtype=torch.bfloat16) * 0.05
    A_log = torch.randn(hv, device=device, dtype=torch.float32) * 0.2
    a = torch.randn((tokens, hv), device=device, dtype=torch.bfloat16) * 0.3
    b = torch.randn((tokens, hv), device=device, dtype=torch.bfloat16) * 0.3
    dt_bias = torch.randn(hv, device=device, dtype=torch.float32) * 0.1
    return A_log, a, b, dt_bias, q, k, v


def check_accuracy(device: torch.device) -> None:
    print("=== [1/2] Elementwise Accuracy & Edge-Case Verification ===")
    cases = [
        # (name, batch, hk, hv, window, packed, offsets, page_ids)
        ("qwen4_d_packed_L3_B16", 16, 16, 32, 3, True, [3 * i for i in range(17)], list(range(1, 17))),
        ("qwen4_d_contig_L3_B16", 16, 16, 32, 3, False, [3 * i for i in range(17)], list(range(1, 17))),
        ("padded_mixed_L4", 4, 8, 24, 4, True, [0, 4, 4, 6, 7], [2, 0, 3, 1]),
        ("short_window_L2", 6, 16, 32, 2, True, [0, 2, 3, 5, 5, 7, 9], [1, 2, 3, 0, 4, 5]),
    ]
    for name, batch, hk, hv, window, packed, offsets, page_ids in cases:
        tokens = batch * window
        pages = max(page_ids) + 2
        A_log, a, b, dt_bias, q, k, v = make_inputs(device, tokens, hk, hv, packed=packed)
        checkpoint = torch.randn((pages, hv, 128, 128), device=device, dtype=torch.bfloat16) * 0.02
        ckpt_orig = checkpoint.clone()
        replay = torch.full((pages, hv, window, 257), -7.0, device=device, dtype=torch.float32)
        out = torch.full((1, tokens, hv, 128), 13.0, device=device, dtype=torch.bfloat16)

        ref_out, ref_replay = fp64_reference(
            A_log, a, b, dt_bias, q, k, v, checkpoint, offsets, page_ids, window
        )
        verify(
            A_log,
            a,
            b,
            dt_bias,
            q,
            k,
            v,
            checkpoint_state=checkpoint,
            replay_cache=replay,
            query_start_loc=torch.tensor(offsets, device=device, dtype=torch.int32),
            state_indices=torch.tensor(page_ids, device=device, dtype=torch.int32),
            spec_query_len=window,
            out=out,
        )
        torch.npu.synchronize()

        active = offsets[-1]
        out_cpu = out[:, :active].cpu().float()
        ref_cpu = ref_out[:, :active].float()
        max_out_diff = (out_cpu - ref_cpu).abs().max().item()
        torch.testing.assert_close(out_cpu, ref_cpu, atol=8e-3, rtol=8e-3)
        if active < tokens:
            assert (out[:, active:] == 13.0).all(), f"{name}: padding tokens modified!"
        torch.testing.assert_close(checkpoint, ckpt_orig, atol=0, rtol=0)

        max_r_diff = 0.0
        for r_idx, page in enumerate(page_ids):
            span = offsets[r_idx + 1] - offsets[r_idx]
            if page > 0 and span > 0:
                got_r = replay[page, :, :span].cpu()
                exp_r = ref_replay[page, :, :span]
                max_r_diff = max(max_r_diff, (got_r - exp_r).abs().max().item())
                torch.testing.assert_close(got_r, exp_r, atol=2e-4, rtol=2e-4)
        # Verify page 0 replay was untouched
        assert (replay[0] == -7.0).all(), f"{name}: page 0 replay modified!"
        print(f"  [PASS] {name:24s} max_out_abs={max_out_diff:.6f}  max_replay_abs={max_r_diff:.6f}")


def bench_qwen4_d(device: torch.device, batch: int, window: int, hk: int, hv: int, warmup: int, iters: int) -> None:
    print(f"\n=== [2/2] Microbenchmark: B={batch}, L={window}, hk={hk}, hv={hv}, D=128 ===")
    tokens = batch * window
    pages = batch + 2
    offsets = torch.arange(0, tokens + 1, window, device=device, dtype=torch.int32)
    page_ids = torch.arange(1, batch + 1, device=device, dtype=torch.int32)
    checkpoint = torch.randn((pages, hv, 128, 128), device=device, dtype=torch.bfloat16) * 0.02
    replay = torch.zeros((pages, hv, window, 257), device=device, dtype=torch.float32)

    # Theoretical HBM traffic per layer: S_read + Q_read + K_read + V_read + Out_write + R_write
    bytes_s = batch * hv * 128 * 128 * 2
    bytes_qk = 2 * tokens * hk * 128 * 2
    bytes_vo = 2 * tokens * hv * 128 * 2
    bytes_r = batch * hv * window * 257 * 4
    total_bytes = bytes_s + bytes_qk + bytes_vo + bytes_r

    for packed in (True, False):
        tag = "packed_qkv" if packed else "contig_qkv"
        A_log, a, b, dt_bias, q, k, v = make_inputs(device, tokens, hk, hv, packed=packed)
        out = torch.empty((1, tokens, hv, 128), device=device, dtype=torch.bfloat16)

        props_w = torch.npu.get_device_properties(device)
        cube_blocks_w = int(getattr(props_w, "cube_core_num", 0) or 0) or 32
        for _ in range(warmup):
            verify(
                A_log, a, b, dt_bias, q, k, v,
                checkpoint_state=checkpoint,
                replay_cache=replay,
                query_start_loc=offsets,
                state_indices=page_ids,
                spec_query_len=window,
                cube_block_cap=cube_blocks_w,
                out=out,
            )
        torch.npu.synchronize()

        # Measure pure NPU kernel latency (batched back-to-back chunked_kernel launches,
        # excluding Python prepare() CPU dispatch overhead, matching op_statistic.csv / ACLGraph).
        import vllm_ascend.ops.tilelang.gdn_recoverssm.verify as verify_mod
        from vllm_ascend.ops.tilelang.gdn_recoverssm._jit import device_index_for, flatten_strided
        from vllm_ascend.ops.tilelang.gdn_recoverssm import DEFAULT_CUBE_BLOCKS, HEAD_DIM

        props = torch.npu.get_device_properties(device)
        cube_blocks = int(getattr(props, "cube_core_num", 0) or 0) or DEFAULT_CUBE_BLOCKS

        out_buf, config, inputs = verify_mod.prepare(
            A_log, a, b, dt_bias, q, k, v,
            checkpoint_state=checkpoint,
            replay_cache=replay,
            query_start_loc=offsets,
            state_indices=page_ids,
            spec_query_len=window,
            out=out,
        )
        desc, rows_i, hk_i, hv_i, pages_i, win_i, norm_i, scale_i, sp_b, sp_t = config
        al, ga, gb, bias, qs, ks, vs, ss0, rs, off_d, ids_d, os_d = desc
        ckey = verify_mod.ChunkedVerifyKey(
            al[2], bias[2], off_d[2], ids_d[2],
            al[1], ga[1], gb[1], bias[1], qs[1], ks[1], vs[1], ss0[1], rs[1], off_d[1], ids_d[1], os_d[1],
            hk_i, hv_i, win_i, cube_blocks, norm_i, scale_i, sp_b, sp_t,
        )
        dev_idx = device_index_for(out_buf)
        ckernel = verify_mod._default_chunked_kernel(dev_idx)
        flat_t = tuple(t if i in (4, 5) else flatten_strided(t) for i, t in enumerate(inputs))
        if hasattr(verify_mod, "_verify_workspace"):
            proj_ws, gram_ws = verify_mod._verify_workspace(dev_idx, cube_blocks, (hv_i // hk_i) * HEAD_DIM)
            k_tensors = (*flat_t[:7], flat_t[7].reshape(-1, HEAD_DIM), *flat_t[8:], proj_ws, gram_ws)
        else:
            k_tensors = (*flat_t[:7], flat_t[7].reshape(-1, HEAD_DIM), *flat_t[8:])

        batch_reps = 50
        n_batches = max(5, iters // batch_reps)
        for _ in range(5):
            ckernel(ckey, k_tensors, rows_i, pages_i)
        torch.npu.synchronize()

        kernel_us: list[float] = []
        for _ in range(n_batches):
            e0 = torch.npu.Event(enable_timing=True)
            e1 = torch.npu.Event(enable_timing=True)
            e0.record()
            for _ in range(batch_reps):
                ckernel(ckey, k_tensors, rows_i, pages_i)
            e1.record()
            torch.npu.synchronize()
            kernel_us.append((e0.elapsed_time(e1) * 1000.0) / batch_reps)

        kernel_us.sort()
        k_p50 = kernel_us[len(kernel_us) // 2]
        k_mean = statistics.mean(kernel_us)
        bw_tbs = (total_bytes / (k_p50 * 1e-6)) / 1e12
        gate = "PASS (<=105 us)" if k_p50 <= 105.0 else "MISS (>105 us)"
        print(
            f"  [{tag:10s}] pure_kernel p50={k_p50:6.2f} us | mean={k_mean:6.2f} us | "
            f"eff_BW={bw_tbs:.2f} TB/s ({total_bytes / 1e6:.1f} MB) | {gate}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--batch", type=int, default=112)
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--hk", type=int, default=16)
    parser.add_argument("--hv", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.npu.set_device(device)
    check_accuracy(device)
    bench_qwen4_d(device, args.batch, args.window, args.hk, args.hv, args.warmup, args.iters)


if __name__ == "__main__":
    main()
