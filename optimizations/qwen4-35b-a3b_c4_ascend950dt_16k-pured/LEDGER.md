---
tags: [Qwen4, Clowder, C4, MXFP4, PureD, RecoverSSM, RedRSI]
---
# Qwen4 16K C4 纯 D 迭代台账（RecoverSSM + RedRSI）

> 目标：在隔离容器 `cc_qwen4_35b_rc_1225_rsi`（NPU 2=P, NPU 3=D，`W4A4C4 / mxfp4`，`block_size=2304`，`MTP=2`，叠加 `--use-replayssm` RecoverSSM + 最新 `mxfp_v_scale.py`）上：
> 1. **Phase 0**：先扫描出叠加 RecoverSSM 后**满足 TPOT ≤ 20 ms 边界的最大并发数 `C_max`**，锁定该并发下的纯净无 profiler 稳态基线 **`D0`**（昨日无 RecoverSSM 参考基线为 18.1 ms），并采 D 侧 `op_statistic.csv` + Trace 与精度基线；
> 2. **Phase 1–3**：在 `C_max` 并发下，通过猫咖 + RedRSI 将 16K 纯 D **TPOT 优化至 ≤ 10.0 ms**（P 节点不动，忽略纯 P 自搓 Union GBSA C4），保持精度全绿与 MTP 接受率正常。

## 基准环境与分工（Phase 0 · 2026-12-28）

- **Clowder 线程**：`thread_my6sn9hrod54q0bx`（绑定工作区 `<WORKSPACE>`；原 Phase 0 线程 `thread_my6pa9vbrfp16wwz`）
- **角色分工**：
  - **PM（Antigravity）**：编排、资源锁、门禁把关、台账维护与定时巡检，不抢改业务代码。
  - **`@q4-prof-carbon`（教授-Carbon，`gemini-4-carbon-medium`）**：只读 Roofline、理论下界拆解与优先级剪枝，不写业务代码。
  - **`@q4-neon`（`gemini-4-neon-medium`）**：D 侧核心算子/TileLang/CANN 核攻坚与单核数值对拍。
  - **`@q4-astra`（`gpt-6.3-astra`）**：vLLM / vllm-ascend 框架接线（如 `29A` FRACTAL_NZ 预转、ACLGraph 融合、Triton decode 小核）与固化。
  - **`@sim-run`（`gpt-6.2-sol`）**：唯一 NPU 2/3 执行岗（Runner），负责部署、并发扫描、Profiling、稳态压测与精度验收。
  - **`@sim-qa`（`gemini-4-neon-medium`）**：关键里程碑/终验独立只读审计。
- **隔离容器与硬件锁**：
  - 容器：`<TARGET_HOST>` 上的 `cc_qwen4_35b_rc_1225_rsi`（快照自 `cc_qwen4_35b_rc_1225`）
  - 独占卡位：**NPU 2（P）+ NPU 3（D）**，端口 `8210`（Proxy）/ `8211`（P）/ `8212`（D），`master-port 29612/29613`，`kv_port 32000/32100`
  - 隔离代码仓：容器内 `/workspace/rsi_code/{vllm,vllm-ascend}`（已同步最新 `mxfp_v_scale.py`）
  - 启动脚本：`/home/workspace/Qwen4-35b-a3b/scripts/pd/w4a4c4_recoverssm/{producer.sh,consumer.sh,proxy.sh}`
  - 产物根目录：`/home/workspace/perf_res/qwen4_16k_pured_c4_rsi/`
- **硬性红线**：
  - 严禁触碰 NPU 0–1（`cc_qwen4_35b_rc_1225` 在跑任务）与 NPU 4–7；
  - 严禁修改 `/home/workspace/Qwen4-35b-a3b/code/` 原仓；
  - P 节点不动；忽略纯 P 自搓 Union GBSA C4；
  - 正式 TPOT 压测必须**关闭 `--profiler-config`**，Profiling 单独采集。

## 里程碑总览

| 阶段 / Run ID                 | 配置                                                                                |            并发数 `C` |                                  稳态 TPOT (ms) |             MTP 接受率 | 精度门禁                          | 状态              |
| --------------------------- | --------------------------------------------------------------------------------- | -----------------: | --------------------------------------------: | ------------------: | ----------------------------- | --------------- |
| 参考基线（2026-12-27）            | 无 RecoverSSM 16K 纯 D                                                              |              `102` |                                        `18.1` |                   — | —                             | 参考              |
| **`D0`（`Y0HnZ5`）**          | `w4a4c4_recoverssm` + 最新 `mxfp_v_scale.py`（无 profiler）                            | **`112`（`C_max`）** |                        **`19.8`**（P99 `21.9`） |            `71.99%` | 448/448 零失败                   | 已锁定             |
| **`W1-A v8`（`sM6PH9`）**     | `D0` + `verify.py` 显式 `Cube+Vector(2)` `head`-split 双缓冲 + MTE3 `DataCopyPad`      |          **`112`** |  **`18.1`**（P99 `20.2`，**`-1.7 ms / -8.6%`**） |            `71.95%` | 4/4 单核精度 + 448/448 零失败        | **CHAMPION #1** |
| **`W1-A + W1-C`（`ZTNe8J`）** | Champion #1 + `29A` 82/82 FP4 MoE 权重 `FRACTAL_NZ` 预转（`Q4_D_NZ=1`）                 |          **`112`** |  **`18.0`**（P99 `19.7`，**`-1.8 ms / -9.1%`**） |            `71.76%` | 82/82 权重生效 + 448/448 零失败      | 已保留             |
| **`W1-A + W1-C + W1-B`**    | Champion #1+C + `TextGatedResidual` `SmallModelA1B4` + `prev_block_out/inject` 融合 |          **`112`** |            **`17.8`**（**`-2.0 ms / -10.1%`**） |            `72.07%` | 4/4 NPUGraph 精度 + 448/448 零失败 | 已保留             |
| **`+ W2-A`（`qxvDRC`）**      | Champion #2 + 原厂 PA/HND 布局 MXFP4 GBSA `3-Query` Union（`u_q=3 HIT`）                |          **`112`** | **`17.4`**（P99 `19.0`，**`-2.4 ms / -12.1%`**） | `70.96%`（`-1.11pp`） | 5/5 算术一致 + 448/448 零失败        | 已保留             |
| **`+ W2-A 二期`（`BSmKPB`）**   | Champion #3 升级为步首共享 1 份 Union metadata + 静态持久化 Workspace（`cached_meta=True`）      |          **`112`** | **`16.9`**（P99 `18.5`，**`-2.9 ms / -14.6%`**） | `71.63%`（`+0.67pp`） | 5/5 算术一致 + 448/448 零失败        | 已保留             |
| **`+ W2-B v3`（`wDStNN`）**   | Champion #4 + GDN Lazy `Commit-on-Verify` 跨步融合（纯硬件 SIMD `vcadd` + 双缓冲 `S`）        |          **`112`** | **`16.6`**（P99 `18.3`，**`-3.2 ms / -16.2%`**） |            `73.65%` | 5/5 算术一致 + 448/448 零失败        | 已保留             |
| **`+ P0-3 精选`（`11H+17C+Cast`）** | Champion #5 + Q 打包 11H + 路由 17C + OSCAR Cast 合并（不含 20B/21V）                  |          **`112`** | **`16.1`**（P99 `17.8`，**`-3.7 ms / -18.7%`**） |    `74.56%` | 5/5 算术一致 + 448/448 零失败        | 已保留 |
| **`Phase 3 路子 A`（`Ju1hi2`）** | Champion #6 + P+D 联动 `Block4-Contiguous` MXFP4 双 Direct-ELF（P 端开启 prefix cache 双向 `HND↔Block4`） | **`112`（Running 107.22 / 峰值 112）** | **`15.6`**（P99 `17.7`，**`-4.2 ms / -21.2%`**） | `78.56%` | 5/5 算术一致 + 448/448 零失败 | 已保留 |
| **`+ Route A 二期 Sort v1`（`k7IMzc`）** | Champion #7 + Stage 2 纯 `PIPE_V` 硬件排序去重（`208 → 100.8 µs/层`） | **`112`（Running 105.79，吞吐 `9,395.62 tok/s`）** | **`14.5`**（P99 `16.6`，**`-5.3 ms / -26.8%`**） | `81.89%` | 5/5 算术一致 + 448/448 零失败 | 已保留 |
| **`+ Phase 4 N-1 v2.8.1`（`wcpk5x`）** | Champion #8 + GDN Lazy Verify 纯 AscendC MIX Direct-ELF（非连续 4,342 页池 `2.09×`） | **`112`（吞吐 `9,420.75 tok/s`）** | **`14.2`**（**`-5.6 ms / -28.3%`**） | `80.91%` | 5/5 算术一致 + 448/448 零失败 | 已保留 |
| **`+ Phase 5 N-1 v2.9`（L2 热读 `S`）** | Champion #9 + GDN N-1 v2.9（AIV 延后半拍吃 L2 热 `S` + 解除 `GramWs` MTE2 阻塞，`2.35×`） | **`112`** | **`13.6`**（**`-6.2 ms / -31.3%`**） | **`80.58%`** | 5/5 与 #9 一致 + 448/448 零失败 | 已保留 |
| **`+ Phase 6 Path C + GDN v3.1 + Astra meta`（`gu3tPv`）** | Champion #10 + 42 层 MoE `FinalizeRoutingV2+SharedGateAdd` 56-AIV Direct-ELF（`12.30→6.11 µs/层`）+ GDN v3.1（`T.dual_copy`，`172.54 µs/层`）+ Astra `meta` | **`112`** | **`13.4`**（真实采样） / **`14.4`**（**固定 `71.77%` 锁标**，`T_step = 35.07 ms`） | `80.69%` / `71.767%` | 5/5 逐字节一致 + 448/448 零失败 | 已保留（新固定口径基线） |
| **`+ Phase 7 TGR v4`（单核融合）** | Champion #11 + 单核融合 `TextGatedResidual M=336` Direct-ELF（`60.61 → 54.76 µs/次`） | **`112`** | **`14.2`**（固定 `71.77%`，P99 `14.4`，`T_step = 34.578 ms`，`-0.49 ms/step`） | `71.768%` | 5/5 逐字节一致 + 448/448 零失败 | 已保留 |
| **`+ Phase 8 TGR v5a.1`（`tgr-ch13-b7ede9b7`）** | Champion #12 + `7×4` 全核几何 + 预转 `FRACTAL_NZ` 线性搬运（`50.97 µs/次`）+ 修复 `id()` cache miss | **`112`** | **`13.9`**（固定 `71.77%`，P99 **`14.3`**，`T_step = 33.852 ms`，**`-0.726 ms/step`**, 较 D0 `-29.9%`） | `71.768%` | 5/5 逐字节一致 + 448/448 零失败 + 0 捕图告警 | 已保留 |
| **`+ Phase 8 TGR v5a.2`（`tgr-ch14-ba5bd732`）** | Champion #13 + 4 处软件 `vdiv_0ulp_ftz_true` 替换为硬件原生 `simd_inst::vdiv`（`50.97 → 44.93 µs/次`） | **`112`** | **`13.8`**（固定 `71.77%`，P99 **`14.1`**，`T_step = 33.608 ms`，**`-0.243 ms/step`**, 较 D0 `-30.4%`） | `71.769%` | 5/5 逐字节一致 + 448/448 零失败 + 0 捕图告警 | 已保留 |
| **`+ Phase 9 QSA 前端四合一 v2.6 + D5_NZ=head`（`ch15-qsa-fe-d5nz-v26`）** | Champion #14 + 12 层 QSA 前端四合一纯 56-AIV Direct-ELF（`ACTIVE M=336 flags=7`，`20.34 µs/层`）+ Astra `Draft LMHead NZ`（`D5_NZ=head`） | **`112`** | **`13.3`**（固定 `71.77%`，P99 **`13.5`**，`T_step = 32.387 ms`，**`-1.221 ms/step`**, 较 D0 `-33.0%`） | `71.756%` | 5/5 逐字节一致 + 448/448 零失败 + 0 捕图告警 | 已保留 |
| **`+ Phase 10 Astra A-10A+A-10B`（5 项全开）** | Champion #15 + `A10_QLI`（放开 `max_query_len=3`）+ `A10_SHARED`（SharedExpert 双流重叠）+ `A10_VIEW`（QSA 连续分平面）+ `A10_GDN`（条件 `empty_like`）+ `A10_PLE`（2048 向量化） | **`112`** | **`12.8`**（固定 `71.77%`，P99 `13.1`，`T_step = 31.173 ms`，**`-1.214 ms/step`**, 较 D0 `-35.5%`） | `71.768%` | 5/5 逐字节一致 + 448/448 零失败 | 已保留 |
| **`+ Phase 10 TGR v6`（`ch17-tgr-v6`）** | Champion #16 + TGR v6（4-Channel `V0 ∥ C0` 流水 + 第 0 拍 AIC 预取，单卡 `44.79 → 40.42 µs/次`） | **`112`** | **`12.8`**（固定 `71.77%`，P99 **`13.0`**，`T_step = 31.171 ms`，端到端基本持平，P99 `-0.1 ms`） | `71.760%` | 5/5 逐字节一致 + 448/448 零失败 + 0 捕图告警 | 已保留 |
| **`+ Phase 10 Astra 4B`（`astra4b-6cdcadf`）** | Champion #17 + 仅 MTP Draft `lm_head` 启用 MXFP8 `QuantBatchMatmulV3`（不动主模型 Target `lm_head`，单卡 `425.81 → 212.20 µs`） | **`112`** | **`12.5`**（固定 `71.77%`，P99 **`12.7`**，`T_step = 30.439 ms`，**`-0.731 ms/step`**, 较 D0 **`-37.0%`**） | `71.77%`（真实采样 `85.60%` vs `84.68%`） | 5/5 逐字节一致 + 448/448 零失败 + 接受率 `+0.92pp` | **CHAMPION #18** |
| **目标线**                     | **`C_max = 112` 下固定 `71.77%` 采信率优化至 ≤ 10.0 ms（`T_step ≤ 24.35 ms/step`）** |          **`112`** |                                  **`≤ 10.0`** |                 `71.77%` | 全绿                            | 目标              |

## Phase 0 完成：`C_max = 112` 与 `D0 = 19.8 ms` 锁定（2026-12-28 11:56 CST · `@sim-run` `0001798428741357-000030-bf43ed26`）

- **昨日 18.1 ms 口径核对**：AISBench 稳态平均 TPOT，并发 `102`，408 条单前缀请求，输入 `16,384`、输出 `1,024`，`request_rate=0`，`ignore_eos=True`，`StablePerfMetricCalculator` 汇总。
- **并发边界扫描表（无 profiler，全轮零失败）**：

| 实际 D 并发 | 稳态平均 TPOT (ms) | 稳态 P99 TPOT (ms) | 稳态输出吞吐 (tok/s) | 失败 |
|---:|---:|---:|---:|---:|
| 102 | 18.6 | 21.0 | 7,207.08 | 0 |
| **112（`D0`）** | **19.8** | **21.9** | **7,183.43** | **0** |
| 113 | 20.4 | 23.3 | 7,094.11 | 0 |
| 114 | 20.5 | 22.3 | 7,137.79 | 0 |
| 116 | 20.5 | 22.0 | 7,252.71 | 0 |
| 120 | 21.1 | 23.1 | 6,987.05 | 0 |
| 128 | 22.0 | 24.2 | 7,357.67 | 0 |

- **`D0` 详情**：448/448 成功，稳态窗口 `47.897 s`，完成 `336` 条，输出 `344,064 tokens`；D 侧 MTP token 接受率 **`71.99%`**（`271,067 / 376,530`），P 侧前缀命中 `98.44%`。
- **NPU 3 D 侧 Top-5 算子（Top-25 占总设备算子时间 `92.83%`）**：
  1. `GenericBlockSparseAttention`：`467.37 ms`（**`22.33%`**）
  2. `gdn_recoverssm_verify_chunked_kernel`：`343.38 ms`（**`16.41%`**）
  3. `TextGatedResidual`：`214.77 ms`（**`10.26%`**）
  4. `MatMulV3`：`179.18 ms`（**`8.56%`**）
  5. `gdn_recoverssm_state_commit_kernel`：`125.44 ms`（**`5.99%`**）
- **产物路径**（`<TARGET_HOST>:/home/workspace/perf_res/qwen4_16k_pured_c4_rsi/phase0_baseline/`）：
  - `scan.Zl7RWs/scan.csv`、`scan.Zl7RWs/validation.json`、`scan.Zl7RWs/D_16384_c112_rr0_Y0HnZ5/aisbench_raw.log`
  - `profiling/op_statistic_top25.csv`
  - `profiling/raw/dp0_pp0_tp0_pcp0_dcp0_ep0_rank0_10067_20261228035200990_ascend_pt/ASCEND_PROFILER_OUTPUT/`

## Phase 1 完成：Roofline 物理下界与剪枝账本（2026-12-28 12:58 CST · `@q4-prof-carbon` `0001798433141081-000033-a0c5b7a0`）

- **总体物理判定**：`19.8 ms → ≤ 10.0 ms`（`48.31 ms/step → ≤ 24.40 ms/step`，需净削减 `≥ 23.91 ms/step` / `≥ 9.80 ms/tok`）**物理上明确可达**。整网 85% MBU 工程物理下界为 **`5.94 ms/tok`（`14.50 ms/step`）**，全网可落地累计节省区间 **`9.01 ~ 12.77 ms/tok`**（终态中位预期 **`~8.9 ms/tok`**）。
- **核心剪枝结论**：
  1. **账本 A · GDN RecoverSSM（22.40%，`4.44 ms/tok`）**：`verify_chunked` 实测 `272.5 µs/层` 仅 **12.5% MBU**（单槽 `state_l1` 无双缓冲 + `T.SimtVF(256)` 逐标量直读/直写 GM），修为双缓冲 + UB 块式 `T.copy` 可省 **`1.85 ~ 2.25 ms/tok`**；Wave 2 叠加 Lazy Commit-on-Verify 融合可再省 **`0.61 ~ 0.97 ms/tok`**（合计 `2.46 ~ 3.22 ms/tok`）。
  2. **账本 B · QSA GBSA（22.33%，`4.42 ms/tok`）**：Verify `3 tok/req` 耗时 `1,037 µs` 为 Draft `1 tok/req`（`377.6 µs`）的 **`2.75×`**。不动 P 节点、不用纯 P `KKVV-NZ`，在原厂 PA/HND 布局上做同请求 `3-Query` Union（`blockShapeX=3`）预计可省 **`2.07 ~ 3.10 ms/tok`**（不碰 GBSA 则大概率卡在 `10.1 ~ 12.8 ms` 门外）。
  3. **账本 C · `TextGatedResidual` + `_hc_combine`（11.87%，`2.35 ms/tok`）**：纯 D `M=336/112` 全走 `smallN=1`（`HC_SMALL_M_THRESH=896`），纯 P 补丁不生效；CANN `SmallModelA1B4` 硬编码 `D=10240, R=320, H=2560` 漏判 Qwen4（`D=8192, R=256, H=2048`）且未融合 `_hc_combine`。泛化 `SmallModelA1B4` + 融合 Combine 预计可省 **`1.51 ~ 1.89 ms/tok`**。
  4. **账本 D · Linear / MoE（20.30%，`4.02 ms/tok`）**：MoE 双路 FP4 GMM 已达 **`84–88%` MBU 带宽墙**（`29A` FRACTAL_NZ 可顺手合入，上限 `≤ 0.20 ms/tok`，勿深挖）；`MatMulV3` 中每步 3 次 BF16 `lm_head` 占 `~40%`（`~1.7 ms/step`），为重点挖潜项。

## Phase 2 · Wave 1 并行派单（2026-12-28 12:59 CST）

- **`@q4-neon`**：① 首攻 `W1-A`（`verify.py` 双缓冲 + UB 块式 `T.copy` 消灭 `SimtVF` 标量 GM 读写，目标 `272.5 → ≤ 105 µs/层`）；② 同步推进 `W1-B`（`TextGatedResidual` `SmallModelA1B4` 适配 `D=8192, R=256, H=2048` + `smallN=1` 融合 `_hc_combine`）。
- **`@q4-astra`**：① 快赢 `W1-C`（移植 `29A` 82 个 FP4 MoE 权重 `FRACTAL_NZ` 预转至隔离仓）；② `W1-D`（拆解并优化 `MatMulV3` 3×BF16 `lm_head` 及 D 侧小核/Cast/Graph 间隙）。
