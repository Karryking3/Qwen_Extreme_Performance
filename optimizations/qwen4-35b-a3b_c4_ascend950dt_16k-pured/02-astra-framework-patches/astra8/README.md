# Phase 8 Top-2 单变量候选

在 Mac 隔离仓 experiments/astra8 运行 python3 out/verify.py。基底由 86f638ed2、路径 C apply_moe_c_wiring.py 与固定采信率 4e91277 合成，未取得完整 gu3tPv、TGR v4 与 #13 在线工作树。只在执行岗隔离的当前 Champion 副本检查。不要覆盖任何已有差异。未修改 token_dispatcher.py。#13 若修改同一 MoE 调用点先核对差异。

A 为本 out 的绝对路径，TREE 为当前 Champion 独立源码副本，DEVICE 为执行岗获配逻辑卡号。resample.patch 仅应用在已有固定采信率补丁的压测副本上。真实服务不需要该补丁。

```bash
set -e
(cd "$A" && sha256sum -c manifest.sha256)
cd "$TREE"
python3 -c 'import vllm_ascend;print(vllm_ascend.__file__)'
# 每次只选一项。MODE 可取 head out pair resample
MODE=head
PATCH=$MODE
case "$MODE" in head|out) PATCH=nz;; esac
git apply --check "$A/$PATCH.patch"
git apply "$A/$PATCH.patch"
if [ "$MODE" = resample ]; then
    VLLM_ASCEND_FIXED_MTP_ACCEPT_RATE=0.7177 python3 "$A/bench.py" "$DEVICE" resample
else
    python3 "$A/bench.py" "$DEVICE" "$MODE"
fi
```

- D5_NZ=head 给主模型和 speculator.model 按 BF16 原权重地址去重，投影 hook 读独立 NZ 副本。一个 248320×2048 副本约 970 MiB，保留 embed_tokens 原权重。核查两次 112 行和一次 336 行 MatMulV3 都读 FRACTAL_NZ。若 draft 没经过该 hook，不得计入。D5_NZ=out 仅替换 30 个 [2048,4096] out_proj 的 Parameter 数据。D5_NZ=1 同时开启，仅在两者单项验收后用。D5_NZ_CHECK=1 仅用于冷加载回转检查，计时关闭。
- D5_PAIR_COUNTS=1 用同一 272 列输出的两个视图，单流同一输入时复用。bench 包括 TopK 并检查共享存储。核查 41 次 1 列投影消失、路径 C gate_st=272、TopK 前没有新增隐式拷贝。出现 TensorMove 或多流未命中须按实际收益评估。
- D5_RESAMPLE_FUSED=1 只优化固定率工作量模拟，不能据此宣称真实采样提速。满批 112×3、词表 248320、非熵验证，先按固定相位挑出需要统计的拒绝行。_fixed_resample_plan 替代原统计和拒绝两核。保留 _resample_kernel 和 _categorical_finalize_kernel。随机有效拒绝仍需全局 LSE 后重读对应行，未实现全路径单遍。原分布采样不启用此分支。bench 在两份 graph 中重置相同相位，混合贪心/概率、缺失草稿、有无 draft logits，各比 32 轮有效输出和长度。确认实图命中，区分固定基准收益与可上线收益。

每组必须逐字节一致并在 NPUGraph P50 有明确净省。单项复验前撤去上项环境变量及 git apply -R 对应补丁。真实采样 5 题不设置固定率变量，固定压测仅在独立 D 启动时传入 VLLM_ASCEND_FIXED_MTP_ACCEPT_RATE=0.7177，保持 C112、448 条 16K→1024、零失败，比较同一 Champion 的 T_step 和 TPOT。禁止把固定采样实例用于线上请求。无设备结果前不晋升。

## 第二版复测

第一版图内 pos//3 随绝对位置漂移，第二轮起请求映射越界。第二版在捕图前固定请求映射和局部位置，仍逐轮更新绝对位置。仅重跑 resample，保持两档各 32 轮有效 token 严格一致。失败输出依次为缓存标志、轮次、请求、列、有效长度和两组 token。

仅在独立诊断副本加载第二版 nz.patch，使用 D5_NZ=head D5_NZ_TRACE=1。查 D5_NZ_HIT (112, 2048) 对应栈是否来自 draft speculator。安装日志不能证明投影已调用。该探针记录 eager 或捕图期间的 Python 调用，不能计数图回放。计时前关闭探针并重启。
