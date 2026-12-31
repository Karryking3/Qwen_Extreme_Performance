# Phase 5 #5 · BF16 单变量验收

本地隔离仓 experiments/astra5。锚点取 86f638ed2、P03 Cast、phase3_route_a_framework_on_champ6 的 qsa.py，参考 vLLM 5799338f25。未拿到服务器 Champion #9/#10 完整工作树。base.sha256 用于定位差异，不得覆盖现场。基线统计来自 1798539734552 的 kernel_details 和 op_statistic 全表。Mac 在本仓运行 python3 out/cpu.py 和 python3 out/verify.py /绝对路径/归档.tar.gz。

仅执行岗在当前 Champion 的隔离副本上做单变量。A 指向 out 的绝对路径，TREE 为新副本，DEVICE 为获配逻辑卡。每轮从未叠加本包的副本开始，先核对实际 import 和父类 _get_num_drafted_and_verified 函数仍是 -1 哨兵及 min(diff(cu)-1,drafted)。先检查当前 Champion 中是否已经有 d3_pair 或其它投影 hook，冲突时停该项。禁止动 P、Proxy 和原树。

```bash
set -e
(cd "$A" && sha256sum -c manifest.sha256)
cd "$TREE"
python3 -c 'import vllm_ascend;print(vllm_ascend.__file__)'
MODE=meta
PATCH=$MODE
case "$MODE" in head|out) PATCH=nz;; esac
git apply --check "$A/$PATCH.patch"
git apply "$A/$PATCH.patch"
python3 "$A/bench.py" "$DEVICE" "$MODE"
```

| MODE | 仅给 D 冷启动进程设置 | 检查 |
|---|---|---|
| meta | D5_META=1 | 每步四次 _d5_slots，核对两流 SearchSorted 和 token mapping 消失。仅 112 路等长 1/3，关闭自适应验证，PCP/DCP=1，保留真实页表、无效槽和每请求长度。四倍压缩时每请求至多完成一组，不足一组仍提交后缀，故 work 恰为每请求一项。四个 AxpyV2 保留。 |
| counts | D5_COUNTS=1 | 采样后的草稿数和验证数一次输出，九次降至一次。保留拒绝采样、随机数、接受数和状态提交。 |
| index | D5_INDEX=1 | 三组纯投机 builder 复用只读 336 行 Range，跳过未用 Sub。首轮建缓存，微基准保留两侧相同 clone。 |
| head | D5_HEAD=1 | NZ 29。核对 D5_NZ 日志、336 一次和 112 两次实际格式，独立 draft 未共享主权重时可能只命中一次。 |
| out | D5_OUT=1 | 同一 nz.patch 单独开启，预期 30 个 [2048,4096] 的 out_proj。 |
| pair | D5_PAIR=1 | 41 次 336 行投影，256+1 补到 272 列。只在同一输入对象和单流消费时复用，检查 1 列投影消失和重排成本，112 行不变。 |

NZ 首次加载额外开 D5_CHECK=1 做回转比字节，另起无检查冷启动计时。保留 Parameter 身份，替换内部存储，临时需要新权重空间。遇共享 embedding 不转换。bench 默认合成，head/out 可附 CPU 字典 weight、x336 和 head 的 x112，pair 附 x/router/shared。要求每项字节相同，NPUGraph P50 有净收益，再查服务实图。meta 微基准直接对比 Torch 参考，服务是否命中另查。不能由微基准推断整步或 Host 收益。

单步全表复算用 python3 "$A/profile.py" baseline.tar.gz 16 candidate.tar.gz 16，实际步数按采样窗口替换。#10 若已晋升要重采同口径基线。碎算子预估净减 (274-4-4)+(9-1)+6=280，按全表实测。保持 FULL_DECODE_ONLY，独立无 profiler C112 448 条 16384→1024，MTP 不低于 80.91%，5/5 算术一致，零失败，并报 TPOT、P99、吞吐、真实命中和逐 token 差异。任一不满足不晋升。撤变量、git apply -R 对应补丁、冷启动恢复。
