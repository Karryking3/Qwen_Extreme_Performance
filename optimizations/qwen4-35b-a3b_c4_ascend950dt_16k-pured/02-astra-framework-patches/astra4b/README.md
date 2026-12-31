# 4B 仅 MTP MXFP8

基底 ch17-tgr-v6/isolated-tree，D5_NZ=head 与 A10 原配置保留。A 指向本包绝对路径，TREE 指向新复制的 #17 独立树。只在 Runner 释放出的物理 NPU 2 执行 Gate 1，不抢占 Stage 2。容器内两路径同名挂载。

```bash
set -eu
(cd "$A" && sha256sum -c manifest.sha256)
cd "$TREE"
sha256sum -c "$A/base.sha256"
git apply --check "$A/draft.patch"
git apply "$A/draft.patch"
p=/home/workspace/perf_res/qwen4_16k_pured_c4_rsi
docker exec -e ASCEND_RT_VISIBLE_DEVICES=2 -e D5_NZ=head -e A10_DRAFT_LMHEAD_MXFP8=1 -e PYTHONPATH="$TREE:$p/wave2a_gbsa/gate2/py:/workspace/rsi_code/vllm-ascend:/workspace/rsi_code/vllm" cc_qwen4_35b_rc_1225_rsi bash -lc "source /usr/local/Ascend/cann/set_env.sh && timeout -k 5 240 python3 -P -u '$A/gate1.py'"
```

核对打印的导入位置。默认合成 BF16，可加 snapshot.pt（weight、x112）。两次输入变换检查 target 一致与 draft 有限值，打印余弦、Top1 和 10 对交错 20 次图重放的 P50，包含动态量化。记录相对同卡 NZ 和历史 428.09 µs 的差值。不得把合成 Top1 当作接受率。MXFP8 额外常驻约 500 MiB，保留 target 的 BF16 NZ。

Gate 1 通过后沿用 #17 同配置，在隔离 D 仅增加 A10_DRAFT_LMHEAD_MXFP8=1，确认实际 MTP processor 安装和 QuantBatchMatmulV3 命中。#17 启动脚本按目录名注入变量，新目录必须显式保留所有原开关。按原五题、捕图检查、固定 71.77% 448 条 C112 零失败且 T_step 严格低于 #17 原始值验收。

额外必过真实 448 条。#17 原版与候选均关闭固定率与 D5_RESAMPLE_FUSED，使用相同请求、顺序、种子、采样参数和并发，分别取整批实际 accepted / verified 计数增量。保存两份 JSON，字段为 completed、failed、fixed_rate（null）、case_sha256（相同输入配置清单摘要）、accepted、verified。执行 python3 "$A/rate.py" base-real.json draft-real.json，要求基线减候选严格小于 0.2 个百分点。不得引用固定率 gate-metrics.json 代替。任一失败恢复 #17，未过全部门禁不晋升。
