# 3A 和侧翼 B 独立 D 实验

在 Mac 的 experiments/astra3a 下运行 python3 out/verify.py。基底是 vllm-ascend 86f638ed2 加 P03 Cast 涉及的文件，未覆盖服务器全部叠加补丁。QSA 上游接口按 vllm 5799338f25 核对。先在执行岗隔离的 Champion #6 副本检查，保留原 P03_CAST=1 和所有基线配置。P 和 Proxy 不动。不要覆盖源码差异。

```bash
set -e
# A 是本 out 目录绝对路径，TREE 是 D 隔离源码副本，DEVICE 为执行岗可见编号
(cd "$A" && sha256sum -c manifest.sha256)
cd "$TREE"
sha256sum -c "$A/base.sha256" || git diff 86f638ed2 -- $(awk '{print $2}' "$A/base.sha256")
# 先核对差异，尤其是 W2-A 的 qsa.py 和 W2-B 的 model_state.py
for mode in oscar meta pair head; do
    git apply --check "$A/$mode.patch"
    git apply "$A/$mode.patch"
done
python3 -c 'import vllm_ascend;print(vllm_ascend.__file__)'
for mode in oscar meta pair head; do
    python3 "$A/bench.py" "$DEVICE" "$mode"
done
```

每项可单独应用和 git apply -R，服务只给 D 冷启动进程传一项变量，撤掉变量重启回退。head 和 pair 都修改 model_runner.py 不同区段。bench 的设备 NPUGraph P50 包括各自必要处理，OSCAR 基准两侧都有一次输入 clone。默认随机合成，不能代替真实层精度。可追加 CPU tensor 字典 .pt，键和形状见 bench.py。OSCAR 要 q/k/v/o 和四个 *_rot。head 要 weight、x112、x336。pair 要 x、router、shared。

1. D3_OSCAR=1 在校验权重时另外存 BF16，保留原 FP32 权重。验证每步 40 次旋转的输入 dtype 变为 BF16，配套 _qkv_cast 和 O 转换消失。检查非连续输入引入的 TensorMove。基线 Champion #6 已有 P03 Cast，不能叠加计算早期 80 个转换的收益。BF16 舍入会改变数值，需单独精度判定。
2. D3_META=1 复用核心 build_qsa_metadata_triton。原先只在 HiSparse 等条件下启用，此处放行无 padding 的 112/336 行，保留 qsa.py 的均匀 decode 和 CPU prefill 守卫。bench 对比原 Torch 与融合核四组，两轮 replay 包括动态长度、槽和页表变更，要求所有字段逐字节一致。profile 确认两流实际各命中两次。若 draft 未走该 scope 或核心 Triton 版本不支持，记录导入位置和实图，不计未命中收益。仍有 AxpyV2 等独立工作。不能据微基准声称消除 Host 等待。
3. D3_PAIR=1 预拼 257 行，只对 336 行、单流、同一输入对象复用 shared gate。检查 D3_PAIR installed 数量、41 次 257 行投影及 336×1 投影消失情况。router 输出连续化和标量列跨步读取已纳入设计，若产生重排需计入总耗时。逐字节对拍失败即停。112 行保持原样。
4. D3_HEAD=1 仅 TP1 BF16 248320×2048 且未绑定其他 hook 的 AscendParallelLMHead，保留 BF16 原权重。MXFP8 权重及 E8M0 比例额外 500.15625 MiB/头，另有分块临时空间。先核可用显存及 KV 容量，不能靠降低并发过关。若独立 draft 头未挂在 self.model 或 processor 覆盖 hook，可能只命中主头。看 D3_HEAD installed 以及两档真实量化投影计数。三次投影都有真实采样消费者，未删任何 logits 行。该项有数值变化，需模型级精度验收。

设备精度未验。OSCAR/head 打印字节差、最大绝对误差、cos、argmax 一致率，脚本退出 0 仅表示完成诊断。不可用随机 cos 判定通过。沿用 PM 精度门禁，未获降精度放行先交实测。服务单项检查 FULL_DECODE_ONLY 捕获回放、P99、接受率、失败数、固定输出和无 profiler TPOT。执行岗可运行 python3 "$A/profile.py" op_summary.csv 42 对照实际窗口，按实改步数。profile166.txt 对应 16.6 ms 旧画像，不能当 16.1 ms 性能对照。时间戳差仅能说明记录间隔，Host 归因需同步 CPU timeline。
