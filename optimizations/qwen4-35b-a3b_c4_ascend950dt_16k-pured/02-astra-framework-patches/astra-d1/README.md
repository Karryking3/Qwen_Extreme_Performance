# 纯 D W1-C / W1-D

本地 vllm-ascend 516655d68 的两个原文件在 base 下。python3 verify.py 离线验证。目标容器 cc_qwen4_35b_rc_1225_rsi。只在独立副本操作，设 A 为本包绝对目录，TREE 为隔离 vllm-ascend 根目录。每项从原始副本单独开始。

```bash
cd "$TREE" || exit 1
sha256sum -c "$A/base.sha256" || exit 1
git apply --check "$A/W1-C.patch" && git apply "$A/W1-C.patch"
```

只给 D worker 传 Q4_D_NZ=check，冷启 D0，使用单次全新日志。确认实际导入副本、ready 和固定请求成功后 python3 "$A/check.py" "$LOG" check。check 逐权重 NZ 转 ND(2) 经 CPU 比较，启动耗时不可用作性能数据。正式另起 Q4_D_NZ=1 冷启，python3 "$A/check.py" "$LOG" 1。分别核对原 D0 固定输入逐 token 输出、冷启耗时和峰值内存。格式回转不能证明 GMM 输出一致。保持原验收规则。撤掉变量并重启恢复。

W1-D 单独将上述补丁名换成 W1-D.patch。用目标运行环境 python3 "$A/replay.py" "$DEVICE" 对拍两档 BF16 QSA packed 和 scale 全字节并做事件计时。只在确认实际 shape 和图捕获前设置 Q4_D_PACK4=1，需重新启动。该候选只覆盖 QSA query，Indexer 保持原状。核对 profiler 中打包总耗时。

LMHead 独立实验无需补丁。分别在隔离 eager 回放中对主模型和两次 draft 的实际投影保存 torch.save((weight.detach().cpu(), hidden_states.detach().cpu()), path)，确认 unquantized F.linear 无 bias 后分别 python3 "$A/replay.py" "$DEVICE" "$path"。仅比较相同 BF16 计算下 ND 和 NZ，逐字节不等即停止。上游参考 vllm 5799338f25 的 vllm/models/qwen4_exp/amd/{model,mtp}.py。未确认目标容器版本、快照和运行精度。事件值不等于端到端收益。
