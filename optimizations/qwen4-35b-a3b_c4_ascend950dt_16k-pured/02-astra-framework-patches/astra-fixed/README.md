# Champion #11 固定采信率压测

只用于隔离 D。单文件基于 86f638ed2，当前 gu3tPv 未从本机直接访问。不要替换工作树或修改基线。A 指向 out 的绝对目录，TREE 指向 gu3tPv 隔离副本，DEVICE 是执行岗获配的逻辑卡号。先确认无其他服务占用，按原授权保留 P 和 Proxy。

```bash
set -e
(cd "$A" && sha256sum -c manifest.sha256)
cd "$TREE"
sha256sum -c "$A/base.sha256"
git apply --check "$A/fixed.patch"
git apply "$A/fixed.patch"
python3 -c 'from vllm_ascend.worker.v2.spec_decode import rejection_sampler_utils as r;print(r.__file__);assert r._FIXED_BPS==-1'
VLLM_ASCEND_FIXED_MTP_ACCEPT_RATE=0.7177 python3 "$A/device.py" "$DEVICE"
```

1. 精度用未设变量的独立 D 进程。确认实际 import 来自隔离副本，按原命令重启，跑 5 题，不能在固定模式下做精度验收。
2. 压测仅在 D 启动命令环境增加 VLLM_ASCEND_FIXED_MTP_ACCEPT_RATE=0.7177。变量在模块导入时读取，必须重启 D，不能只修改客户端环境。保留 ENABLE_PROFILER=0。确认日志出现 [FIXED_MTP] benchmark only bps=7177 rows=112，缺失则排查 sampler 实际导入路径，不计为锁定。
3. 同一 16K→1024、C112、448 请求负载，分开记录稳态完整双草稿步和全程，报告 accepted/drafted、每步实际输出、TPOT、P99、吞吐、失败数和状态错误。用累计计数差，勿用配置值充当实测。完整 112 路每步接受 160 或 161，输出 272 或 273，连续满步的累计误差小于 1 个 token。无效草稿、短行、EOS、尾批不强补。部分批次按行数独立累计。每行只接受连续前缀，原重采样器追加一个 token。保留原 num_rejected、GDN/RecoverSSM 和 KV 更新路径。固定分布仅模拟工作量，不代表真实 MTP 或正确性。
4. TGR 对照仅更换 TGR，保持相同开关和负载。结束后撤掉环境变量并重启真实采样服务，若需撤补丁用 git apply -R。禁止对正常用户开放固定采样实例。

device.py 是隔离进程测试，覆盖贪心/随机 ACLGraph 回放和 -1 草稿，核对前缀、长度及拒绝数。未运行完整模型状态机。按批大小首次建立 int32 相位缓存，正常热路径无新增 launch、无设备回读。若首次在图内创建缓存，要确认回放不会重复清零。性能开销须以设备实测为准。
