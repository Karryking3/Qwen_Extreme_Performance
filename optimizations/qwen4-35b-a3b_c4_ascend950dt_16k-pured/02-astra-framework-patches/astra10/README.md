# Champion 16 候选 A10

基底为 ch15-qsa-fe-d5nz-v26/isolated-tree 的 Python 源码，6 份被修改的文件已与远端 sha256sum 逐一核对。只在新复制的隔离树根目录执行。A 是本 out 目录的绝对路径，TREE 是新的独立副本。保留 #15 的启动命令、QSA v2.6、D5_NZ=head 和 ELF，不开 D5_RESAMPLE_FUSED。不改 P 或在线源码。

```bash
set -eu
(cd "$A" && sha256sum -c manifest.sha256)
cd "$TREE"
sha256sum -c "$A/base.sha256"
git apply --check "$A"/*.patch
git apply "$A"/*.patch
export A10_QLI=1 A10_SHARED=1 A10_VIEW=1 A10_GDN=1 A10_PLE=1
```

各开关默认关闭。每次切换重启隔离 D 并重新捕图。只用执行岗持有的 D 卡 3。不要占用 0/1、2、4–7。若需要归因按下列顺序单独开关。

- QLI 对纯 decode 宽度 3 放开 64 状态读取，要求实际 manager 是偶数个 128-token 页且来自连续展开的 AttnGroup。确认日志 A10_QLI paired rows=336 heads=4。抽查有效页表每对为 2b、2b+1，核对 32/64 两路 TopK。非配对布局停用。
- SHARED 在原 config 校验前请求双流，保留原有互斥条件。核对最终 multistream_overlap_shared_expert、共享流记录和主流回等，检查有无退掉原融合。
- VIEW 仅针对 336 行 C4 融合投影，让 K/V 分平面连续切片。保留 OSCAR 类型转换。若未走该投影则无收益。
- GDN 仅在 112×3、连续索引、32 个 V 头时用 empty_like 加设备端填充清零。核对含空槽、短序列、无效页的重放输出及 replay cache。其余沿用 zeros_like。
- PLE 仅在连续通道、宽度是 2048 倍数时将写回向量宽度从 512 提至 2048。保留原回滚、掩码与顺序。检查状态缓存字节及 UB 编译结果。

复用 #15 原门禁，真实采样五题 5/5 字节一致、捕图告警 0 后才跑固定 71.77%、16K、C112、448 条，要求零失败且同口径 T_step 严格低于 32.387 ms。失败恢复 #15 并记录首个差异，成功切回真实采样复核 8210/8211/8212。没有实测前不计收益。check.py 在本地隔离 Git 仓运行，仅覆盖补丁和 CPU 模拟。
