# #19 Draft 候选与独立 GDN 探针

A 为本包绝对路径，TREE 为 astra4b-6cdcadf/isolated-tree 的全新副本。沿用 #18 原配置，含 A10_DRAFT_LMHEAD_MXFP8=1、D5_NZ=head。禁用柱 2。仅执行岗持有物理卡 3 的 D，不改 #18、P 或其余卡。

```bash
set -eu
(cd "$A" && sha256sum -c manifest.sha256)
cd "$TREE"
sha256sum -c "$A/base.sha256"
git apply --check "$A/topk.patch" "$A/head.patch"
git apply "$A/topk.patch" "$A/head.patch"
export A11_DRAFT_QSA_TOPK=512 A11_DRAFT_LMHEAD_MXFP4=1
unset A11_GDN_S_FAKE
```

在 #18 启动脚本的 docker exec 显式注入两个开关，确认实际导入 TREE。TopK 可取 0、512、1024，后两者对应 131、259 列，首步选择、次步复用。FP4=1 覆盖 Draft MXFP8，0 保留 #18。检查 A11_DRAFT_QSA 和 A11_DRAFT_MXFP4 命中、Target D5_NZ 未变、捕图告警 0。先测组合，失败先恢复 #18。接受率失败建议分离 1024 + FP8 与原预算 + FP4，单独归档。

1. 真实五题与 #18 accuracy.jsonl 逐字节一致。
2. 关闭固定率，复用 #18 real-metrics.py 与同请求配置跑真实 448 条，零失败。运行 python3 "$A/rate.py" "$BASE/draft-real.json" "$RUN/draft-real.json"。BASE 指向 astra4b-6cdcadf，使用 #18 的 draft-real.json（289847/338614），不要用其 base-real.json。下降严格小于 0.2 pp。
3. 固定 71.77% 16K C112 448 条零失败，T_step < 30.439 ms。全部通过后恢复真实采样，复核端口 8210/8211/8212。失败恢复 #18。

## 柱 4 仅下一轮精度探针

另取干净 #18 独立树，只应用 probe.patch，A11_GDN_S_FAKE=int8 或 mxfp8，分开重启。确认 A11_GDN_S_FAKE 命中再按第 2 项分别验收。每次 N-1 Verify 后对有效页的 S 原位模拟量化再还原，INT8 每行 128 元素对称量化，MXFP8 每 32 元素按峰值/448 向上取二次幂并模拟 E4M3 舍入。保留 S 原存储和 Replay，未模拟 P 传输量化或首次读取前的舍入。影响目标模型，只作敏感度测试，禁止据此晋升或报告带宽收益。
