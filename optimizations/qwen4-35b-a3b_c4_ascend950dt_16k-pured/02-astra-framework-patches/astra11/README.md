# Phase 11 柱 2 · #18 隔离副本

基底 astra4b-6cdcadf/isolated-tree。仅 Runner 使用现有 #18 验收流程生成独立副本 TREE，A 为本包绝对目录。不要复写 #18 或重启 P。D 仅物理卡 3，原 #18 开关及权重、ELF、采样配置完整继承。检查启动脚本实际传入容器的环境，不能只在宿主 export。

```bash
set -eu
(cd "$A" && sha256sum -c manifest.sha256)
cd "$TREE"
sha256sum -c "$A/base.sha256"
git apply --check "$A/a11.patch"
git apply "$A/a11.patch"
export A11_QSA_OSCAR_STREAM=1 A11_QLI_FULLPAGE=1 A11_QLI_MTP=1 A11_MAIN_Q_FUSE=1
```

四项默认关闭，分别可设为 0。每组新启隔离 D，记录真实命中和日志，禁止以环境变量替代执行证据。

- A11_QSA_OSCAR_STREAM=1 仅主模型满批 336 行，辅流旋转 Q/K/V、写 KV、打包 Q。主流独立执行索引器，当前端需要主 KV 时该批不再走 flags=7，防止双写。Stage 2 读取 Q scale，汇合点在其前。检查 A11_OSCAR aux rotate/store/pack。若回退，独立测 q 模式，仅移动 Q 旋转和打包，保留前端 KV 写入。复核流事件和同一 slot 仅写一次。
- A11_QLI_FULLPAGE=1 使用实际连续管理块，2304 token 对应 18 页合成 576 状态。图内列宽按最大模型长度限制，避免动态缩短影响长请求。看 A11_QLI rows=336 states=576。A11_QLI_MTP=1 独立允许 draft 读取分组表，核实 rows=112 的实际调用，不对跳过 TopK 的步骤计算收益。验证有效 TopK、边界页和重放后表变更。
- A11_MAIN_Q_FUSE=1 复用已有主 QKV 与 indexer QK 联合预处理，检查 A11_MAIN_Q_FUSE joint。原前端 4×128 的 indexer Q 无法替代主 16×256 的 Q。保留主 Q 数值语义，未新增 C++ 或 ELF 代码。

先检查输出差异及捕图，沿用 #18 真实五题 JSONL 逐字节一致、捕图告警 0、固定 71.77% 16K C112 448 条全成功、稳态 T_step < 30.439 ms，目标约 29 ms。任一失败恢复 #18，保存首处差异。全绿后切回真实采样，核对 8210/8211/8212。报告 P50/P99、实际采信率、满批窗口及原始日志路径。check.py 在本地隔离 Git 仓验证补丁及 CPU 地址模拟，不能代替设备验证。
