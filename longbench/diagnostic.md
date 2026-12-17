# 补充诊断：接收端最多生成 1,024 个新词元，另测 256 词元盲摘要

这是用户在原始摸底后要求的补充实验。原始实验保留 LongBench 官方的 32 个新词元上限，见 [README](README.md)。本次只改变接收端**输出**上限，仍用相同短答提示和完整输出评分；另按原发送端模板将摘要预算改为 256。两轮都不需要新的 GitHub 状态评论或 API 授权。

以 `code/` 为工作目录。原始目录 `data/runs/longbench_v1/` 只读；新目录 `data/runs/longbench_receiver1024/` 独立保存记录。原运行 `full/audit.json` 的 SHA-256 固定为 `43fc3603cc645ee918551fb3e1cd8c549f9f80b9b6feef54c9f17e874bcf6903`，须保留原始归档、题号和映射、全部 700 条记录及评分和清单。新运行 `manifest.json` 嵌入原协议，以顶层 `receiver_max_new_tokens` 和 `extra_sender_max_new_tokens` 作为两项变更。模型、环境、分词、贪心解码、停止编号、计时、原始提示及评分均沿用原实验。以 `468199e` 的 git 对象核对原实验脚本；实际执行同一份只读 `worker.py`。同一镜像、GB10、单进程、批量 1，每个请求从空 KV 缓存开始。

1. `five` 逐题重跑所有原五组接收端，包括之前已自然结束的 455 条。仅 32/128 摘要正文和发送端历史耗时取自原始记录。每条新请求的实际 GPU 输入必须与原接收端逐编号相同。前 10 题额外要求输出前 32 个编号（不足时取全部，包括结束编号）与原结果相同。
2. 仅在 500 条新回答齐备且通过校验后，`extra` 先由发送端只看同题全文，生成最多 256 个新词元并对同一输入额外测一次纯前向，按题交替顺序；再由接收端仅根据问题和该摘要作答（G5）。不再推理其他组。两阶段均先跑固定的前 10 题，逐条核对题号、消息、ChatML 原文、缓存长度、上限与分段计时，再写 `<阶段>-10.json` 才继续。`<阶段>-100.json` 绑定整组结果，前 10 题只测一次。清单与记录按 SHA-256 校验；异常查看 `errors.jsonl` 和 `attempts/<编号>/worker.log`，调查后同命令恢复，非连续检查点或指纹冲突停止。

## 复核和恢复

使用原实验的 uv 环境、权重缓存、Docker 镜像和两个干净的官方代码库（见 [README](README.md)）。下列每个 `claim` 各自使用紧邻的 `wait` 返回的新票号替换 `$TICKET`。已有完整数据时直接运行 `diagnostic_report`，不需 GPU。

```bash
NODE=/home/zhaobc/.local/node/bin/node
HEAVY=/home/zhaobc/.local/node/lib/node_modules/@openchamber/web/build/bin/heavy.cjs
LB=/tmp/opencode/lb-official
HP=/tmp/opencode/hp-official
"$NODE" "$HEAVY" wait 'Receiver 1024 first five groups'
"$NODE" "$HEAVY" claim "$TICKET" -- uv run --no-sync python -m longbench.diagnostic five
"$NODE" "$HEAVY" wait 'Receiver 1024 audit five groups'
"$NODE" "$HEAVY" claim "$TICKET" -- uv run --no-sync python -m longbench.diagnostic_report five "$LB" "$HP"
"$NODE" "$HEAVY" wait 'Sender 256 and Receiver 1024'
"$NODE" "$HEAVY" claim "$TICKET" -- uv run --no-sync python -m longbench.diagnostic extra
"$NODE" "$HEAVY" wait 'Receiver 1024 audit all six groups'
"$NODE" "$HEAVY" claim "$TICKET" -- uv run --no-sync python -m longbench.diagnostic_report all "$LB" "$HP"
```

`records/000-G0.json` 等含实际输入输出编号和原始耗时。`five/`、`all/` 分别保存五组和六组的 `audit.json`（原始指纹、环境与资源）、`scores.json`（逐题原始输出、评分、发送端来源、前缀一致性、差值）、`tables.json`（均值、中位数、P90、配对变化与区间）。`changes` 按组或合计报告新减旧的变化，`old_capped` 单列原来未出现结束编号的 45 条；`paired` 为新预算下左组减右组。F1 百分制展示依据官方计算顺序，差值与区间用未舍入的 0–1 分数。探索性区间按问题配对重抽样 10,000 次、种子 42；合并多组时同题内记录一起重抽，原触顶子集只重抽其中出现的问题。这个子集按既有输出选择，不能外推到所有题。EM 改对/改错以新或左组为终点。

`total_ms` 是本轮实测接收端模型时间。`sender_ms` 对 G3/G4 为原轮实测历史值，G5 为本轮新测，其他组为零。`chain_ms` 是两端模型耗时的算术和，G3/G4 属于跨轮组合估计，不是本轮新测发送端时间。`chain_plus_utf8_ms` 再加编码，`chain_plus_gzip_ms` 在此基础上加压缩。都不包含网络、解压、分词、启动、独立前向对照或磁盘操作。单次前向不等同于隐状态通信的实际耗时。各组顺序固定且两阶段分时运行，时延差异可能受系统负载影响。

## 2026-12-17 GB10 本地运行

- 五组：`b71782f`，`82054d49d7374b378d9011d54337ff7e`，北京时间 11:09:01 至 11:30:31，1,289.71 秒。500 条与原输入逐编号相同，输出前 32 个编号也全部相同。455 条原已结束回答未变；原触顶的 45 条涉及 29 题，其中 44 条正文变化、1 条只追加结束符，F1 上升 4 条、下降 10 条、持平 31 条，EM 仍为 0/45。
- 追加组与复核：`870720a`，`a2f788bc00ac4cf49a1212882c03ddae`，11:33:25 至 12:28:22，3,297.11 秒。256 词元盲摘要中 70 条触顶未结束、1 条在第 256 个编号结束、29 条提前结束。摘要与仅前向平均用时 24.433 和 3.390 秒；接收端平均 0.701 秒。
- 官方函数复算六组 600 条回答，均自然结束，最长 118 个生成编号。顺序为无通信、匹配、错配、32、128、256 的 F1/EM（百分制）依次为 23.05/14、57.86/45、21.45/16、29.20/20、31.39/21、35.96/26。256 相对 128 的 F1 高 4.58 个百分点，探索性 95% 区间为 −1.66 到 11.07，EM 改对 7 题、改错 2 题。

| 文件 | SHA-256 |
|---|---|
| `manifest.json` | `eb62a95870d7f76d294ab3235c1eefc0fcf8aace65cfaa01dca7f78d7f17fde0` |
| `five/audit.json` | `f03912b03e6ad0b65065d80495f90f993e0b840dde5122bfb425dd925ac96c45` |
| `all/audit.json` | `2365b791f6f1ab3e178e1fb0fa51e2cf1504045553479e08bf477555a6342b11` |
| `all/scores.json` | `50d0561d7451361ea16ff7d6156fb70e3894902f339cf6314e4c50f4032525aa` |
| `all/tables.json` | `473942c9624403a3b07197a7162c3ee5a1458400b01ef8ae8db5a7bbb30cede7` |
