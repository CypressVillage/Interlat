# 任务前巡检：140 题共用评测输入

`rooms.jsonl` 是两台机器共用的固定输入。每行用 `id` 关联原无通信基线，`log` 是逐步环境观察，`inventory` 是同源非空容器清单。盲摘要只使用 `log`。实验讨论见 [Issue #1](https://github.com/wang-xijun/collab-zhaobc/issues/1)。

从 `code/` 执行。固定输入为 `outputs/inspection/rooms.jsonl`，重建方法见[巡检说明](README.md)。原始运行和统计结果保存在本机，校验输入和 11 份统计文件：

```bash
sha256sum -c docs/runs/2026-12-15-inspection/manifest.sha256
```

- [重建命令、逐题统计、文件指纹](https://github.com/CypressVillage/Interlat/tree/723b0739018ef90b049f047e572c2ed45d7e1c6d/docs/runs/2026-12-15-inspection)
- [巡检脚本](https://github.com/CypressVillage/Interlat/blob/723b0739018ef90b049f047e572c2ed45d7e1c6d/data_collection/inspect_rooms.py) · [7B 和 32B 共用盲摘要模板](https://github.com/CypressVillage/Interlat/blob/723b0739018ef90b049f047e572c2ed45d7e1c6d/data_collection/blind_summary.txt)

| 正文 | 平均词元数 | 中位数 | 第 90 百分位 | 平均 UTF-8 字节数 | 平均 gzip 字节数 |
|---|---:|---:|---:|---:|---:|
| 原始日志 | 823.87 | 709.5 | 1436 | 2427.99 | 502.31 |
| 精简清单 | 214.09 | 186 | 329 | 484.14 | 242.54 |

本机两次生成的三个文件指纹一致。独立复核时请检查脚本和至少 10 题完整日志，确认没有任务指令、目标筛选或本题提示，再核对重建文件指纹、统计与模板。

## GB10 全量统计与核查入口

本机 `data/runs/room_inspection_local_20261215/full/`（下称 `full/`）保存运行 `2690cfa0662f49a5976a1e4d5941fcf5` 的记录。[复现命令](reproduction.md) · [运行时源码指纹](source.sha256)。统计复算与运行独立审计分开，审计以 `full/audit.json` 为准。

## 文件与读法

以下文件均在 `full/analysis/`，`complete.json` 记录前 7 份统计文件的校验值。接收端 `base` 为原始 7B，`finetuned` 为第 5,302 步微调 7B。条件依次为无通信 `no_comm`、原始日志 `log`、本题精简清单 `inventory`、错配清单 `inventory_mismatched`、两档盲摘要 `summary32` 和 `summary128`。各表按字段名读取，顺序不代表强弱。

- `analysis/tables.json`：五表及分层汇总。`communication` 按正文计费；`sender` 分档比较相同模板；`receiver` 按全部、成功、失败分列，`n` 表示该项有效样本数；`gain_difference` 为微调相对原始接收端的通信增益之差。`provenance` 包含输入、错配、摘要、各组配置和完成标记等指纹。
- `analysis/per_question.csv`：1,680 行，其中 `no_comm` 280 行来自实验 A，其余 1,400 行均为新评测。`id` 是接收端所答题号，`source_id` 为消息来源；按题配对用前者。`first_extra_tokens` 为同题首轮输入相对无通信增加的词元，含固定包裹；`input_tokens` 为各轮实际输入长度之和，含重复历史，并非新计算的词元数。`model_ms` 含轮内调度间隔，止于最后有效采样；`forward_ms` 只累计有效前向，`overlap_ms` 为之后额外前向。旧无通信缺失的分项留空，不作零处理。
- `analysis/per_sender.csv`：每题每档各一行，共 280 行。`generated_tokens` 按模型输出编号计，可能包含终止词元；`extra_ms` 是本次生成总时间减同输入独立纯前向时间。
- `analysis/success.csv`、`analysis/by_family.csv`：12 组总体与 72 组题型成绩，`rate` 为比例。
- `analysis/paired.csv`：每套接收端 15 对比较，各有总体与六类任务，共 210 行。方向 `before` → `after`。`gained_ids`、`lost_ids` 依次为失败转成功、成功转失败题号。`delta_pp` 单位为百分点；仅总体行报告探索性双侧精确检验和按题重抽样区间，未做多重比较校正。
- `analysis/failures.csv`：按组列终止原因；`not_admissible`、`nothing_happens`、`consecutive_repeats` 是全部回合的动作次数，分别指不在当轮可执行列表、反馈恰为 `Nothing happens.`、与上一步动作完全相同。它们可能重叠，不是互斥的失败题数。

补充文件：

- `analysis/summary_text.csv`：按 32、128 顺序从 `full/sender/<上限>/summaries.jsonl` 提取 `id,limit,text,text_sha256`。正文含换行，用 CSV 解析器读取，不按物理行切分。指纹按原始 UTF-8 正文计算。
- `analysis/target_mentions.csv`：**评测结束后**的探索性核对。依据 `data/runs/step0_a100_20261203/valid_seen.jsonl` 的游戏目录名提取要拿取的物品类型，不将该信息传给发送端。仅测名称是否出现，不核实编号、位置、数量或接收端是否使用。匹配清单、32 和 128 词元摘要分别有 140、19、74 题提及物品。按 `summary32=0` 且 `summary128=1` 筛得新增 55 题，再按题号与逐题表关联即可复算同题成败变化。
- `analysis/cases.json`：四道案例所涉及的 16 个回合的动作、当轮是否可执行及反馈，数组按步一一对应。`episode_sha256` 指向本机 `full/<接收端>/<条件>/<题号>/episode.json` 原文件，无通信位于 `data/runs/information_asymmetry_local_20261207/receiver_full/` 下的同名相对路径。选例仅用于解释具体差异，不估计失败原因的总体占比。

## 复核

在子模块 `latent-communication/code/` 内核对精简文件，按下列只读命令复算提及统计。重建全量七份统计文件使用 `uv run --no-sync python -m eval.compare_room_inspection data/runs/room_inspection_local_20261215/full`，会更新本机 `full/analysis/`，具体资源排队步骤见[复现说明](reproduction.md)。

```bash
uv run --no-sync python -B - <<'PY'
import csv, hashlib, json, re
from pathlib import Path
base = Path('outputs/inspection')
out = Path('data/runs/room_inspection_local_20261215/full/analysis')
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
for line in (out / 'SHA256SUMS').read_text().splitlines():
    digest, name = line.split('  ', 1)
    assert sha(out / name) == digest
tasks = Path('data/runs/step0_a100_20261203/valid_seen.jsonl')
assert sha(tasks) == json.loads((out / 'tables.json').read_text())['provenance']['tasks']
inventory = {r['id']: r['inventory'] for r in map(json.loads, (base / 'rooms.jsonl').read_text().splitlines())}
with (out / 'summary_text.csv').open(newline='') as f:
    texts = {(r['id'], r['limit']): r['text'] for r in csv.DictReader(f)}
with (out / 'target_mentions.csv').open(newline='') as f:
    mentions = list(csv.DictReader(f))
assert len(mentions) == len(inventory) == 140 and len(texts) == 280
for row, check in zip(map(json.loads, tasks.read_text().splitlines()), mentions, strict=True):
    key = row['id']
    name = Path(row['game_file']).parent.parent.name.split('-')[1].lower()
    assert (key, name) == (check['id'], check['target_type'])
    for label, body in [('inventory', inventory[key]), ('summary32', texts[key,'32']), ('summary128', texts[key,'128'])]:
        assert int(check[label]) == bool(re.search(r'\b' + re.escape(name) + r'\b', body, re.I))
print([sum(int(r[k]) for r in mentions) for k in ('inventory','summary32','summary128')])
PY
```
