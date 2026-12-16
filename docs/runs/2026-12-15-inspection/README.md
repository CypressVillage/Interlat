# ALFWorld：全房间巡检与盲摘要

## GB10 评测与复核

- [复现说明](reproduction.md)：环境、固定输入、抽查与全量命令、计时方法。
- [20 题抽查](pilot-report.md) · [140 题全量独立复核](validity-review.md)
- [原始运行源码指纹](source.sha256) · [迁移输入路径后的源码指纹](source-current.sha256)
- [数据与统计文件说明](data.md) · [输入和结果校验清单](manifest.sha256)

## 任务前巡检数据重建

从 Interlat 仓库根目录执行，环境见 `ENVIRONMENT.md`。`--games` 指向包含 `valid_seen/` 的数据根目录。只需 Qwen2.5-7B-Instruct 的分词器，无需加载模型权重。发送端、接收端和审计脚本均读取 `outputs/inspection/rooms.jsonl`。缺少输入时用以下命令重建并核对。

```bash
uv run python -m data_collection.inspect_rooms --games data/json_2.1.1 --output outputs/inspection
(cd outputs/inspection && sha256sum -c ../../docs/runs/2026-12-15-inspection/SHA256SUMS)
```

`rooms.jsonl` 每行仅含题号 `id`、原始巡检日志 `log` 和精简物品清单 `inventory`。题号按 12 月 5 日基线的游戏文件 SHA-256 对应，不能按文件系统顺序重新编号。巡检和任务执行使用各自重置的环境，不能让执行端继承巡检结束时的位置或开门状态。

脚本只用初始房间描述核对可移动到的容器集合，按名称和编号组成的字符串字典序选择当前能到达的首个未访容器，遇到关闭的容器就打开。多个容器可能共用站位；若剩余容器都在脚下，先移至字典序最前的可达容器再返回。只拼接移动和打开动作返回的观察。逐句核对反馈格式，空容器保留在日志中；重复访问必须看到一致的内容，清单只列一次。140 题共 3,415 个容器（按题累计），其中 1,759 个非空，另有 4 次重复访问。

`lengths.csv` 统计每题两种正文（不含 JSON、题号或提示词），使用 Qwen2.5-7B-Instruct 分词器，不加特殊词元；字节数分别按 UTF-8 原文和每条独立 gzip 压缩（级别 9）计算。`summary.json` 给出均值、中位数和第 90 百分位（从小到大第 126 条）。若只有压缩长度不同，请核对 zlib 版本（本机 1.3.2），先报告差异再开始评测。

两端共用 `data_collection/blind_summary.txt`，去掉模板文件末尾换行，用 `template.format(limit=limit, log=row['log'])` 构造唯一一条用户消息，`limit` 取 32 或 128。只传日志正文，不传题号、文件名、任务指令或精简清单。两档分别从同一份原始日志生成，使用各自模型的聊天模板、BF16、贪心解码和对应生成上限。
