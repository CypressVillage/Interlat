# GB10 巡检—执行实验复现说明

GB10 已完成 7B 发送端和两套 7B 接收端的 [20 题抽查](pilot-report.md)及 140 题全量实验。无通信基线复用同机历史结果。实验依据见 [12 月 10 日导师回复](https://github.com/wang-xijun/collab-zhaobc/blob/main/latent-communication/exchanges/2026-12-10-step0-information-32b-results.md#导师回复)，全量结果见 [12 月 16 日 Exchange Note](https://github.com/wang-xijun/collab-zhaobc/blob/main/latent-communication/exchanges/2026-12-16-exchange.md)，核验范围与进度见[独立复核报告](validity-review.md)。复现时只使用 ALFWorld `valid_seen`，不打开混合切分的 ETO 原文件，不运行或查看 `valid_unseen`。

## 1. 恢复代码和本机环境

运行时主仓库基线为 `206d72db200eabad99601bde96a43eb9dcf7060b`，`latent-communication/code` 子模块基线为 `723b0739018ef90b049f047e572c2ed45d7e1c6d`。**只检出这两个提交不够**：本轮新增的 8 个实现文件和 5 个测试文件在实验运行时尚未提交。[source.sha256](source.sha256) 用路径和 SHA-256 指纹锁定这 13 个文件的版本。复现前须取得对应源码，并用下方命令逐一核对。接收端每组 `config.json` 的 `code` 和发送端每档 `config.json` 的 `code` 还记录实际运行版本；审计与统计脚本的指纹分别在 `audit.json` 的 `audit_sha256` 和 `analysis/tables.json` 的 `provenance.script_sha256`。

当前脚本读取 `outputs/inspection/rooms.jsonl`，按[巡检说明](README.md)重建输入，用 [source-current.sha256](source-current.sha256) 核验。历史回放会检查运行时源码指纹。仅在复核旧运行的独立副本中，恢复提交 `206d72d` 的 `latent-communication/repro/room-inspection/rooms.jsonl`，将 `data_collection/inspection_sender.py` 和 `eval/room_inspection.py` 的 `ROOMS` 分别还原为 `ROOT.parent / 'repro/room-inspection/rooms.jsonl'` 和 `CODE_ROOT.parent / 'repro/room-inspection/rooms.jsonl'`，将 `eval/audit_inspection.py` 的 `ROOMS` 还原为 `Path('../repro/room-inspection/rooms.jsonl')`。按 [source.sha256](source.sha256) 核验后再回放。

从原 GB10 工作区执行。下文相对路径均以 `code/` 为准。历史配置、任务清单和 Docker 命令含绝对路径，异机须先恢复相同的目录布局、缓存、镜像和归档；单独复制本目录无法运行。

```bash
cd /home/zhaobc/prjs/collab-zhaobc/latent-communication/code
git -C ../.. rev-parse HEAD
git rev-parse HEAD
sha256sum -c docs/runs/2026-12-15-inspection/source-current.sha256
sha256sum uv.lock configs/step0_a100_20261203.yaml outputs/inspection/rooms.jsonl data_collection/blind_summary.txt
```

- 宿主 Linux ARM64，uv 0.13.1，`.venv` 的 Python 3.10.22、torch 2.4.1（CPU）、Transformers 4.46.3、tokenizers 0.20.3、huggingface-hub 0.36.2、NumPy 1.24.4、requests 2.32.4、ALFWorld 0.3.5、TextWorld 1.6.1、zlib 1.3.2。依据为抽查 `base/log/config.json`、`sender/32/config.json` 和本机 uv 版本。`uv.lock` SHA-256 为 `b59f79f1ee09bb4551d6f3d7ccca6964c3c059fe2ec7f2d279280e5282d7fbd3`。使用 `uv run --no-sync`，不在现有环境自动同步；重建前先读 `ENVIRONMENT.md` 的 ARM 与 `vendor/textworld-1.6.1` 说明。
- 需 Docker、NVIDIA 容器运行支持、`nvidia-smi` 和单台 GB10。程序使用本地镜像 ID `sha256:febfb971c7352570fc445c466ebd6ffc9d896024958e544a60f2137fd85856b1`，禁止自动拉取。容器内用 `uv run --no-project --offline --python /usr/bin/python3.12`。抽查发送端 `attempts/*/run.json` 记录 Python 3.12.3、torch 2.13.0+cu130、CUDA 13.0、Transformers 5.12.1；接收端为 SGLang `0.0.0.dev0+qwen38.27b.g561c8f3`，Triton 注意力、PyTorch 采样、BF16 权重与 KV 缓存、无量化、无 CUDA 图、上下文 32,768、单并发。接收端按实验 A 归档命令启动，另挂载计时探针，地址 `127.0.0.1:31137`。完整命令以每次运行的 `server_command.json` 为准。

## 2. 固定输入、题序与权重

入口 `eval/room_inspection.py:50–106` 按下列来源校验；缺文件或指纹不同应停止并恢复原材料，不能重新抽样或绕过检查。

| 材料 | 来源及 SHA-256 |
|---|---|
| Step 0 配置 | `configs/step0_a100_20261203.yaml` · `e8b40921c0b781e947be7b1edd2ad846a7c84ae468063698e011dbb326d086d4` |
| 冻结的执行端输入 | `data/runs/step0_a100_20261203/valid_seen.jsonl` · `43cfa3674661e3b7a87ee812ac583c9b5fcf1f3852a6de0cdbb6ba23fc67cfe0`；需同目录 `valid_seen.manifest.json` 和 `data/json_2.1.1/valid_seen/` 下对应的 140 个游戏文件 |
| 巡检数据 | `outputs/inspection/rooms.jsonl` · `3b5d767b63951d7433f51604a146ffa07e12891cc9afc2afee76899d2577111c`；原始日志和精简清单同源，复核过程见[数据说明](data.md) |
| 长度统计 | `docs/runs/2026-12-15-inspection/lengths.csv` · `d4f1470b5974f02ad6c0d9d1eb414ed2231e6ba8a28881d2c317aaeaafcbce2a` |
| 盲摘要模板 | `data_collection/blind_summary.txt` · `65170bbbf2df19234134a585be01390ab5493c12d4737a090e9724fe137a36e5` |
| 错配映射 | 实验 A 两套接收端 `mismatched/config.json` 的 `sender_plans.mapping` · `142c0671ce2740ed8504b83fecbed09431c48e7001e4435148f7fa6d307bd778`；按键排序、逗号和冒号后无空格的 JSON 取 UTF-8 指纹 |

实验 A 归档为 `data/runs/information_asymmetry_local_20261207/receiver_full/{base,finetuned}/`，每套需要 `server_command.json`、`mismatched/config.json` 和完整 `no_comm/`。无通信组直接复用同机 53/140 和 107/140；`eval/audit_inspection.py:30–40` 固定配置和按题序拼接的逐题文件指纹。每组首轮历史与旧基线逐题核对。旧基线只有回合墙钟时间，没有同口径的模型或预填充耗时。

- 题序为 `seen_000` 至 `seen_139`，以任务清单和游戏 SHA-256 对应，不按目录排序。抽查固定后缀为 `000 006 007 009 014 019 044 051 052 055 086 093 096 107 110 112 130 131 132 138`。两阶段都直接读取种子 42 的原 140 题错配映射；抽查的错配来源也可以是另外 120 题。
- 发送端和原始接收端均为 `Qwen/Qwen2.5-7B-Instruct`，缓存 `~/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28/`，保留对应 `blobs/`。原模型四个权重分片、配置及分词器指纹在 `data_collection/inspection_sender.py`。
- 微调接收端为 `data/runs/step0_a100_20261203/receiver_train/full_seed0/receiver_step0_frozen/`。上级目录的 `source-complete-5302.json` 要求 `best_update=5302`，`receiver_step0_frozen.sha256` 确认四个分片；两份文件的固定指纹见 `eval/room_inspection.py:93–99`。两套模型均冻结。

## 3. 两阶段命令及恢复

原实验根目录是 `data/runs/room_inspection_local_20261215`。以下示例使用另一个根目录从头复现；两阶段必须共用同一个根目录，分别写入 `pilot/` 与 `full/`。若要续跑已有记录，将 `ROOT` 设回对应根目录，保持代码、依赖、权重和端口一致。**审计开始会先移除旧 `audit.json`，统计会更新 `analysis/`**；只查看原证据时直接读文件。

OpenChamber 中每个作业单独申请资源：先用短前台超时执行 `wait`，排队时等待系统唤醒；获票后在同一会话两分钟内用 `claim` 启动，作业在该命令前台运行至结束，不另开推理服务。下列每对命令中的 `TICKET` 要替换为紧邻上一条实际返回的新票号，逐对执行，前一步失败即停止。每次新开 shell 时重新设置目录、`ROOT` 和 `heavy` 函数。

```bash
ROOT=data/runs/room_inspection_reproduction
heavy() {
  /home/zhaobc/.local/node/bin/node /home/zhaobc/.local/node/lib/node_modules/@openchamber/web/build/bin/heavy.cjs "$@"
}

heavy wait '巡检 20 题抽查'
heavy claim TICKET -- uv run --no-sync python -m eval.run_room_inspection_local pilot --root "$ROOT"

heavy wait '抽查审计和环境回放'
heavy claim TICKET -- uv run --no-sync python -m eval.audit_inspection pilot --root "$ROOT" --replay

heavy wait '抽查统计'
heavy claim TICKET -- uv run --no-sync python -m eval.compare_room_inspection "$ROOT/pilot"
```

抽查需核实 `pilot/audit.json` 的 `passed`、`environment_replayed` 均为 `true`，共 40 条摘要、200 个新增回合。检查最长日志、首轮输入、动作解析和计时记录，确认无工程异常后再执行下列命令。全量入口还会核对抽查的 12 份 `complete.json` 指纹；入口本身不代替回放检查。

```bash
heavy wait '巡检 140 题全量'
heavy claim TICKET -- uv run --no-sync python -m eval.run_room_inspection_local full --root "$ROOT"

heavy wait '全量审计和环境回放'
heavy claim TICKET -- uv run --no-sync python -m eval.audit_inspection full --root "$ROOT" --replay

heavy wait '全量统计'
heavy claim TICKET -- uv run --no-sync python -m eval.compare_room_inspection "$ROOT/full"
```

全量应有 280 条摘要、840 个明文回合和 560 个盲摘要回合。每套接收端按原始日志匹配、清单匹配、清单错配、32 词元摘要、128 词元摘要依次运行。入口先串行运行两档发送端，再依次启停两套接收端；两套接收端复用相同的摘要文件。无通信只在统计时按相同题号配对，抽查与全量的 `analysis/per_question.csv` 因而分别应有 240、1,680 行数据。

中断后重新提交同一阶段的运行命令。发送端复用 `sender/{32,128}/records/` 下的逐题记录，重新核验并汇成 `summaries.jsonl`；接收端按 `episode.sha256.json` 核验已完成回合，缺少回执的回合重新执行。配置或指纹不符时停止。查看阶段 `attempts/<编号>/`、接收端 `attempts/<编号>/server.log` 和逐题 `execution_error.json` 排障；执行异常不计作任务失败。阶段完成后重新审计和统计。运行记录、模型权重和原始日志留在本机。

## 4. 如何核实计时与统计

**生成预算与正文长度分开核对。** 32 或 128 词元的上限按模型实际生成的词元编号数（`generated_tokens`）判断，含可能出现的末尾终止词元。去掉末尾终止词元、还原为文本后，再对正文单独分词得到通信用的 `message_tokens`。分词边界可能改变，所以正文词元数超过生成上限不等于模型超限。

`data/runs/room_inspection_local_20261215/full/analysis/summary_text.csv` 中有 25 处行末空格位于多行摘要的正文内，属于模型原文。读取时请用 CSV 解析器，保留空格和换行，不做自动清理，否则会改变接收端实际收到的文本及其 `text_sha256` 指纹。

- **发送端**：宿主只将原始日志字符串数组通过标准输入传给断网容器，见每档 `attempts/<编号>/logs.json`；容器仅挂载模型文件、脚本及模板。去模板末尾换行，分别填入上限与原日志，构造唯一用户消息。BF16、SDPA、批量与并发均为 1、种子 0。沿用实验 A 的重复惩罚 1.05，再贪心选最大值；终止词元为 151645 或 151643。保留原编号，正文仅去掉末尾终止词元。两档分别从原日志生成，不裁剪较长摘要。
- **同输入计时**：各档在最短、最长输入上预热，再对同一条含该档模板的输入各做一次独立纯前向和完整生成，交替先后次序，两次均从空缓存开始。用 CUDA 同步后的墙钟毫秒计时。`pure_prefill_ms` 不选词；`prefill_ms` 是生成时的输入前向；`decode_ms` 包括首次选词及后续自回归；`total_ms` 为后二者之和。加载、预热、分词、输入传输和还原文本均不在内。加载和预热另见 `attempts/<编号>/run.json`。总耗时减独立纯前向不必等于解码时间；纯前向不是已实现的隐状态通信。
- **接收端**：`eto-actions-v2`、种子 0、贪心、每轮最多 512 词元、每题最多 20 次动作，不向模型提供合法动作列表。首轮用户消息末尾加两个换行和 `eval/room_inspection.py:25` 的统一模板，此后仅保留历史。每次服务启动后先核对流式与非流式预热输出。每回合使用独立缓存标识，首轮零命中，回合内可命中。按请求编号关联 `cuda_events/`：`first_prefill_ms` 是首轮第一次前向的 CUDA 事件间隔；`first_ttft_ms` 是客户端收到首个单词元帧的延迟，首帧合并则空缺。`model_ms` 累加各轮首次前向开始到最后有效采样结束的时间，含中间等待；`forward_ms` 只加有效前向，额外重叠前向记 `overlap_ms`。`server_ms`、`http_ms`、环境重置/动作/关闭的 `env_ms` 和整题 `episode_ms` 分列，不能相加或代替预填充。结合动作数、生成长度及成功与否解释总耗时。
- **审计和统计**：`--replay` 在 CPU 上用 TextWorld 回放已记录动作，不重新推理。按每组 `config.json`、逐题 `episode.json`、`summary.json` 和 `complete.json` 检查来源与完整性。`analysis/tables.json` 汇总结果，`analysis/complete.json` 校验它和六份 CSV。正文通信量按重新分词、UTF-8 字节数、逐条独立 gzip（级别 9、`mtime=0`）统计，不含包裹模板；重新分词长度可与生成词元数不同，不能换算成实际网络比特。报告均值、中位数与第 90 百分位（升序第 `ceil(0.9 n)` 项）。同题变化见 `paired.csv`，分题型见 `by_family.csv`。仅全量总体对照补充双侧精确 McNemar 检验及按题配对重采样的 95% 区间（种子 42、10,000 次），属探索性分析，未校正多重比较。

原抽查 `pilot/audit.json` SHA-256 为 `ad0fb33b63295ea19f761c988428713bb7849a79ea34cf8e2ef45603dd66fe6c`，`pilot/analysis/tables.json` 为 `bf3c467ba3843525abf3fddb873d7eb047904fea174e1732d6c307cc503c5d76`。这些指纹用于核对原件；新运行会产生新的请求编号、耗时和文件指纹。
