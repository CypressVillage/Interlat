# LongBench v1 HotpotQA：长私有证据问答摸底

之后按用户要求补做的 [1,024 词元回答与 256 词元盲摘要诊断](diagnostic.md) 使用独立目录，本文仍对应原 32 词元回答实验。

只做推理。以 `code/` 为工作目录。从 `origin/step1` 的 `773f551` 开出 `pilot/longbench-hotpotqa`。抽查推理 `46fedec`，其余 90 题 `468199e`；两次的 `worker.py`、`protocol.json`、提示构建和逐请求生成函数完全一致。GB10 上原始记录目录为 `/home/zhaobc/prjs/collab-zhaobc/latent-communication/code/data/runs/longbench_v1/`，以下记为 `$R`。目录受 git 忽略；请用空目录复现，保留已有运行。本地已有记录时相同命令只补齐缺失请求，指纹不符则停止。

## 输入与协议

- [THUDM/LongBench（现 zai-org）](https://huggingface.co/datasets/zai-org/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672) 的 `data.zip`，只打开 `data/hotpotqa.jsonl`（test，非 `_e`），核对 Hub LFS SHA-256。引用 Bai 等的 LongBench 和 Yang 等的 HotpotQA；[HotpotQA 数据](https://github.com/hotpotqa/hotpot/tree/3635853403a8735609ee997664e1528f4480762a#license) 为 CC BY-SA 4.0，保留署名、说明修改，衍生数据共享时遵守相同许可。LongBench 仓库代码 MIT，加载脚本 Apache-2.0，数据卡未明确统一数据许可；原文、可逆输入和摘要均只保留在本机。
- Python 3.10 的 `Random(42).sample(range(200), 100)`，索引从 0 开始，前 10 题抽查。另建 `Random(42)` 对这 100 个索引反复原地打乱至无固定点，按相同位置配对并核对原文不同。错配是百题范围内的一一映射，抽查沿用百题映射，抽查两组的长度分布不保证相同。`sample.json`、`smoke.json`、`mapping.json`、`lengths.json` 的 SHA-256 在 `manifest.json`。后者另含完整提示、模型及分词器版本、配置和权重指纹。按 Qwen 正文词元数实测，区别于空白分词与数据集自带 `length`。
- 五组分别为无通信、本题原文、另一题原文、最多 32 和 128 个生成编号的盲摘要（G0–G4）。[`protocol.json`](protocol.json) 固定模板。参考 [LongBench v1 提示和长度](https://github.com/THUDM/LongBench/tree/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/config)，答题上限 32；去掉依赖文档的重复句，只有有消息时添加同一前缀。仅一轮 user，用 Qwen 官方默认系统消息。按题依次独立生成两档摘要，再顺序答五次。发送端输入函数仅接正文和上限，接收端仅接问题和允许的消息。离线容器仅挂只读权重和脚本，逐请求接收实际输入编号、长度预算与计时顺序，回传 GPU 上的输入和生成编号。无问题筛选、截断、采样或重复惩罚。每个新请求从空缓存开始；只在单次生成内部复用 KV 缓存。`argmax` 直接选最高分，结束编号 151645 或 151643 计入生成量；去掉末尾结束编号后解码，摘要不修订。预算截断可能留下不完整句子或 Unicode 替代字符。
- 按 [LongBench 的 metrics.py 和 eval.py](https://github.com/THUDM/LongBench/tree/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench) 计算词级 F1（按重叠词频计算精确率和召回率的调和平均）；[HotpotQA](https://github.com/hotpotqa/hotpot/blob/3635853403a8735609ee997664e1528f4480762a/hotpot_evaluate_v1.py) 的完全匹配 EM。评分用去除首尾空白的整段答案，不截首行；转小写、删除 ASCII 标点、去掉独立冠词 a/an/the、合并空白，按空白切词，重复词按次数计。各指标分别取所有参考中的最大值。遵循 LongBench，不对 yes/no/noanswer 另加 HotpotQA 的 F1 特判。归一化空输出记无效且两项计零；到上限保留全文照常评分。参考答案只在推理后参与评分。

## 运行

沿用 [GB10 环境](../docs/runs/2026-12-15-inspection/reproduction.md) 与 `uv.lock`，宿主 `uv run --no-sync` 使用锁定的 Python 3.10.22、Transformers 4.46.3、NumPy 1.24.4。GPU 端使用本地 Docker 镜像 `sha256:febfb971c7352570fc445c466ebd6ffc9d896024958e544a60f2137fd85856b1` 的离线 uv 和 Python 3.12；镜像、缓存目录、模型与分词器指纹直接复用 `data_collection/inspection_sender.py` 常量，未加载任何巡检数据。缓存 `~/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28`。恢复依赖见 `ENVIRONMENT.md`。检查 `nvidia-smi`、`free -h`、`df -h .`，确认空闲且至少 32 GiB 统一内存可用。权重约 14.2 GiB，17,773 位置的 BF16 KV 约 0.95 GiB，另需中间张量和分配器空间。

```bash
R=data/runs/longbench_v1
mkdir -p "$R"
# 仅缺归档时下载；也可用 hf-mirror.com 的相同 revision，程序核对 SHA-256
curl -fLsS https://huggingface.co/datasets/zai-org/LongBench/resolve/5e628be450b7e67fb7ae6e201bd6d8f7056f7672/data.zip -o "$R/data.zip"
uv run --no-sync python -m longbench.run prepare
HEAVY=/home/zhaobc/.local/node/lib/node_modules/@openchamber/web/build/bin/heavy.cjs
NODE=/home/zhaobc/.local/node/bin/node
"$NODE" "$HEAVY" wait 'LongBench HotpotQA smoke'
# TICKET 使用上条命令返回的票号
"$NODE" "$HEAVY" claim "$TICKET" -- uv run --no-sync python -m longbench.run smoke
uv run --no-sync python -m longbench.audit smoke
```

抽查后停止。用户确认且 Issue #1 已发布状态后，使用一种来源记录交接；全量前重算抽查并核实 70 条记录和评分、表格及审计文件指纹。回答达到生成上限时保留评分并明确报告，与输入截断区分。

**本次采用用户本人确认。** 2026-12-17 09:25:10 +08:00 用户明确确认已自行发布抽查评论。未提供评论永久链接，未经 API 核实，时间是确认时间。`$R/user-confirmation.json` 仅保存在本机，记录 `source=user_confirmation`、`user=CypressVillage`、`issue=https://github.com/wang-xijun/collab-zhaobc/issues/1`、`published_by_user=true`、`comment_url=null`、`api_verified=false`、带时区的 `confirmed_at`、用户原话 `statement`、`audit`（抽查审计 SHA-256）及 `manifest`（实验协议清单 SHA-256）。本次文件 SHA-256 为 `a61df1ac12303477aeb7413d3b8351dae4f4d6790628b04d7ee66df9bcb31246`。重新抽查后，审计会包含新的计时与运行编号，须按实际情况单独记录确认，不能直接复制旧记录。

```bash
"$NODE" "$HEAVY" wait 'LongBench HotpotQA remaining 90'
"$NODE" "$HEAVY" claim "$TICKET" -- uv run --no-sync python -m longbench.run full --user-confirmation "$R/user-confirmation.json"
```

**有具体评论链接时也支持 API 验证：**

1. 只在独立的 CPU 进程通过私密环境变量 `GH_TOKEN` 或 `GITHUB_TOKEN` 提供该私仓的 Issue 只读权限，执行 `uv run --no-sync python -m longbench.run verify-comment --issue-comment-url "$URL"`。重算抽查后通过 GitHub API 只读核实评论链接、所属 Issue、作者 CypressVillage、发布时间及状态内容（含 HotpotQA、10 题、抽查、完成、原文输入无截断、无解析异常）。不保存令牌或评论正文，只保存 `comment-<编号>.json` 和 SHA-256，绑定评论、核验代码、协议和抽查审计。凭据证明本地核验时的状态，不保证此后评论没有被编辑，也不防止有本地写权限的人伪造。回答达到生成上限时保留评分并明确报告，与输入截断区分。
2. 在无令牌环境另领票，按上方 `claim` 方式执行 `uv run --no-sync python -m longbench.run full --issue-comment-url "$URL"`，完成后执行 `uv run --no-sync python -m longbench.audit full`。全量启动前重算抽查，逐字节核对审计、评分和表格，核实全部 70 条记录、源码身份、无无效输出及评论核验记录。GPU 容器不接触 GitHub，也不接收令牌。

沿用同一协议和目录，先核对已完成记录指纹与语义，不重复生成。若中断，先看 `errors.jsonl`、`attempts/*/worker.log` 和剩余资源，再按相同模式领取新票续跑。单写锁防止重入，原子写入逐请求结果，`.pending` 在下次启动时核对后恢复；非连续记录或指纹冲突需先调查。抽查运行时源文件可用 `git show 46fedec:longbench/run.py` 查阅。加入审计和续跑检查后仅兼容该历史宿主版本与当前宿主，协议、GPU 脚本、原运行身份和指纹不改写；每次运行单独记录提交。不同实验协议须另建目录，不能混入原运行。

## 计时及复核

`worker.py` 沿用巡检的 CUDA 同步墙钟、BF16、SDPA、批量和并发均为 1。先用 64 和 9,216 个合成编号预热。摘要同一输入张量独立做一次仅前向（含末位置 logits，不选词）与一次生成，交替先后，第二档反转顺序。`prefill_ms` 是生成的首次前向；`ttft_ms` 从开始至首编号可供 CPU 读取，包含预填充；`decode_ms` 从首次前向结束至末次选词，包含首词选择；`total_ms` 为预填充加解码。逐题 `ratio` 和总均值之比 `ratio_of_means` 分列。纯前向不是隐状态通信的实测延迟。

`chain_ms` 只加发送端实际生成（原文和无通信为零）与接收端模型时间，不加独立前向对照、读写、分词、排队、启动、预热、GPU 输入拷贝或网络。正文 UTF-8 编码和独立 gzip 级别 9 压缩计时另列；没有传输实测或协议头。`prefix_tokens` 为同题相对无通信的输入长度增量，`wrapper_delta` 再扣正文单独分词长度，含边界合并差异。`resources.jsonl` 按请求前后采样，显存峰值是 PyTorch 分配器进程累计值；常驻服务和固定组顺序可能影响时延。

`attempts/<id>/run.json` 记录源码提交和命令，`loaded.json` 与 `done.json` 记录环境、启动和完成；`records/000-S32.json` 等含实际编号、原始解码、摘要和耗时。`audit.py` 从归档重新构造 ChatML，对照 GPU 输入、错配、缓存长度、输出和成本。`smoke/` 或 `full/` 下 `scores.json` 是含参考和逐题分数的明细，`audit.json` 记录指纹与异常计数，`tables.json` 给出均值、中位数、线性插值 P90、原文长短两半与逐题配对比较。分数范围 0–1；按题配对重抽 10,000 次（NumPy 默认生成器，种子 42）得探索性 95% 百分位区间，`gains/losses` 是从右组换到左组时 EM 由错转对/由对转错的抽样位置。抽查仅确认管线可用。

在上文引用的两个官方仓库分别检出 `2e00731f8d0bff23dc4325161044d0ed8af94c1e` 与 `3635853403a8735609ee997664e1528f4480762a` 后，按 heavy 排队运行 `uv run --no-sync python -m longbench.check_smoke /tmp/opencode/lb-official /tmp/opencode/hp-official`（路径替换为两个可信仓库根目录）。脚本从源码中载入指定的官方函数复算 50 条预测，在临时副本中模拟最后一次原子重命名前中断，另检查篡改角色、输入、缓存及时间后能否拒绝续跑。`tables.json` 的 `endings` 按位置区分无结束符触顶、末位恰为结束符、提前结束、空回答及归一化无效回答。

百题完成后用以下只读推理记录的 CPU 命令生成全量复核材料。`postflight.py` 先验证官方仓库提交和干净状态，执行 `audit('smoke')`、`audit('full')`，逐条核对 500 条回答的官方分数，检查抽查输入与成绩的复用、源码和运行归属，生成 `$R/full/postflight.json`。F1 展示遵循官方的逐题累加顺序，最后乘 100、除以题数并 `round(..., 2)`；配对分析始终用未舍入逐题值。`model_plus_utf8_ms` 和 `model_plus_utf8_gzip_ms` 分别为逐题模型时间加编码、加编码和压缩后的算术和，不是独立端到端墙钟测量；都不含网络、解压、解码字节或分词。`attempts.*.elapsed_s` 才是各次从容器启动前至退出的实际墙钟时间，含模型加载、预热、仅前向对照和运行内记录，不含启动前的输入与权重核验。

```bash
"$NODE" "$HEAVY" wait 'LongBench HotpotQA postflight'
"$NODE" "$HEAVY" claim "$TICKET" -- uv run --no-sync python -m longbench.postflight /tmp/opencode/lb-official /tmp/opencode/hp-official
```

## 2026-12-17 本地完成记录（北京时间）

抽查 `e63a7a2ec6484b6c99755741ef8d552e` 运行 515.64 秒，全部 70 条复用。首次全量启动预检因 `check_smoke.py` 尚未提交而停止，见 `errors.jsonl`；当时尚未进入模型推理。提交后 `690913d7685e4a20ac0994189f816c1b` 从 09:29:57 到 10:29:18 用时 3,561.01 秒，新增 630 条。两次共 4,076.64 秒，不含两次间隔与外部复核。704 次资源采样中最低可用统一内存 34.39 GiB、最高温度 79°C；PyTorch 峰值分配 17.55 GiB、保留 25.73 GiB。按抽样位置从零计，036、037 的 128 词元生成耗时分别为 34.35、34.60 秒，明显高于该组中位数 14.97 秒；前向与解码均变慢，未确认原因，保留原数据。

`c70a6b5` 的复核脚本核对了全部 700 条实际输入，官方函数复算 500 条分数一致。五组按 G0 至 G4 的 F1（百分制）分别为 23.24、57.52、21.55、29.17、31.19；EM 命中 14、45、16、20、21 题。各组达到 32 词元且未出现结束符的回答为 1、5、19、11、9 条；错配另有 3 条恰在第 32 个编号结束。无空回答，保留全部输出评分。32 词元摘要 100 条达到上限；128 词元摘要 99 条达到上限，位置 031 在第 122 个编号结束。

| 本地文件 | SHA-256 |
|---|---|
| `smoke/audit.json` | `204086a0b29ff3df1bbfb4d295ca16ee240bdc0719d31cdfb572004544e2a929` |
| `full/scores.json` | `fc6513fab5949926dbb1a74179d6fadf5ca6058b88f849a878fa3ac9d060fdff` |
| `full/tables.json` | `dedb867b12a4902c4e9223762c97e0cfc1f77033b373a90cbd620d6d8b626a9a` |
| `full/audit.json` | `43fc3603cc645ee918551fb3e1cd8c549f9f80b9b6feef54c9f17e874bcf6903` |
| `full/postflight.json` | `b9893b25cb6287a988dc05a92476c39ae15a0c5cd97a0735724bd054ed233f6b` |
