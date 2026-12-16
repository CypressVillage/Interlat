# Step 1：冻结 Receiver 的单一流程

公开 ETO 数据 → Sender 计划/latent → adapter 三分支训练 →
ALFWorld 评估 → 完整性审计和汇总。

本分支仅保留当前 Step 1 流程，不是上游联合训练方法的完整复现。
历史采集、联合训练、压缩、评估和 shell 编排流程及其 CLI 入口已移除。
从本目录使用 `uv` 运行命令；依赖以 `pyproject.toml` 和 `uv.lock` 为准，
`setup.py` 为 setuptools 入口。环境准备与平台限制见 [ENVIRONMENT.md](ENVIRONMENT.md)。

## 文件职责

- `configs/step1.yaml`：当前完整实验配置，按模型、数据准备、训练和评估分组。
- `configs/config.py`：直接读取 YAML，并展开数据和输出路径；各模块直接取对应字段。
- `utils/hashing.py`：文件哈希与 JSON 写入工具。
- `alfworld_utils.py`：canonical 游戏枚举、环境创建、观察清理与原有动作解析规则。
- `model/`
  - `receiver.py`：Receiver ChatML 渲染、监督标签与潜在消息注入；消息注入在首个 user 结束符之前。
  - `adapter.py`：适配器算子，包含原样保留的上游 AdaptiveProjection，不再依赖旧训练目录。
  - `runtime.py`：数据/latent 读取、监督位置对齐与 NLL；Base 加载、冻结边界、embedding 注入与 CE 前向在 `receiver.py`。
- `data_collection/`
  - `gen_training_data.py`：成功 ETO 子集转换、原 seed-42 的 5% selection 划分。
  - `gen_eval_tasks.py`：准备 140 个 valid_seen 初始状态，不读取专家动作作为答案。
  - `gen_sender_messages.py`：发送端采集入口；使用完整环境规则、贪心解码（最多 512 词元），缓存明文规划、规划隐状态和提示词预填充隐状态。
  - `replay_eto_trajectories.py`：公开轨迹在当前环境的重放审计；规范化观察比较，不修改动作、不筛除失败轨迹。
- `train/train_step1.py`：唯一的三分支训练入口；内含 latent-prefix/text-suffix 混合、CE、负 JS、KL 和 cosine 对齐；默认 3 epochs、无时间上限，选择集 NLL 选 checkpoint。
- `eval/`
  - `eval_adapter.py`：唯一的评估入口；initial/best/last、原有七组对照与 20-action 上限。
  - `summarize_results.py`：核验输入、缓存、checkpoint、续训日志和评估结果，再生成报告。
- `docs/`：执行规范、来源记录与历史证据。

## 环境与执行顺序

### 实验配置

默认使用 [`configs/step1.yaml`](configs/step1.yaml)，数据输入目录统一由 YAML 指定。
调整模型、学习率、batch、epoch、损失权重或数据路径，只需修改 YAML，不再修改实现代码。
当前默认配置的 Base 与缓存使用 `bfloat16`。
Adapter 参数量由配置维度计算，不再手填常量。

建立另一次实验时，复制整个文件，并使用独立的 `data.paths.run_dir` 和（需要重新划分时）
`data.paths.prepared_dir`；每份 YAML 都必须完整，不使用隐藏的配置继承。
保持现有模块布局，不为此次配置整理迁移到 `src/`。

```bash
cp configs/step1.yaml configs/my_experiment.yaml
# 修改 my_experiment.yaml 中的参数和输出目录；各阶段使用同一配置。
uv run --no-sync python -m data_collection.gen_sender_messages --config configs/my_experiment.yaml
uv run --no-sync python -m train.train_step1 --config configs/my_experiment.yaml
uv run --no-sync python -m eval.eval_adapter --config configs/my_experiment.yaml --selection
uv run --no-sync python -m eval.summarize_results --config configs/my_experiment.yaml
```

所有数据准备入口也支持 `--config`。YAML 相对路径以 `code/` 为基准；
`${data.paths.run_dir}` 等字段引用会递归展开，支持嵌套字典和列表；完整字段引用保留原值类型。
以 `_dir` / `_path` 结尾的字段自动按路径处理，相对路径以 `code/` 为基准；
既有的 `alfworld_games`、`train_latents`、`eval_latents` 保留路径语义。
新增符合命名约定的路径字段无需再修改读取器；`name_or_path` 保留 Hugging Face 模型标识语义，
不自动转成绝对路径，其他普通字符串也不转换。
循环引用会报错；不额外做实验字段、类型或范围校验。
公共根目录集中在 `data.paths`，也供训练和评估输出引用，不再设置顶层 `paths`。
`data` 内按准备环节划分为 `source`（原始数据）、`replay`（重放审计）、
`successful`（成功筛选）、`split`（转换与划分）、`eval_tasks`（评估任务准备）和
`collection`（Sender 计划与 latent 采集）；采集参数不再作为顶层分组。
支持 `${data.successful.output_dir}` 等多级路径引用。
配置读取器只读取 YAML，不再读取 `PREPARED` / `RUN` 环境变量。
现有命令行仅覆盖其对应入口选项，不会把一个阶段的 `--out-dir` 自动传给下一阶段；
正式实验建议统一改 YAML。`--smoke`、`--resume-epoch` 和诊断参数仍是执行控制选项。

各阶段的 `config.json` 或 manifest 保存 `experiment.settings`（路径展开后的完整 YAML）
与 `experiment.arguments`（含命令行覆盖的实际入口参数）；训练 checkpoint 也携带该记录。
续训继续使用原有的源码与数据哈希核验；旧产物必须使用原代码快照，不修改旧记录。
本次仅整理配置，未启动训练或改变默认实验目标。

### 2026-11-09 完整训练配置

[`configs/step1_full_20261109.yaml`](configs/step1_full_20261109.yaml) 沿用 18 步检查的训练参数：
batch 16、3 epochs、峰值学习率 1e-5、3% warmup、无时间/更新步数上限。
复用 `data/prepared/` 的 2,244 条 fit / 118 条 selection 和
`data/runs/frozen_receiver_v1/latents/` 的 Sender 缓存，从相同种子重新初始化 adapter。
新运行输出到 `data/runs/frozen_receiver_full_20261109/train/`，计划 423 次更新、13 步 warmup。
保存每 25 步及每个 epoch 的 checkpoint，初始化和各 epoch 的 selection NLL 用于选择最佳模型。

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync python -u -m train.train_step1 \
  --config configs/step1_full_20261109.yaml
```

GB10 使用 `ENVIRONMENT.md` 中记录的 GPU 环境（torch 2.9.1+cu128），运行命令保留
`--no-sync`；锁文件的 torch 2.4.1 在本机 ARM 上会解析成 CPU 版本，不能用于本次训练。

预处理和运行根目录分别由 YAML 的 `data.paths.prepared_dir`、`data.paths.run_dir` 配置。
默认路径为 `code/data/prepared` 和 `code/data/runs/frozen_receiver_v1`；修改根目录请编辑配置文件。

```yaml
data:
  paths:
    prepared_dir: data/prepared
    run_dir: data/runs/frozen_receiver_v1
```

1. 重放公开轨迹并保留完整审计，再导出成功子集、转换数据与固定划分
```
uv run --no-sync python -m data_collection.replay_eto_trajectories
uv run --no-sync python -m data_collection.filter_successful_eto
uv run --no-sync python -m data_collection.gen_training_data
uv run --no-sync python -m data_collection.gen_eval_tasks
```

2. 分别采集训练/selection 与 valid_seen 缓存
```
uv run --no-sync python -m data_collection.gen_sender_messages
uv run --no-sync python -m data_collection.gen_sender_messages --split eval
```

发送端提示词中的 `data_collection/alfworld_inst.txt` 原样取自 Interlat `66a89cb` 的
`eval/alfworld/eval_agent/prompt/instructions/alfworld_inst.txt`。采集配置记录规则文件路径、内容和 SHA-256。
新缓存默认写入 `sender_rules_20261115/` 下的独立目录；不能续跑旧采样缓存。逐题 `.pt` 仍保存
与规划词元对齐的最后一层隐状态；`prefill/` 保存完整提示词的最后一层隐状态（不含填充位置），
逐题 JSON 记录提示词、词元 ID、形状及两份张量的 SHA-256。

3. 训练与独立任务评估（旧版流程；按 11 月 15 日方案，Step 0 检查节点通过前不启动 Step 1 训练）
```
uv run --no-sync python -m train.train_step1
uv run --no-sync python -m eval.eval_adapter --selection
```

4. 核验并汇总；不依赖已删除的编排脚本或 pipeline_complete.json
```
uv run --no-sync python -m eval.summarize_results
```

### 轨迹重放审计

审计直接读取 YAML 的 `data.source.eto_path` 和包含 `train/` 的 `data.source.alfworld_games` 目录。
输出目录（默认 `data/runs/frozen_receiver_v1/replay/`）必须是新目录。审计不加载模型、不使用 GPU，也不额外限制动作步数；
执行原始动作直到轨迹结束或环境终止。失败和异常均逐条保留，不用于自动过滤样本。

输出为 `replay.jsonl`（每条轨迹的成功状态、初始观察匹配、观察差异和异常）、
`summary.json`（汇总）及 `config.json`（来源、代码哈希、依赖版本）。
`gen_training_data.py` 默认读取成功子集，并按 ID 从配置的审计目录中的 `replay.jsonl` 附加审计信息、校验成功状态。
审计不证明该公开数据就是论文最终训练数据，也不是模型成功率评估。

首次检查可加 `--limit 2`；这只重放前两条，不能直接供全量数据转换使用。
全量运行省略 `--limit`。已有结果不会被覆盖。

### 独立导出成功轨迹

如需成功示范子集，在全量审计后运行：

```bash
uv run --no-sync python -m data_collection.filter_successful_eto
```

脚本核验源数据和审计哈希、完整性及 ID 一一对应，仅保留 `success=true`、
`reason=won` 且无执行/关闭错误的原始记录，不要求中间观察完全匹配。
默认输出 `data/runs/frozen_receiver_v1/successful_eto/alfworld_sft_successful.json` 和来源/筛选 manifest；
保留原始记录内容及顺序，不覆盖已有目录，不修改原数据或审计。
这只是当前环境回放成功子集，不是模型评估结果，也不代表论文最终训练数据。
数据源路径配置在 `data.source`；成功子集只配置 `data.successful.output_dir`，
文件名固定为 `alfworld_sft_successful.json`，不再单独配置 `output_path`。
划分程序直接从 `data.successful.output_dir` 读取 `alfworld_sft_successful.json`，不再单独配置输入目录。
`data.split.output_dir` 指定划分输出目录，默认引用 `data.paths.prepared_dir`；
划分程序固定写入 `fit.jsonl`、`selection.jsonl` 和 `manifest.json`，采集、训练及评估从该目录读取对应文件。
审计只配置 `data.replay.output_dir`，记录文件固定为该目录下的 `replay.jsonl`，
不再单独配置 `audit_path`。评估输入使用 `data.eval_tasks.output_path`。
导出不会自动重新划分；随后运行 `gen_training_data`，它要求源数据全部为审计成功记录。

## 续训

短程稳定性检查可用 `--stop-after-updates 5`：只停止执行，不缩短由全量 fit 和
`--epochs` 决定的学习率日程。不要用 `--smoke` 代替真实 batch/warmup 检查。
`--diagnostic-probes <JSON>` 接受形如
`[{"id":"alfworld_287","latent_fraction":0.1},{"id":"alfworld_1470","latent_fraction":0.5}]`
的固定 fit 样本配置，逐步记录纯 latent NLL、混合 NLL、消息变化及末层投影变化，
并保存每步 checkpoint；探针不用于选择 checkpoint，测量恢复训练模式和 RNG 状态。
不足一个 epoch 的短程 checkpoint 不适用于当前仅支持完整 epoch 边界的续训入口。

2026-11-05 起，默认取消训练时间上限（`--max-hours 0`）；仍可显式设置正数作为可选上限。
默认 epoch 数仍为 3，这是本地实验预算选择，不是由论文推导出的数值；作者公开 `train.sh` 默认为 10。
训练错配分支仅替换 latent，文本计划保持当前任务不变。donor 的原始 latent 在进入 adapter 前
按当前任务通信长度截断，或重复后截断并加标准差 0.01 的高斯噪声；等长不加噪声。
混合方式改为作者公开代码的 latent 前缀/当前任务文本后缀，均匀采样 latent 比例
`r ∈ {0.1,0.2,...,0.9}`，切分点为 `round(r*L)`；匹配与错配使用同一比例。
比例不采样 0 或 1，但极短序列经取整仍可能没有某一通道的位置。
匹配和错配分支仍均保留梯度。评估对照的构造未随本次修改。

2026-11-05 起，辅助损失权重改用作者公开代码的范围与按损失调整方式：
`lambda_sep = 0.01 + 0.49 * clip(max(0, 0.69 - JS) / 0.69, 0, 1)`，
`lambda_align = 0.01 + 0.04 * clip((KL + cosine_distance) / 4, 0, 1)`。
按每条样本完整监督位置的损失计算系数，再按监督 token 数累积梯度；保留系数的梯度。
本次只对齐权重机制，仍使用负标准 JS、KL(matched||text) 和 logits cosine，
不采用作者不同的 divergence、KL 方向或内部 0.7/0.3 系数，不能称为完整复现作者损失。
日志保存逐样本系数、token 加权平均系数和实际总损失。旧线性权重 smoke 结果仅对应旧代码，
不改写既有记录或使用旧 checkpoint 续训新目标。

使用相同数据、配置与源码，从完整 epoch 边界继续；输出目录必须是新目录。

```bash
uv run --no-sync python -m train.train_step1 \
  --out-dir data/runs/frozen_receiver_v1/continued_train \
  --epochs 3 --resume-epoch data/runs/frozen_receiver_v1/train/epoch_01.pt
```

- `--epochs 3` 是总共三轮，不是额外三轮；保留已有 AdamW 重建语义，不声称完整恢复优化器/RNG。
- 必须保留来源目录的 `initial.pt`、`best.pt`、epoch checkpoint 与 `training.jsonl`。
- 新目录继承历史最优 checkpoint 的真实权重、NLL 与 step，初始化也参与比较；同分保留较早版本。
- 如果来源 `best.pt` 来自续训点之后，拒绝该回退续训，避免混入未来选择结果。
- 数据、源码及 checkpoint 的严格校验不会因整理而放宽。旧路径/旧版本运行应使用原代码快照，
  不要修改旧 manifest 或跳过哈希。现有实验产物未移动或重写。
- 评估续训目录时将 `--train-dir` 指向新目录，评估输出另选新目录；汇总时传入对应
  `--train-dir`、`--eval-dir`。汇总会追溯并校验父运行日志，只计入续训起点之前的更新。

## Receiver 动作说明修正

修正后的数据已经落盘：训练/selection 在 `data/prepared_eto_v2/`，评估输入在
`data/eval_eto_v2/valid_seen.jsonl`。后续 Sender、训练和评估直接读取 YAML 选择的
JSONL 文件，不再执行提示词修正，也不需要再次生成这些数据。

`data_collection/fix_eto_instructions.py` 是手动执行的一次性脚本：从原始 prepared
输入复制到新目录，只把首条 user 消息动作列表中的 `task {obj} from {recep}` 改为
`take {obj} from {recep}`，把 `toggle {obj} {recep}` 改为 `use {obj}`。
它不重放环境、不运行模型、不修改原始 ETO、轨迹动作、观测或 Sender 任务。
常规 `gen_training_data.py`、`gen_eval_tasks.py` 恢复原有职责，不调用该脚本。

现有 YAML 保持不变。后续新建 YAML 可以自行指定输入目录，例如下面的字段；
路径从 YAML 读取，不在 Python 中硬编码，也不增加提示版本参数：

```yaml
data:
  paths:
    prepared_dir: data/prepared_eto_v2
  split:
    output_dir: ${data.paths.prepared_dir}
  eval_tasks:
    output_path: data/eval_eto_v2/valid_seen.jsonl
```

在新的完整配置中设置这些字段即可直接使用已有修正数据。只有需要从另一份原始
prepared 输入重新制作时，才手动执行下面的一次性命令（输入、输出路径均从 YAML
读取；目标必须是不存在的新文件，不会覆盖现有数据）：

```bash
uv run --no-sync python -m data_collection.fix_eto_instructions \
  --source-config configs/step1_full_20261109.yaml --config configs/my_experiment.yaml
uv run --no-sync python -m unittest discover -s tests -p 'test_fix_eto_instructions.py' -v
```

`data/prepared_eto_v2` 和 `data/eval_eto_v2/valid_seen.jsonl` 已生成，不能原路径覆盖重跑。
fit 2,244 条、selection 118 条和 valid_seen
140 条逐条验证：只改变初始 user 消息的两条规则，并增加 `receiver_prompt_version`
字段，ID、顺序、划分、Sender 任务、轨迹监督与观测完全保留。140 个游戏的实际动作
模板核对通过。一次性脚本记录源文件、源/目标配置与输出哈希；原有落盘文件的 manifest
保留生成时的记录，不为本次代码整理改写。
原始 ETO、旧派生输入、checkpoint、缓存配置和旧实验清单等 18 个受保护文件前后哈希
一致。详细验证见 `data/eval_eto_v2/validation.json`。

不提供运行时提示版本开关，不自动切换已有 YAML 的数据目录。
`eto-actions-v2` 仅作为产物中的修正记录，不是运行时开关。原始 ETO 和既有结果不变。
新实验使用新建 YAML；旧运行使用其保存的原配置和源码。本次没有启动训练或模型评估。
后续实验使用新结果目录，不得与原提示的结果混合或覆盖。Sender 任务虽未变，旧缓存
manifest 仍记录旧输入的哈希，不得直接改旧 manifest 绕过一致性检查；如复用缓存，
需单独记录并验证 Sender 输入不变的关联，不把 Receiver 提示的修正冒充旧实验续跑。

## Step 0 数据与评测输入准备

从 `code/` 运行下列命令。配置 `configs/step0.yaml` 读取已有的 ETO 成功轨迹及重放审计，输出到独立的 `data/runs/step0/`；不改写历史数据或旧实验配置。训练数据按 `game_file` 划分（种子 42，约 5% 游戏用于内部验证），`prepared/manifest.json` 记录轨迹数、专家回应轮数、两侧游戏数和 `game_file_split.json` 的 SHA-256。两种输入都只应用 `take` / `use` 修正，不附加规划或其他提示。

```bash
uv run --frozen python -m data_collection.gen_training_data --config configs/step0.yaml
uv run --frozen python -m data_collection.gen_eval_tasks --config configs/step0.yaml
uv run --frozen python -m eval.no_comm --config configs/step0.yaml --validate-only
uv run --frozen python -m unittest discover -s tests -p 'test_step0_data.py' -v
```

前两条命令只生成数据，不运行模型；第二条会重置 140 个 `valid_seen` 游戏以读取初始观测，可能需要几分钟。同一路径不会覆盖已生成的输入。发送端的规则已经同步修正；后续用同一配置运行 `data_collection.gen_sender_messages --split eval`，在独立路径生成规则完整、上限 512 词元的规划。

### Step 0 接收端低秩适配微调

训练使用 `fit` 中的专家回应，以 `selection` 的回答词元负对数似然（NLL）选择检查点。每个训练样本只预测当前专家回应及其结束词元；之前的任务规则、动作和观测只作为输入。只更新低秩适配参数，不加载通信适配器。底模使用固定 revision 的本地缓存；不更换模型或自动下载权重。

先检查输入，再在支持 CUDA 的训练环境中尝试两次参数更新。下面的输出目录必须是新目录；GB10 保留自己的 CUDA 环境，不要用 `uv sync` 覆盖。

```bash
uv run --no-sync python -m train.train_step0_receiver --check-inputs
uv run --no-sync python -m train.train_step0_receiver --smoke \
  --out-dir data/runs/step0/receiver_train/smoke_seed0
```

烟测包含两个训练回应和两个内部验证回应，跑一轮。产物包括 `run_manifest.json`、`metrics.jsonl`、`best_adapter/` 和合并后的 `receiver_step0_smoke/`；导出成功才写 `complete.json`。随后用下文的 SGLang 单题命令重载该目录，检查动作是否能解析、环境能否处理动作并把真实反馈传入下一轮。这两项检查都不用于估计任务成功率。正式训练只在烟测汇报后使用 `--full` 和新的输出目录，导出目录名为 `receiver_step0_frozen/`。

### 2026-12-03 A100 全量微调准备

**完成状态（12 月 4 日）**：3 轮、7,953 次更新及冻结导出已完成；内部验证最佳为第 5,302 步，NLL `0.29087453`。实际保存的合并模型在完整内部验证集上的 NLL 为 `0.29042364`，但逐词元数值不完全相等，尚未进行环境成功率评测或正式检查节点验收。详细结果、合并诊断和复核入口见 [本轮运行记录](docs/runs/2026-12-03-step0/README.md)。以下命令是复现说明，不要原路径重复执行覆盖产物。

**任务评测更新（12 月 5 日）**：两组在同一批 `valid_seen` 140 题上完成无通信评测，未微调成功 54/140（38.57%），微调后成功 107/140（76.43%），提高 37.86 个百分点；均无执行异常。63 题由失败变成功、10 题由成功变失败。详见[同题评测记录](docs/runs/2026-12-05-step0-paired-no-comm/README.md)。这不是通信增益或未见任务结果，正式 Step 0 检查节点尚待明文规划对照与独立复核。

本机运行配置为 `configs/step0_a100_20261203.yaml`，训练参数沿用导师 12 月 1 日确认的方案：固定版本的 `Qwen2.5-7B-Instruct`、低秩适配 rank 16 / alpha 32、种子 0、3 轮、每次更新累积 8 个专家回应、峰值学习率 `1e-4`、4% 预热和余弦衰减。每半轮及轮末计算完整内部验证集的回答词元 NLL，保存该次检查点，并按内部验证 NLL 保存最佳适配器。真实环境成功率不用于选择本轮检查点。

原始 ETO 数据使用 `data/eto/alfworld_sft.json`（SHA-256：`9bc9720466cdbae9da26f60ab61ccdd34ae2d1e8c9f1b2ca5a1acb6606f66972`），在本机链接到 `/home/share/latent/alfworld/derived/eto-sft/alfworld_sft.json`。游戏数据为 `data/json_2.1.1/`，链接到本机 SSD 的 `/tmp/opencode/step0-a100-data/json_2.1.1/`：从共享目录的原始 ZIP 解压，仅复制 `train` 和 `valid_seen`，不提取或运行 `valid_unseen`。`ssd_data_manifest.json` 记录压缩包哈希和与中断重放逐游戏核对的结果；原始数据不改写。先完整重放，再保留环境判成功的原始轨迹，按游戏实例隔离划分训练与内部验证。重放结果不同于此前的 2,362 条成功轨迹，或划分不是 2,244 / 118 条时，应停止检查，不能直接沿用此前统计。

```bash
uv sync --frozen
uv run --frozen python -m unittest discover -s tests -p 'test_step0_training.py' -v
uv run --frozen python -m data_collection.replay_eto_trajectories --config configs/step0_a100_20261203.yaml
uv run --frozen python -m data_collection.filter_successful_eto --config configs/step0_a100_20261203.yaml
uv run --frozen python -m data_collection.gen_training_data --config configs/step0_a100_20261203.yaml
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false \
  uv run --frozen python -u -m train.train_step0_receiver \
  --config configs/step0_a100_20261203.yaml --full \
  --out-dir data/runs/step0_a100_20261203/receiver_train/full_seed0 --cuda-memory-limit-gib 28
```

输出统一在 `data/runs/step0_a100_20261203/`（git 忽略）。数据来源、重放与切分哈希分别保存在对应目录的 manifest；实际启动流程还保存 `preflight.json` 和 `source_snapshot/`，用于核验当前本地修改。训练日志在 `receiver_train/full_seed0/metrics.jsonl`，最佳适配器为 `best_adapter/`，各次内部验证检查点为 `adapter_update_*/`。预计运行数小时至数十小时，实际取决于共享 GPU 与磁盘负载。仅训练、合并导出全部成功后才生成 `complete.json`；文件与命令的存在不表示训练已经完成。

本轮不运行 `valid_unseen`、不改变提示词、不训练发送端或 Step 1 适配器。全量训练后的正式检查节点仍需完成 `valid_seen` 上无通信与明文规划配对评测、失败归因及 cenzh 独立复核；本机自动检查不代替该独立复核。

### Step 0 无通信评测（SGLang）运行方式

评测进程不再加载模型权重，只用本地分词器生成输入词元 ID；SGLang 接收这些 ID，返回生成词元和停止原因。仍使用贪心解码、每轮 512 词元、每题 20 步，不传思考模式选项。每轮以首个完整 `Action:` 行、结束词元或预算到达为界，只把接受的助手文本和真实环境反馈加入对话。训练、发送端数据生成和历史诊断不切换引擎。

微调完成后，先在独立的 SGLang 环境启动本地合并模型；不要把 SGLang 安装到项目锁定环境。服务须以 BF16 加载，不量化，且 `--model-path` 和分词器路径必须与评测看到的 checkpoint 绝对路径相同。容器部署时，把模型目录以同一绝对路径挂载进容器。以下是 GB10 上用本地 SGLang 镜像起独立服务的示例（确保 GPU 有足够空闲内存，不停止或复用其他模型的服务）：

```bash
CKPT=$(realpath /path/to/merged-receiver)
docker run --rm --gpus all --network host --shm-size 2g \
  --mount "type=bind,source=$CKPT,target=$CKPT,readonly" \
  lmsysorg/sglang@sha256:febfb971c7352570fc445c466ebd6ffc9d896024958e544a60f2137fd85856b1 \
  uv run --no-project --offline --python /usr/bin/python3.12 python -m sglang.launch_server \
  --model-path "$CKPT" --tokenizer-path "$CKPT" --host 127.0.0.1 --port 31009 \
  --dtype bfloat16 --kv-cache-dtype bfloat16 --attention-backend triton --sampling-backend pytorch
```

服务就绪后，从 `code/` 在另一终端执行单题试跑（GB10 使用现有环境的 `uv run --no-sync`）：

```bash
CKPT=$(realpath /path/to/merged-receiver)
uv run --no-sync python -m eval.no_comm --config configs/step0.yaml \
  --receiver-checkpoint "$CKPT" --limit 1 --out-dir data/runs/step0/eval/no_comm_sglang_smoke
```

服务地址不同时传 `--sglang-url`。全量评测去掉 `--limit` 和 `--out-dir`，默认写入 `data/runs/step0/eval/no_comm_sglang/`。输出配置记录 SGLang 版本、服务设置和 checkpoint 元数据哈希；不得与旧引擎结果续跑混用。服务请求失败会中断运行，不把该题记成模型失败；修复服务后可用相同配置续跑。`--validate-only` 不需要启动服务。

### Step 0 全房间巡检与盲摘要（GB10）

[巡检实验运行记录](docs/runs/2026-12-15-inspection/README.md)包含数据重建、评测命令、源码校验和环境回放。20 题抽查约 2 小时 21 分，140 题全量约 15 小时 14 分。原始运行记录位于 `data/runs/room_inspection_local_20261215/`。

### Step 0 纯容器名称对照（GB10）

沿用实验 A 的 `valid_seen` 140 题、容器清单、错配映射、原始 7B 和第 5,302 步微调 7B。只在首轮用户消息末尾附一句 `The {container} holds at least one instance of the target object type.`，不调用发送端，不附规划步骤。两套接收端各跑匹配和错配两组，共 560 回合；不重跑无通信和四阶段规划。依赖原实验保存在本机的 `sender_inputs.jsonl`、`full_plans.json` 和 `receiver_full/`，以及相同的本地模型与 SGLang 镜像。运行预计数小时，取决于共享 GPU 负载。

```bash
OUT=data/runs/container_only_local_20261208/receiver_full
uv run --no-sync python -u -m eval.run_information_asymmetry_local \
  --container-inputs data/runs/information_asymmetry_local_20261207/sender_inputs.jsonl \
  --port 31131 --out "$OUT"
uv run --no-sync python -m eval.compare_container_hints "$OUT"
```

每组保存运行配置、逐题记录和完成标记。汇总脚本仅接受完整运行，核验旧基线、四组新评测的初始提示与评测设置，再输出 `verified_comparison.json`，包含四列总成功率、六类任务分组和同题成败变化。输出目录不入 Git。不运行或读取 `valid_unseen`。

## Qwen3.5-9B 纯文本通信诊断

`configs/qwen35_text_eto_v2_20261119.yaml` 和 `eval/eval_text_communication.py`
用于修正后的 140 个 valid_seen 任务。Sender 和 Receiver 都使用固定 revision 的
Qwen3.5-9B；Sender 只看初始任务并生成计划，计划以普通文本附在初始 user 消息末尾。
不训练、不使用 adapter、潜在消息、专家动作或旧 Sender 缓存，也不添加 `<bop>/<eop>`。

使用模型原生聊天模板，`enable_thinking=false`；Receiver 仍按修正 ETO 的
`Thought/Action` 格式作答，贪心解码，每轮最多 100 token，每任务最多 20 个动作。
Sender 沿用 temperature 0.7、top-p 0.9、top-k 50、最多 5000 token 和逐任务种子。
Qwen3.5 含循环状态，不能直接沿用旧评估器的 KV cache 回滚；这里每轮重新编码已接受的
历史，只保留第一个完整动作行与真实环境反馈，不把模型虚构的后续观察送回模型。

GB10 原环境的 Transformers 4.46.3 不支持该模型。新依赖仅安装到被 git 忽略的
`data/runtime/qwen35_tf53/`，通过 `PYTHONPATH` 加载，保留原 `.venv`、torch 和锁文件：

```bash
uv --no-config pip install --target data/runtime/qwen35_tf53 \
  --index-url https://mirrors.aliyun.com/pypi/simple/ transformers==5.3.0 numpy==1.24.4
# 先将 YAML 指定 revision 的 Qwen/Qwen3.5-9B 下载到 Hugging Face 缓存。
PYTHONPATH="$PWD/data/runtime/qwen35_tf53" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run --no-sync python -u -m eval.eval_text_communication
```

首次调试可使用 `--limit 1 --out-dir data/runs/qwen35_text_eto_v2_20261119_smoke`；
正式运行不加 `--limit`。输入校验以 `data/eval_eto_v2/validation.json` 中的 SHA-256
为准，另外逐个核验游戏文件。配置、源码快照、依赖版本、Sender 文本及 token、
每轮真实输入 token、输出、实际动作和反馈保存在独立输出目录。相同命令可续跑，
来源不一致时拒绝复用目录；`state.json` 区分运行、失败和完成，只有最终完整运行才写
`complete.json`。`summary.json` 的任务完成率由环境 `won` 判定；执行错误单列且不从
分母悄悄排除，触及 token/动作上限和 Sender 截断也有记录。

这是单次文本通信测试，不是文本通信增益的对照实验；模板、通信边界和模型都与旧实验
不同，不能将差异单独归因于模型或动作说明修正。实际结果以输出目录中的完成状态和
汇总为准，配置与脚本本身不表示评估已完成。

本次完整运行已结束：成功 **1/140（0.71%）**，125 个任务因每轮 100 token 上限而
停止，14 个达到 20 步上限，无执行错误。该成功率仅对应上述固定预算；不能当作
不受预算限制的模型能力。完整运行记录、哈希和复现条件见
[运行清单](docs/runs/2026-11-19-qwen35-text/README.md)。

### Qwen3.5-9B 无通信对照

`eval/no_comm.py` 只读取专用配置 `configs/qwen35_no_comm_eto_v2.yaml`。
默认使用相同的修正版 `valid_seen` 140 题和冻结模型版本，保持原接收端动作说明，
每轮最多 1,000 词元、每题最多 20 个动作。不调用发送端，不加载适配器，移除首轮末尾的规划引导语。

沿用上节的 Transformers 5.3.0 环境和本地模型缓存，从 `code/` 运行：

```bash
PYTHONPATH="$PWD/data/runtime/qwen35_tf53" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run --no-sync python -u -m eval.no_comm --limit 1 --out-dir data/runs/qwen35_no_comm_eto_v2_smoke
```

全量运行去掉 `--limit` 和 `--out-dir`，默认输出到 `data/runs/qwen35_no_comm_eto_v2/`。
每题的 `episode.json` 记录初始消息、每轮输入输出词元、动作、环境反馈和终止原因；
`summary.json` 汇总成功率和失败原因，`state.json` 记录进度。相同配置、输入、源码和依赖版本可续跑，
已落盘的题不会重跑；如需改参数或重跑个别错误题，使用新的输出目录。
若只想试跑时打开模型原生 thinking，加 `--enable-thinking` 并指定另一输出目录；
该开关不改变 YAML 的默认设置，生成预算仍包括 thinking 词元。

## 规范与历史

当前模块直接位于本目录，命令使用 `python -m data_collection.…`、
`python -m train.train_step1` 和 `python -m eval.…`，不提供旧 `scripts` 或 `step1` 兼容入口。
源码哈希使用根目录模块路径（如 `train/train_step1.py`）；目录迁移不是旧 checkpoint 的兼容转换。
旧运行须使用其原始源码快照，不改写 manifest、不放宽续训校验。

2026-11-03 按用户要求清理了本地历史实验产物，包括旧 fit/selection、latent、
adapter checkpoint、重放结果、日志与环境诊断；原始 ETO 和 ALFWorld 已迁入上述
固定目录，预训练模型缓存保留。历史文档里的旧产物路径仅为来源记录，本地已不存在。
清理没有启动新实验；重跑需从重放审计和数据转换开始。
原始数据路径为 `data/eto/alfworld_sft.json` 与 `data/alfworld/json_2.1.1/`。

- [执行规范与解释边界](docs/FROZEN_RECEIVER_V1.md)
- [论文/公开代码来源核验](docs/PAPER_ALIGNMENT.md)
- [历史记录](docs/HISTORY.md)：旧命令、旧测试结果和一次性脚本只作为历史证据，不是当前入口。
