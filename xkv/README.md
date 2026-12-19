# HotpotQA-bridge 上的 XKV

## 全部 5,899 道正式验证题

使用下文三组本地训练按开发集交叉熵选出的第 277 步和同一份第三方公开权重。固定种子和题序，不根据验证成绩更换检查点。先准备 C2C、kvloom 及模型和切分数据，再在 Interlat 根目录执行。注意输出目录需为新的目录。

```bash
uv run --no-sync python -m xkv.prepare_kvloom --validation
root="$HOME/xkv-runs"
out="$root/validation-5899"
mkdir "$out"
for arm in llama-qwen-70763-s0 kvloom-d kvloom-f; do
  extra=swap_evidence
  if [[ $arm == llama-qwen-70763-s0 ]]; then extra=local; fi
  bash xkv/run.sh -m xkv.evaluate "$root/$arm/best.pt" "$out/$arm.jsonl" --split validation --count 5899 --extra "$extra"
done
bash xkv/run.sh -m xkv.public_eval "$out/public" --validation
bash xkv/run.sh -m xkv.validation_report "$out" "$out/summary.json"
```

每题先跑无通信、匹配、置零、错配。独立实现另将交叉注意力输出置零，保留本地残差路径（`local`，同时提供零消息；无需理解为实际传输）。两组本地训练的 kvloom 另测同问题仅换发送端五段证据（`swap_evidence`）。两种错配都取前一题，首题取末题。公开权重对两种分配都保留全部题；上游公开脚本可能评估过原始验证集前 80 道桥接题，附排除这些题的描述统计。`validation_report.py` 按题号复查答案、错配、条数、字节数和本地无通信输出一致性。原始预测保存在 GB10 的 `~/xkv-runs/validation-5899/`，汇总提供文件及权重 SHA-256。

汇总表 `modes` 中 F1 为百分制，`em`、`unchanged`、`capped` 是完全匹配、与匹配组回答相同、生成达到上限的题数。`paired` 下每项依次为匹配减该条件的 F1 分差、95% 区间下界和上界；`margin_minus_ce` 下 `matched` 对比匹配组绝对 F1，其余键比较两次训练中匹配相对该条件的分差变化。固定错配映射，按题重抽 10,000 次（NumPy 种子 0），区间不包括换种子、错配方式或多重比较的不确定性。答案出现位置按忽略大小写且两边不紧邻单词字符的原文匹配，项目分配包含标题，上游分配只有正文；该统计不作为推理必要性的判定。

## 2026-12-19 开发集复核

`dev-scores.csv` 由 `bash xkv/run.sh -m xkv.export_dev` 从 GB10 的 `~/xkv-runs/` 导出。每行一题一个条件。`independent` 是 `llama-qwen-70763-s0`（独立实现），`public-native` / `public-project` 是 `kvloom-e`（第三方权重，两种证据分配），`kvloom-ce` 是 `kvloom-d`（第三方结构重新训练），`kvloom-margin` 是 `kvloom-f`（另加分离损失）。三次本地全量训练均用第 277 步。独立实现的命令为 `bash xkv/run.sh -m xkv.train xkv/configs/llama.json ~/xkv-runs/llama-qwen-70763-s0`。以下 D、E、F 仅用于对应本地目录。各版本按阶段开发，提交的是整合后的源码。

`none`、`matched`、`zero`、`mismatch`、`swap_evidence` 依次为无通信、本题消息、消息置零、另一题完整消息、保留问题仅换发送端证据。`source` 为发送材料来源题号，无通信留空。对每组的 `f1` 和 `em` 分别取均值乘 100；`same_as_matched` 求和得到回答原文相同的题数，`capped` 表示达到生成长度上限。导出时检查原始答案评分、记录完整性和错配关系。文件不含原始问答、预测文本或缓存。正式验证集未参与本次评估。

## 在 D 的基础上加入分离损失（F）

F 与下文 D 的配置只差 `separation`。沿用相同种子，重新初始化翻译器。令 $C_+$ 和 $C_-$ 分别为正确、替换发送端证据时，对本题同一标准答案（含结束词元）计算的逐词元平均交叉熵。接收端输入不变，两次发送都使用本题问题。负例的五段材料来自本批打乱顺序中的上一题，首题取末题。两个分支都参与反向传播，冻结模型不更新。

$$L=C_+ + \lambda\max(0,m+C_+-C_-),\qquad m=0.2,\quad\lambda=1.$$

这是额外的探索性对照。间隔单位是每词元自然对数损失。训练时记录正负交叉熵、未加权分离损失和分离损失大于零的题目比例。仍按完整开发集的正例交叉熵选检查点。除原四组对照外，在两组各自最优检查点上对同一批开发题另测仅替换证据的条件。若差距扩大，检查改善来自匹配组得分提高还是负例变差。开发集配对重抽样只用于诊断。

```bash
bash xkv/run.sh -m unittest xkv.test_xkv xkv.test_kvloom xkv.test_separation
d="$HOME/xkv-runs/kvloom-d"
f="$HOME/xkv-runs/kvloom-f"
bash xkv/run.sh -m xkv.swap_eval "$d"
bash xkv/run.sh -m xkv.train xkv/configs/kvloom-f.json "$f"
bash xkv/run.sh -m xkv.swap_eval "$f"
bash xkv/run.sh -m xkv.compare_margin "$d" "$f"
```

## 第三方复现对照（E 和 D）

在下文 GB10 环境中运行。第三方 [kvloom](https://github.com/batuhanzorbeyzengin/kvloom/tree/146ae229d3a1d5f0c2aa972aeb3096cb409b9b09) 要求 Python 3.14。`prepare_kvloom.py` 将固定提交的源码复制到忽略目录，只加 `from __future__ import annotations` 以在 3.12 延迟求值。该准备步骤使用旧环境的 PyArrow。原始训练分片放在 `~/hotpot-raw`，不读取正式验证集。E 的发送端是 `~/llama32-3b-it-kvloom` 中的 meta-llama/Llama-3.2-3B-Instruct。将 [权重仓库](https://huggingface.co/batuhanzorbey/kvloom-xkv-translators/tree/259e1a4e9502113978c9b4af516f49451c1b8e6c/translators) 的 `llama-3.2-3b-instruct__qwen3-0.6b__hotpotqa-bridge.pt` 及 `.pt.json` 放入 `~/xkv-runs/kvloom-public/`。

```bash
git clone https://github.com/batuhanzorbeyzengin/kvloom.git vendor/kvloom-xkv
git -C vendor/kvloom-xkv checkout --detach 146ae229d3a1d5f0c2aa972aeb3096cb409b9b09
uv run --no-sync python -m xkv.prepare_kvloom
bash xkv/run.sh -m unittest -v xkv.test_xkv xkv.test_kvloom
e="$HOME/xkv-runs/kvloom-e"
bash xkv/run.sh -m xkv.public_eval "$e"
bash xkv/run.sh -m xkv.paired "$e/config.json" "$e/native.jsonl" --public-protocol native
bash xkv/run.sh -m xkv.paired "$e/config.json" "$e/project.jsonl" --public-protocol project
d="$HOME/xkv-runs/kvloom-d"
bash xkv/run.sh -m xkv.train xkv/configs/kvloom-d.json "$d"
```

E 按上游 `scripts/grid_run.sh` 和 `loader.py` 近似还原前 4,000 个训练题号，从开发集前 100 题排除重合 3 题，无法凭权重元数据保证还原了全部训练题号。`native` 用上游段落分配，`project` 用项目分配和带标题段落，两者均用上游提示和同一批 97 题。直接用上游 `LatentChannel.generate` 抽查分离传输前后的输出。分数沿用本项目口径，不能直接与上游验证分数比较。

D 只替换翻译器及其计算精度，保留本项目 Llama 基础版、输入、随机种子、训练题序、更新步数及开发集选优规则。翻译器从头训练，不加载 E 的权重。上游 `XKVTranslator.forward` 在 FP32 计算。评测将发送端池化结果按 FP32 序列化，形状 `[2,28,8,3,128]`，每题 688,128 字节；这是本项目对第三方实现的传输模拟。与原始配置的 114,688 字节不等预算。评测中置零只清空池化后的发送消息，错配循环替换整个发送消息。按开发集损失选择的步数 N 对应 `dev-N.jsonl`，用 `xkv.paired` 复核。

在 Interlat 根目录运行。GB10 使用独立的 CUDA 环境，旧 ALFWorld 环境中的 PyTorch 2.4.1 在本机无法使用 CUDA。`run.sh` 通过 uv 选择已有解释器，不改动项目锁文件。实测 Python 3.12.3、torch 2.14.0+cu130、transformers 5.20.2、numpy 2.3.5。可用 `XKV_PYTHON` 指定兼容环境中的 Python。

## 输入和运行

按主仓库 `../repro/hotpot-bridge/README.md` 生成 `~/hotpot-bridge-devonly`，训练和评测启动时按 `fingerprints.json` 复核所用文件。Qwen/Qwen3-0.6B（`c1899de289a04d12100db370d81485cdf75e47ca`）在 `~/qwen3-06b-pilot`。异构配置另需 `~/llama32-3b-pilot`（Llama-3.2-3B 基础版）。配置中的路径可以替换。C2C 放在忽略的 `vendor/` 下；已有固定版本可设置 `C2C_ROOT`。

```bash
git clone https://github.com/thu-nics/C2C.git vendor/C2C-xkv
git -C vendor/C2C-xkv checkout --detach 5eac72b90faf7b3dc2638e874fe7cba1e74c8bcf
bash xkv/run.sh -m unittest -v xkv.test_xkv
run="$HOME/xkv-runs/qwen-smoke-500"
bash xkv/run.sh -m xkv.train xkv/configs/smoke.json "$run" --stop-at 10
bash xkv/run.sh -m xkv.train xkv/configs/smoke.json "$run" --resume
bash xkv/run.sh -m xkv.evaluate "$run/best.pt" "$run/dev100.jsonl" --count 100
bash xkv/run.sh -m xkv.paired xkv/configs/smoke.json "$run/dev100.jsonl"
```

首次训练需要新目录。省略 `--stop-at` 可连续训练。恢复使用 `last.pt` 中的模型、优化器、步数和固定训练题损失，重建种子确定的各轮题序并检查重放损失。`metrics.jsonl` 记录每次更新、每次检查和恢复事件。意外中断后以最近保存步为准，恢复事件之前未保存的步可能在日志中重复。`best.pt` 按已训练检查点中开发集平均损失最低者选择。输出含题号与预测的文件只保存在本机。

GB10 首轮同构烟测的 50 次更新共耗时 58.88 秒（不含加载、评估和保存）。第 10 步中断再恢复，第 50 步开发集损失最低。前 100 道开发题同时用于选检查点与调试。`paired.py` 逐题核对分数与错配关系，按题配对重抽 10,000 次（种子 0），报告 F1 分差的百分位区间，仅用于诊断。匹配比置零高 0.33 分、比错配高 1.00 分，两个区间都包含 0。还不能确认本题消息带来了收益。

## 实现与边界

- [C2C](https://github.com/thu-nics/C2C/tree/5eac72b90faf7b3dc2638e874fe7cba1e74c8bcf) 的 `RosettaModel` 管理冻结模型和缓存，并执行注入后的单段前向。`cache.py` 对双方分别预填充，避免按同一位置切分不同长度的私有证据。两端共享问题，各读五段。发送端输入普通文本，接收端使用关闭思考的 Qwen 对话模板。保留接收端最后一个提示词元，在注入后启动解码。每题重新建缓存。
- `translator.py` 继承 C2C `Projector`，按 [XKV 式 (3)–(14)](https://arxiv.org/abs/2608.20617) 对键和值共用注意力权重，按层拼接两端摘要，跨层混合后由接收端每个位置查询。输出投影零初始化，门控按位置、头、键值类型区分。层数相同用恒等映射，否则学习层间仿射映射。当前每头一个摘要向量，宽度 128，4 个注意力头，前馈层宽度为 4 倍，GELU，无 dropout。实现选择仍需在复现时核对。
- 每次前向一题，无补齐和截断。按式 (15) 对答案和结束词元计算平均交叉熵，再按题平均。冻结模型 BF16，翻译器参数 FP32、自动混合精度。AdamW，权重衰减 0.01，前 10% 更新线性预热至 1e-4，之后恒定，裁剪阈值 1。烟测取前 500 道训练题，打乱后训练一轮，每 10 题更新；前 32 道训练题和前 100 道开发题固定复测。`llama.json` 是候选异构配置（有效批量 256、一轮），需单独决定何时启动。
- `channel.py` 序列化小端 BF16，接收端预知形状，无额外头。实际传输内容为 `[键值类型, 层, KV 头, 摘要位置, 头维度]`，不传原始缓存。`evaluate.py` 对相同问题贪心生成，最多 64 词元，达到上限仍评分。无通信跳过翻译器；置零传等长全零消息；错配使用上一题摘要，首题用末题。发送端计预填充、池化与序列化，接收端含反序列化与解码，CUDA 同步，未计网络。复用消息时仅在匹配组记录发送耗时。F1 和完全匹配率均以 0–1 记录。默认只评估开发集；正式验证集需显式指定 `--split validation --count 5899`。
