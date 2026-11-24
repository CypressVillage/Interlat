# Qwen3.5-9B text communication on corrected ETO v2

## Outcome

The full run completed 140/140 valid_seen episodes, with **1 success (0.7143%)**.
There were 125 token-budget terminations, 14 action-budget terminations, and no
execution errors. No Sender plan hit its token limit. The sole successful task
was `seen_066` (pick_clean_then_place_in_recep).

This is the observed success rate under a 100-token Receiver turn budget, not an
estimate of unrestricted model performance. In 89.29% of episodes, a Receiver
turn exhausted its token budget before producing a complete action. For example,
the separate smoke run executed one valid action, then its next turn exhausted
100 tokens in the `Thought` text without producing an action. The full run did
not change its budget in response to that outcome. It is not a controlled estimate
of the benefit of text communication, nor a valid isolation of model identity or
instruction correction effects relative to older experiments.

## Fixed protocol

- Config: `configs/qwen35_text_eto_v2_20261119.yaml`.
- Runner: `eval/eval_text_communication.py`.
- Sender and Receiver: `Qwen/Qwen3.5-9B`, revision
  `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, bf16, SDPA.
- Input: `data/eval_eto_v2/valid_seen.jsonl`, all 140 canonical tasks, SHA-256
  `90959d0287f3af78f9b4d6877bfa1aa9d65045264cecbfd059c6eb1609334841`.
  The runner verifies the existing correction manifest and individual game hashes.
- Corrected `take` / `use` instructions are read directly from the saved input.
  Expert actions, fit/selection trajectories, and old Sender caches are not read.
- Sender sees only the initial task. Sampling: temperature 0.7, top-p 0.9, top-k
  50, maximum 5,000 tokens, task-specific SHA-256 seed derived from `42:id`.
- Communication: decoded Sender plan appended as ordinary initial user text;
  no adapter, latent payload, new vocabulary, or `<bop>/<eop>` delimiters.
- Native chat template, `enable_thinking=false`; ETO `Thought/Action` output
  instructions remain. Receiver uses greedy decoding, 100 tokens per turn,
  and at most 20 environment actions. Both chat-end and model EOS are stops.
- Only the first complete action line is executed. Only accepted assistant text
  and real environment observations enter subsequent history. Each turn starts
  a fresh cache because the hybrid model has recurrent state.
- Success is the environment's `won` flag, not expert-action agreement or the
  admissibility of individual commands. Execution errors remain in the denominator.
- No training, parameter updates, valid_unseen evaluation, or outcome-based tuning.

## Artifacts and verification

Local output directory:
`data/runs/qwen35_text_eto_v2_20261119/` (ignored by git).
The run took 19,420.86 seconds (approximately 5 h 24 min).

The directory contains `config.json`, `summary.json`, `state.json`, `complete.json`,
runtime source snapshots, and per-task Sender outputs, initial messages,
per-turn input/output tokens, actions, observations, and episode results.
Receiver generated 63,696 tokens over 1,105 turns; Sender generated 81,470 tokens.
The environment executed 980 actions, of which 605 were admissible. Action
admissibility is a diagnostic, not the task success metric.

On completion, a read-only audit verified all **1,527** artifact checksums from
`complete.json`, all 140 unique episode IDs, the input and runtime source hashes,
the single environment success, and all termination counts against the summary.

- `config.json`: `ba3f0c362c0d1bd97df56c3038f5adf7e84ea750f89fb2ecff1c4cf564f2351c`
- `summary.json`: `4356264a3f579273205fd476ef19d0981f805dbbea1119b557d1b6b3eae3e2d5`
- `complete.json`: `eab01e023f0b7a0c9f01216914278cd6772fe421ca508d8f592d580324b5cadb`
- Runner: `01b6872adfc307717e33c90c02fa8dec343ebabf86ebebb5bb7fd90f0d98f9d3`

Repository base commit: `c514dc8a2bfa3b20f1783ff6a7771745ce020750`.
The runner and experiment config were local additions at execution time; that
base commit alone does not contain them. The output's source snapshot and exact
hashes identify the executed code. This run has not been published or handed off
as an Exchange Note.

## Runtime and reproduction

GB10, existing torch `2.9.1+cu128`; isolated Transformers `5.3.0`, tokenizers
`0.22.2`, huggingface-hub `1.33.0`, NumPy `1.24.4`; ALFWorld `0.3.5`, TextWorld
`1.6.1`. Original `.venv`, dependency lock, and historical results were preserved.
The optional fast linear-attention kernels were absent; the model used the
PyTorch fallback. The existing PyTorch warning about GB10 capability 12.1 versus
its declared maximum 12.0 was retained in the log; the run nevertheless finished
without execution errors. This is not the repository's locked x86 environment.

After caching the pinned model revision and installing the isolated dependencies
as documented in the main README, run from `code/`:

```bash
PYTHONPATH="$PWD/data/runtime/qwen35_tf53" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run --no-sync python -u -m eval.eval_text_communication
```

Identical provenance resumes the existing directory; a new independent run must
use a new `--out-dir`. Unit tests:

```bash
PYTHONPATH="$PWD/data/runtime/qwen35_tf53" \
  uv run --no-sync python -m unittest discover -s tests -v
```

The initial smoke directory records a pre-inference API compatibility failure
(`apply_chat_template` returned a dictionary by default in Transformers 5).
The runner was fixed to request a token-ID list, with a regression test, before
the completed `..._smoke_v2` and full runs. These diagnostic directories were not
merged into the 140-task result.
