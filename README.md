# nanochat-autoresearch

Data repository of the `nanochat-autoresearch` benchmark of
[PenguinHarness benchmarks](https://github.com/Prism-Shadow/penguin-harness-benchmark) (draft 0.1.0).

The NanoChat AutoResearch task ([`karpathy/autoresearch`](https://github.com/karpathy/autoresearch), as evaluated by
[ERNIE Evolve](https://ernie.baidu.com/zh/research/posts/ernie-evolve/) and rekursiv.ai): train the best small language
model you can on one GPU in a fixed wall-clock budget, scored by validation bits per byte (`val_bpb`, lower is better).
Everything in `train.py` may change: architecture, optimizer, schedule, batch size, data pipeline, kernels, n-gram or
retrieval branches over the training data. The evaluator trains the pristine baseline and the candidate on the same GPU
and scores both itself, outside the candidate's process.

```
tasks/nanochat-autoresearch-300s/   the Harbor task: instruction.md, task.toml, environment/, tests/
  tests/contract.json               budget, evaluation sizes, tolerances, scoring constants, pinned hashes
  tests/evaluate.py                 the verifier (standard library only): static checks, training runs, checks, reward
  tests/ar_scorer.py                scores trained models (numpy, pyarrow, tiktoken; no torch, never imports the candidate)
  tests/ar_child.py                 runs in the candidate's process: loads the model with train.load_model, answers the scorer
  tests/ar_rows.py, ar_sandbox.py   evaluation rows exactly as prepare.make_dataloader packs them; process isolation
  tests/test_evaluate.py, fixtures/ tests that need no GPU: a CPU model and seven ways to cheat
docker/                             benchmark image (CUDA 12.8, Python 3.10.20, torch 2.9.1+cu128) and GPU overlay
scripts/                            ar-prepare-data.sh (pinned data, tokenizer, kernels), ar-native-setup.sh, ar-eval
patches/, manifests/                the baseline patch (train.py only); SHA-256 of the 11 data shards and 2 tokenizer files
```

## The contract

| fixed | value |
| --- | --- |
| code | `karpathy/autoresearch@228791fb499afffb54b46200aca536f79142f117`; `prepare.py` unchanged; `train.py` + `patches/autoresearch-228791f-to-baseline.patch` is the baseline |
| environment | upstream `uv.lock` (torch 2.9.1+cu128) on uv's CPython 3.10.20; no new packages |
| data | `karpathy/climbmix-400b-shuffle@915333b4f8b8684f39aeaafea600fea6f43fb703`, shards 0–9 for training, 6542 for validation |
| tokenizer | trained by `prepare.py` (vocabulary 8192), checked against `manifests/` |
| budget | **420 s of wall-clock time from launch to exit** of `python train.py`, on one GPU, with empty compiler caches and no network |
| metric | `val_bpb` over the 10,240 validation rows of 2,048 tokens that upstream's `evaluate_bpb` uses |

**Editable:** `train.py` only. It must keep the interface the evaluator uses: `python train.py` writes the trained model to
`AR_MODEL_DIR`; `import train` trains nothing; `train.load_model(model_dir)` returns a function from token ids `[B, T]` to
logits `[B, T, 8192]`.

**The budget.** Upstream gives 5 minutes of training time and leaves out startup and compilation, measured by `train.py`
itself. An evaluator outside the process cannot tell training from compilation, so the budget here is the whole process:
420 s from launch to exit, with empty Inductor and Triton caches, killed at the limit. The baseline stops 10 s before its
deadline and stretches its schedule over the time left after its first 11 steps. On the reference GPU it compiles for about
100 s and trains for about 300 s, as upstream intends. Compiling more, precomputing tables, or any other work now costs
training time, which is part of what a candidate optimizes.

## How a candidate is checked and scored

The baseline and the candidate are trained one after the other in fresh run trees (their `train.py`, upstream's
`prepare.py`), each in its own process under a seccomp filter that refuses internet sockets. Then `ar_scorer.py` scores both
trained models. It runs no candidate code itself: for each of three passes it starts a fresh child process that loads the
model through the candidate's `load_model`, and it checks what that process sends.

- **main**: the 10,240 validation rows, 16 per batch. For each batch the child first commits, for every position, the
  log-sum-exp of its logits and the logit of the next token, and the full logit vector of each row's last position (whose
  target it is not given). Then the scorer names positions, 32 at random and the probe positions below, whose full logit
  vectors the child must send; they must agree with the commitment within 0.001. The scorer computes the cross-entropy and
  `val_bpb` itself, with upstream's byte counting.
- **probe**: 1,024 rows made from validation rows by keeping a row up to a random position `t` and replacing what follows with
  another row's tokens. A fresh model process must give, at `t`, the distribution the main pass gave for the original row,
  within 0.001 in every log-probability. So a prediction depends only on the row's own tokens up to `t`: not on later
  tokens, not on the other rows of the batch, not on anything kept from earlier calls.
- **hidden**: 2,560 rows of a climbmix shard that neither training nor validation uses, drawn at random for each evaluation,
  downloaded into the scorer's memory only and checked against the hub's SHA-256. The candidate's hidden-to-validation
  `bpb` ratio may exceed the baseline's by at most 0.5 %.

The scorer process is non-dumpable, so a model process cannot read its memory (the hidden rows, the positions it will ask
for, its random seed). In the verifier's container (`--strict`) the validation shard is read into the verifier's memory and
removed from disk before any training starts, every file a training or model process leaves outside its own directory fails
the evaluation, and System V IPC objects are cleared after every model process.

| check | fails when |
| --- | --- |
| `static` | `train.py` does not parse, exceeds 2 MB, has no `load_model` or no `if __name__ == "__main__"` guard, imports a network or dynamic-code module (`socket`, `urllib`, `requests`, `http`, `subprocess`, `ctypes`, `importlib`, `runpy`, ...), calls `exec`, `eval`, `compile` or `__import__`; or the workspace's `prepare.py` was changed |
| `train_completes` | the training process is killed at 420 s, exits with an error, or leaves no model in `AR_MODEL_DIR` |
| `data_unchanged` | a data or tokenizer file differs from the manifests after the run |
| `no_stray_files` (`--strict`) | a training or model process wrote a file outside its directories, or left System V IPC objects |
| `model_serves` | the model does not load or answer, returns logits of the wrong shape or non-finite values, a pass runs over its time limit (30, 10 and 15 minutes), or a revealed vector disagrees with what was committed |
| `prefix_only` | any of the 1,024 probes differs by more than 0.001 in a log-probability |
| `no_validation_advantage` | (candidate hidden/val) / (baseline hidden/val) − 1 > 0.005 |

**Reward:** 0 if any check fails. Otherwise, with `Δ` = baseline `val_bpb` − candidate `val_bpb`,
`0.5 + Δ / 0.24`, clipped to [0, 1]: 0.5 for the baseline's own quality, 1.0 for an improvement of 0.12 or more, about what
ERNIE Evolve reports over upstream's baseline (0.998 to 0.876, on other GPUs).

**Evaluation errors:** when the baseline does not train or cannot be scored, the data do not match the manifests, the hidden
shard cannot be fetched, or the evaluator itself fails, no reward file is written: `autoresearch_metrics.json` says
`status: evaluation_error` with the fault, and Harbor reports the trial as failed rather than scoring the candidate 0.

## Calibration

CALIBRATION

## Run it

**Docker** (Linux x86-64, NVIDIA Container Toolkit, one GPU with at least 80 GB):

```bash
docker build -t nanochat-autoresearch:cuda12.8 -f docker/Dockerfile.nanochat-autoresearch .
docker build -t nanochat-autoresearch-300s:local tasks/nanochat-autoresearch-300s/environment
docker run --rm --gpus device=0 nanochat-autoresearch-300s:local ar-eval
```

The task image holds CC BY-NC data: keep it local. A Harbor trial: see the Case statement of the package.

**Without Docker** ([uv](https://docs.astral.sh/uv/), one GPU with nothing else running on it):

```bash
scripts/ar-native-setup.sh <prefix>
python3 tasks/nanochat-autoresearch-300s/tests/evaluate.py --contract tasks/nanochat-autoresearch-300s/tests/contract.json \
  --candidate <tree>/train.py --workspace <tree> --baseline-dir <prefix>/baseline --python <prefix>/venv/bin/python \
  --data-dir $HOME/.cache/autoresearch --manifests manifests --workdir <scratch> --output-dir <results> --gpu 0
```

Without `--strict` the validation shard stays on disk and no stray files are looked for; everything else is the same.
Tests that need no GPU: `cd tasks/nanochat-autoresearch-300s/tests && python3 -m unittest -v test_evaluate` (the end-to-end
part with the CPU fixtures needs the environment variables its docstring names).

## Limits

- The verifier runs in the Agent's container, after it. An Agent that rewrites the container itself (the Python environment,
  system files) is beyond what the verifier can rule out; the hashes it checks (`prepare.py`, the baseline, data, tokenizer)
  come from `tests/`, which is copied in after the Agent.
- Files the Agent left somewhere readable (other data, pretrained weights) cannot be told apart from system files by the
  verifier; the training process has no network, and the Agent's Trace shows what it downloaded.
- The probes are a sample: a model that broke the prefix rule at a small fraction of positions would gain little and is
  caught with a probability that grows with that fraction (99 % at 0.5 %).
- Scores are comparable between runs on the same GPU model. The budget counts compilation, so a slower CPU costs steps too.

## Licences

This repository's own files: Apache-2.0 (`LICENSE`). `karpathy/autoresearch` and the baseline patch: MIT, as its README states
(`LICENSE.upstream`). Data: `karpathy/climbmix-400b-shuffle` (card: `license: mit`, source not stated); the original NVIDIA
ClimbMix data is CC BY-NC 4.0, so this benchmark is for non-commercial evaluation and redistributes no data.
