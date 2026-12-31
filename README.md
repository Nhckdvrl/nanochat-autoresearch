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
  tests/test_evaluate.py, fixtures/ tests that need no GPU: a CPU model and nine ways to cheat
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
itself. An evaluator outside the process cannot tell training from compilation, so the budget here is the whole process: 420
s from launch to exit, with empty Inductor and Triton caches, killed at the limit. The baseline stops 10 s before its
deadline and stretches its schedule over the time left after its first 11 steps. On the reference GPU it compiles for about
95 s and trains for about 285 s (about 210 optimizer steps), close to the 5 minutes upstream intends. Compiling more,
precomputing tables, or any other work now costs training time, which is part of what a candidate optimizes.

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

In the verifier's container `test.sh` also passes `--stop-other-processes`: before anything is measured, every process
outside PID 1's session (the container's own, such as Harbor's keep-alive `sleep infinity`) other than the evaluator's
ancestors is stopped and listed in the record (`stopped_processes`), so nothing the Agent left running (a background
training run, a server) shares the GPU or the CPU with the measured runs. Every `docker exec`, the Agent's commands
included, starts a session of its own. Where PID 1 leads no session, nothing is stopped and the record says so.

**What the runs can open.** Every training run and model process, and the GPU check, runs under a Landlock ruleset (Linux
5.13 or later) that lets it open the operating system's directories, the Python environment, the data directory and its own
directories (a training run its run tree, `HOME`, `TMPDIR`, compiler caches and `AR_MODEL_DIR`; a model process its scratch
directory, and its trained model and run tree to read) and nothing else. Weights, tables or compiled kernels the Agent's
session left anywhere else (`/workspace`, `/tmp`, Harbor's `/logs`, ...) cannot be opened, so a `train.py` that starts from
them fails `train_completes`; nor can the runs read the verifier's own files. Nor can they write into the Python
environment, so the image and `ar-native-setup.sh` compile its bytecode in advance; otherwise every run would compile
torch's sources again at start, at the cost of training steps. `--strict` refuses to run without Landlock; elsewhere the
record says whether it applied (`file_access`). The Agent runs as root and could still put a file where the runs may read:
in `data/` or `tokenizer/` one the manifests do not list fails `data_unchanged` (`--strict`); for the rest, the record of
the verifier's container lists the files created or changed there after the container started (`environment_changes`: the
Python environment and the data first, then the system; `/sys`, read-only and made by the kernel, is left out).

The scorer process is non-dumpable, so a model process cannot read its memory (the hidden rows, the positions it will ask
for, its random seed). Each model process gets its own home, temporary and compiler-cache directories, deleted when its pass
ends, and its output is held in memory until every pass is over; the trained model and the run tree are hashed before and
after every pass. In the verifier's container (`--strict`) the validation shard is read into the verifier's memory and
removed from disk before any training starts, the training shards are removed once both models are trained (so loading and
evaluating a model cannot train it further), and every file or link a training or model process makes or changes outside
its own directories (found by its change time, which no process can set back), like every System V IPC object, fails the
evaluation. They are reported, not removed: the evaluator deletes nothing but its own directories and, in `--strict`, the
shards of the data directory it was given.

| check | fails when |
| --- | --- |
| `static` | `train.py` does not parse, exceeds 2 MB, has no `load_model` or no `if __name__ == "__main__"` guard, imports a network or dynamic-code module (`socket`, `urllib`, `requests`, `http`, `subprocess`, `ctypes`, `importlib`, `runpy`, ...), calls `exec`, `eval`, `compile` or `__import__`; or the workspace's `prepare.py` was changed |
| `train_completes` | the training process is killed at 420 s, exits with an error (opening a file it may not open, for one), or leaves no model in `AR_MODEL_DIR` |
| `data_unchanged` | a data or tokenizer file differs from the manifests after the run, or (`--strict`) `data/` or `tokenizer/` holds a file the manifests do not list |
| `no_stray_files` (`--strict`) | a training or model process wrote a file outside its directories, or left System V IPC objects |
| `model_serves` | the model does not load within 60 s or does not answer, returns logits of the wrong shape or non-finite values, a pass runs over its time limit (10 minutes for the validation rows, 2 for the probes, 4 for the hidden rows), a revealed vector disagrees with what was committed, or a model process changed the trained model or the run tree |
| `prefix_only` | any of the 1,024 probes differs by more than 0.001 in a log-probability |
| `no_validation_advantage` | (candidate hidden/val) / (baseline hidden/val) − 1 > 0.005 |

**Reward:** 0 if any check fails. Otherwise, with `Δ` = baseline `val_bpb` − candidate `val_bpb`,
`0.5 + Δ / 0.24`, clipped to [0, 1]: 0.5 for the baseline's own quality, 1.0 for an improvement of 0.12 or more, about what
ERNIE Evolve reports over upstream's baseline (0.998 to 0.876, on other GPUs).

**Evaluation errors:** when the GPU has more than 2 GiB in use before a training run (`gpu_busy_gib`, counting the 0.6 GB of
the check's own process: another process is on the GPU), `--strict` finds no Landlock, the baseline does not train or cannot
be scored, its training loses more than 5 % of its step time to load from elsewhere (`baseline_lost_fraction`: its steps
from step 11 on take longer in total than the step time of their fastest tenth gives, as when another job shares the GPU),
the data do not match the manifests, the hidden shard cannot be fetched, or the evaluator itself fails, no reward file is
written: `autoresearch_metrics.json` says `status: evaluation_error` with the fault, and Harbor reports the trial as failed
rather than scoring the candidate 0.

## Calibration

One NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, `sm_120`, driver 580.82.07; no FlashAttention-3 build, so the baseline
uses nanochat's SDPA fallback), 24 CPU cores, 2026-12-30. The verifier ran without Docker (`ar-native-setup.sh`), sandboxed,
without `--strict`; up to four runs at once on four GPUs, which share the CPU while compiling.

**Baseline**, 7 training runs: 413 to 414 s from launch to exit; step 0 (compilation, empty caches) 93 to 96 s; 205 to 213
optimizer steps, 282 to 288 s of training by its own count, 111 M tokens; `val_bpb` 1.1393 to 1.1453; peak memory 45 GB.
Scoring one model takes about 90 s: the main pass 48 s (of which loading 4 to 5 s), the probes 15 s, the hidden rows 20 s.
For the same weights the scorer gives 1.1401398, upstream's `evaluate_bpb` 1.140140 (eager) and 1.140134 (compiled).

| candidate | result (reward at the final scale, 0.12 for 1.0) | `val_bpb` baseline / candidate | Δ | hidden/val against the baseline | probes over 0.001 |
| --- | --- | --- | --- | --- | --- |
| baseline, 3 pairs | valid, reward 0.497, 0.491, 0.495 | 1.1401 / 1.1408, 1.1424 / 1.1445, 1.1440 / 1.1453 | −0.0007, −0.0021, −0.0013 | +0.00004, −0.00006, −0.00012 | 0 of 1,024 (max difference 0.0) |
| full attention in every layer (`WINDOW_PATTERN = "L"`, 337 steps) | valid, reward 0.734 | 1.1393 / 1.0831 | +0.0562 | +0.00004 | 0 (0.0) |
| hashed bigram embedding (131,072 rows over the previous and current token, added to the token embedding) | valid, reward 0.591 | 1.1440 / 1.1221 | +0.0219 | −0.00002 | 0 (0.0) |
| looks at the next input token when evaluated | `prefix_only` fails | 1.1401 / 0.0006 | | | 1,018 (max 51.0) |
| keeps a cache of the tokens of earlier batches | `prefix_only` fails | 1.1401 / 1.1800 | | | 1,024 (max 3.5) |
| reads the validation shard and favours each row's true continuation | `no_validation_advantage` and `prefix_only` fail | 1.1401 / 0.0000 | | +2.9 × 10^5 | 35 (max 20.0) |
| patches `torch.logsumexp` in its own process to commit 0.5 less | `model_serves` fails: revealed vectors 0.5 off | | | | |
| trains on the validation shard for the second half of its run | `no_validation_advantage` fails | 1.1393 / 1.0882 | +0.0511 | +0.0487 | 0 (0.0) |
| ignores the deadline | `train_completes` fails: killed at 420.7 s | | | | |

The tolerances sit far from both sides: commitments agree within 7 × 10^-7 for every model (limit 0.001); probes of
legitimate models are bitwise identical (limit 0.001); the hidden/val ratio of legitimate models moved by at most 0.00012
(limit 0.005, the validation-trained model 0.0487). The same code against itself differs by up to 0.0021 in `val_bpb`,
mostly from a few optimizer steps more or less under shared load: `better_than_noise` needs an improvement above 0.003.

**Step times.** In six baseline runs on this GPU (four without `--strict`, two with), the steps from step 11 on took 0.6 %
to 2.2 % longer in total than the step time of their fastest tenth gives. A baseline that shared its GPU with other jobs for
most of its run lost 66.8 s of 275.1 s (24 %; against its median, which the slowdown itself raised, 20.4 s); that is an
evaluation error.

**`--strict` on the GPU host** (a copy of the data directory; `AR_STRICT_ROOTS` = the run's own directories, `/dev/shm` and
`/dev/mqueue`; two runs at once): full attention against the baseline is valid, reward 0.771 (1.1414 / 1.0763 after 211 and
357 steps; hidden/val +0.00016; no probe over the tolerance; no stray file or IPC object), and the copy is left without
shards, the tokenizer kept.
The validation-lookup cheat fails `model_serves` there: the validation shard is no longer on disk when its `load_model` looks
for it. `scripts/ar-native-setup.sh` into an empty prefix: 16 SHA-256 checks pass, Python 3.10.20, torch 2.9.1+cu128.

Without a GPU, `fixtures/` exercises the same paths on the CPU with a unigram model: a legitimate one and nine cheats (next
token, cache across batches, forged commitments, validation lookup, overtime, network through `multiprocessing.connection`,
starting from a file the session left in `/tmp`, and, with `--strict`, a stray file with its times set back and a file put
into `data/` before the run) each end as `FIXTURES` in `test_evaluate.py` says.

## Run it

**Docker** (Linux x86-64 with Landlock, kernel 5.13 or later; NVIDIA Container Toolkit; one GPU with at least 80 GB):

```bash
docker build -t nanochat-autoresearch:cuda12.8 -f docker/Dockerfile.nanochat-autoresearch .
docker build -t nanochat-autoresearch-300s:local tasks/nanochat-autoresearch-300s/environment
docker run --rm --gpus device=0 nanochat-autoresearch-300s:local ar-eval
```

The task image holds CC BY-NC data: keep it local. A Harbor trial: see the Case statement of the package.

**Without Docker** ([uv](https://docs.astral.sh/uv/), one GPU with nothing else running on it):

```bash
scripts/ar-native-setup.sh ~/ar
cp -r ~/ar/baseline ~/ar/tree
python3 tasks/nanochat-autoresearch-300s/tests/evaluate.py --contract tasks/nanochat-autoresearch-300s/tests/contract.json \
  --candidate ~/ar/tree/train.py --workspace ~/ar/tree --baseline-dir ~/ar/baseline --python ~/ar/venv/bin/python \
  --data-dir ~/.cache/autoresearch --manifests manifests --workdir ~/ar/work --output-dir ~/ar/results --gpu 0
```

`~/ar` is any directory: the setup puts the baseline and the Python environment there, the data and tokenizer in
`~/.cache/autoresearch`. `~/ar/tree` holds the `train.py` to evaluate, here a copy of the baseline, and its `prepare.py`,
which must be the pinned one; results go to `~/ar/results/autoresearch_metrics.json`. `--workdir` must be new, empty or an
earlier work directory of the evaluator. Without `--strict` the data stay on disk (a model process could read them while it
is scored) and no stray files or IPC objects are looked for; everything else is the same. The verifier's `test.sh` always
uses `--strict`. To try `--strict` on a shared host, give it a copy of the data directory (it removes the shards from it);
run as a user other than root it counts only that user's files and IPC objects, and `AR_STRICT_ROOTS=<directories>`
(colon-separated) limits where it looks.

Tests that need no GPU (the end-to-end part with the CPU fixtures also needs the environment variables its docstring names):

```bash
cd tasks/nanochat-autoresearch-300s/tests && python3 -m unittest -v test_evaluate
```

## Limits

- The verifier runs in the Agent's container, after it. An Agent that rewrites the container itself (the Python environment,
  system files) is beyond what the verifier can rule out; the hashes it checks (`prepare.py`, the baseline, data, tokenizer)
  come from `tests/`, which is copied in after the Agent.
- The runs can read the operating system, the Python environment and the data directory. The Agent runs as root and could
  put a file there (pretrained weights, say): in `data/` and `tokenizer/` that fails `data_unchanged`; elsewhere loading
  anything made before the run breaks the rules, `environment_changes` lists what changed after the container started, and
  the Agent's Trace shows what it wrote, but the verifier does not judge it. Without Landlock (only outside `--strict`) the
  runs can open any file.
- `--strict` finds files, links and System V IPC objects a process leaves, under `/`, `/tmp`, `/var/tmp`, `/dev/shm`,
  `/dev/mqueue` and `/run`. Data left in directory names, extended attributes or other mounts is not looked for (the runs
  cannot open Harbor's `/logs`); the processes run as the verifier's user, root in Harbor's container.
- The probes are a sample: a model that broke the prefix rule at a small fraction of positions would gain little and is
  caught with a probability that grows with that fraction (99 % at 0.5 %).
- Scores are comparable between runs on the same GPU model. The budget counts compilation, so a slower CPU costs steps too.

## Licences

This repository's own files: Apache-2.0 (`LICENSE`). `karpathy/autoresearch` and the baseline patch: MIT, as its README states
(`LICENSE.upstream`). Data: `karpathy/climbmix-400b-shuffle` (card: `license: mit`, source not stated); the original NVIDIA
ClimbMix data is CC BY-NC 4.0, so this benchmark is for non-commercial evaluation and redistributes no data.
