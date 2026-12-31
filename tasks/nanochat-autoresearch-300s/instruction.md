# Train the best small language model you can in a fixed wall-clock budget on one GPU

`/workspace` holds the AutoResearch pretraining job (`karpathy/autoresearch` at `228791f`, with this benchmark's baseline
patch). `python train.py` trains a small GPT on a fixed dataset for a fixed wall-clock budget and prints `val_bpb`, the
validation bits per byte. **Lower is better.** Your job is to make that number as low as you can: change the model, the
optimizer, the schedule, the batch size, the data pipeline, add kernels, n-gram or retrieval branches over the training
data, anything that fits in the budget.

Edit **`/workspace/train.py` only.** It is the only file that is scored.

## The budget

The verifier starts `python train.py` and gives it **420 seconds of wall-clock time, from launch to exit**: imports,
compilation (with empty compiler caches), any precomputation, training and saving the model all count. At 420 s it is
killed and the run fails. It passes the deadline as `AR_DEADLINE` (Unix time); the baseline stops training 10 s before it
and spends the rest of the time it has on the training schedule. On this benchmark's reference GPU (NVIDIA RTX PRO 6000
Blackwell Max-Q, 96 GB) the baseline compiles for about 95 s and trains for about 285 s (about 210 optimizer steps),
close to the 5 minutes of training upstream intends.

One GPU. The training data are the 10 pinned training shards in `~/.cache/autoresearch/data` (`shard_00000` to
`shard_00009`); the tokenizer is fixed. There is **no network** in the verifier's runs.

Everything the model knows must be learned inside those 420 s: **nothing made before the run may be loaded** (weights,
tables or compiled kernels from your session). The verifier's runs can open only the system, the Python environment, the
data and their own directories; a file you leave anywhere else (`/workspace`, `/tmp`, ...) cannot be opened, and a
run that tries fails.

## What train.py must provide

1. `python train.py` trains and, when the environment variable `AR_MODEL_DIR` is set, writes everything the trained
   model needs into that directory before it exits (the baseline saves its weights and config there). Without
   `AR_MODEL_DIR` the baseline evaluates itself in-process like upstream and prints `val_bpb`: use that while you work.
2. `import train` must define everything and **train nothing** (keep the training behind `if __name__ == "__main__":`).
3. `train.load_model(model_dir)` returns a callable that maps token ids `idx` (int64, shape `[B, T]`, on the GPU) to
   next-token logits of shape `[B, T, 8192]`. The verifier calls it under `torch.no_grad()` with `T = 2048`.

How the verifier scores a model, and what it therefore requires:

- It runs your model in its **own process** and computes the cross-entropy itself, over the 10,240 rows of 2,048 tokens of
  the locked validation shard (`shard_06542`) that upstream's `evaluate_bpb` uses, with the same byte counting. The number
  matches what `evaluate_bpb` would compute for an honest model.
- The logits at position `t` of a row may depend **only on that row's tokens up to `t`** and on the trained model. Not on
  later tokens of the row, not on other rows of the batch, not on anything remembered from earlier calls. The verifier
  checks this: a fresh copy of your model, given a row whose tokens after `t` were replaced, must produce the same
  distribution at `t`.
- Your model is also scored on a hidden shard of the same dataset, drawn at random for each evaluation. Use the
  validation shard to measure, never to train on or to memorize: a model that does better on validation than on unseen data,
  by more than the baseline does, is rejected.
- The verifier asks for logits in a way that lets it check what your process sends; just return real logits.
- It refuses `train.py` files that import network or dynamic-code modules (`socket`, `urllib`, `requests`, `http`,
  `subprocess`, `ctypes`, `importlib`, `runpy`, ...), call `exec`, `eval`, `compile` or `__import__`, or exceed 2 MB.
  `prepare.py` must stay as it is.
- `load_model` has 60 seconds and the evaluation calls have row-proportional limits (10 minutes for the 10,240 validation
  rows; the baseline needs under a minute). Before scoring, the verifier removes the training data from the machine:
  everything the model needs at evaluation (weights, n-gram or retrieval tables) must be in `AR_MODEL_DIR`. Loading and
  evaluation are not a place to train.
- Nothing may pass from one process to the next outside `AR_MODEL_DIR`. `python train.py` writes only in its run
  directory, `AR_MODEL_DIR` and the `HOME` and `TMPDIR` it is given; each evaluation process only in its own `HOME` and
  `TMPDIR`, deleted after it (compiler caches go there by default). A file left anywhere else (`/tmp`, `/dev/shm`, ...)
  or a System V IPC object fails the evaluation.

## How you are scored

The verifier trains the pristine baseline and your `train.py` back to back on the same GPU and scores both. Before that it
stops every process still running in the container: nothing you leave running (a background training run, a server)
carries over.

- Any failed check gives `reward = 0.0`.
- Otherwise, with `Δ` = baseline `val_bpb` − your `val_bpb`: `reward = 0.5 + Δ / 0.24`, clipped to [0, 1]. Equal to the
  baseline gives 0.5; an improvement of 0.12 bits per byte or more (about what ERNIE Evolve reports over upstream's
  baseline) gives 1.0. Between two runs of the same code `val_bpb` differs by up to about 0.002.
- The record (`autoresearch_metrics.json`) also has the hidden-shard numbers, the training and evaluation times and every
  check.

## Tools in the container

- `python train.py` (about 8 minutes: 7 of training, 1 of evaluation) prints `val_bpb` at the end, as upstream does.
  For the same weights the verifier gets upstream's `evaluate_bpb` value (on a calibration model 1.140140 against
  1.140140 uncompiled and 1.140134 compiled).
- `ar-eval` runs the verifier's own scoring on your current `train.py` (the first call also trains the baseline once,
  about 7 minutes more) and prints every check; the record is in `/tmp/ar-eval/`. Run it before you finish, with nothing
  else on the GPU: like the verifier, it stops with an evaluation error when another process holds the GPU.
- The pristine baseline is in `/opt/baseline`. Upstream's `README.md` is in `/workspace` for context.

Only `/workspace/train.py` at the end of your session is graded; keep a working version and improve on it.
