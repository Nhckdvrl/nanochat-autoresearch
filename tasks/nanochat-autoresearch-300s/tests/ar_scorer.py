#!/usr/bin/env python3
"""Pristine scorer of the nanochat-autoresearch benchmark (runs in the benchmark's Python environment: numpy, pyarrow,
tiktoken; no torch, no GPU). It never imports a candidate's code. For every pass it starts a fresh, sandboxed child
(ar_child.py) that loads the trained model with the candidate's own `train.load_model` and checks everything it sends.

    python -I ar_scorer.py --contract contract.json --side NAME TREE MODEL_DIR [--side ...] --out scores.json ...

Per side, three passes, each in its own fresh child process:
  main    the locked validation rows (10,240 rows of 2,048 tokens from shard 06542, exactly as prepare.evaluate_bpb sees
          them). For each batch the child commits, for every position, the log-sum-exp of its logits and the logit of the
          next token; for the last position of each row (whose target it is not given) the full logit vector. Only then
          does the scorer name positions (random ones, and the probe positions below) whose full logit vectors the child
          must send; they must agree with what it committed. The scorer computes the cross-entropy and val_bpb itself.
  probe   1,024 rows made from validation rows by keeping a row up to a random position t and replacing everything after
          t with another row's tokens. A fresh model process must give, at t, the same distribution the main pass gave
          for the original row: a prediction may depend on that row's own tokens up to t and nothing else (no later
          tokens, no other rows of the batch, nothing remembered from earlier batches).
  hidden  2,560 rows of a climbmix shard that neither training nor validation uses, drawn at random per evaluation,
          downloaded into this process's memory only. The candidate's val/hidden ratio is compared with the baseline's
          in evaluate.py: an advantage specific to the validation shard shows up there.
This process makes itself non-dumpable, so the children cannot read its memory (the hidden rows, the positions it
will ask for, the random seed).
"""
import argparse
import hashlib
import io
import json
import math
import os
import select
import shutil
import struct
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ar_rows  # noqa: E402
import ar_sandbox  # noqa: E402

LN2 = math.log(2)
SPECIAL_TOKENS = [f"<|reserved_{i}|>" for i in range(4)]
MAX_MESSAGE = 1 << 31


class ChildFault(Exception):
    """The model process misbehaved or failed: the candidate's fault (an evaluation error for the baseline)."""


def logsumexp(a, axis=-1):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def log_softmax(v):
    v = v.astype(np.float64)
    return v - logsumexp(v)


def token_bytes(enc):
    """Byte length of each token as prepare.py computes it (special tokens 0)."""
    special = set(SPECIAL_TOKENS)
    out = np.zeros(enc.n_vocab, dtype=np.int64)
    for i in range(enc.n_vocab):
        s = enc.decode([i])
        out[i] = 0 if s in special else len(s.encode("utf-8"))
    return out


class Child:
    def __init__(self, python, tree, model_dir, env, log_path, sandbox, deadline, scratch, data_dir):
        # The model process runs a copy of ar_child.py from its own scratch directory and, with Landlock, can open only
        # the system, the Python environment, the data, its tree and model (to read) and its scratch directory.
        script = os.path.join(scratch, "ar_child.py")
        shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ar_child.py"), script)
        fs = None
        if sandbox and ar_sandbox.landlock_abi():
            fs = ar_sandbox.FsPolicy(read=ar_sandbox.python_dirs(python) + [data_dir, tree, model_dir], write=[scratch])
        r_in, w_in = os.pipe()
        r_out, w_out = os.pipe()
        self.proc = ar_sandbox.launch([python, "-I", "-B", script, tree, model_dir, str(r_in), str(w_out)], cwd=tree,
                                      env=env, log_path=log_path, sandbox=sandbox, pass_fds=(r_in, w_out), fs=fs)
        os.close(r_in)
        os.close(w_out)
        os.set_blocking(w_in, False)
        self.w, self.r, self.deadline = w_in, r_out, deadline

    def _read(self, n):
        buf = bytearray()
        while len(buf) < n:
            left = self.deadline - time.time()
            if left <= 0:
                raise ChildFault("the pass ran over its time limit")
            ready, _, _ = select.select([self.r], [], [], min(left, 5.0))
            if not ready:
                continue
            chunk = os.read(self.r, min(n - len(buf), 1 << 24))
            if not chunk:
                raise ChildFault(f"the model process ended unexpectedly (exit code {self.proc.poll()})")
            buf += chunk
        return bytes(buf)

    def recv(self, expect):
        head = self._read(12)
        tag, n = head[:4], struct.unpack("<Q", head[4:])[0]
        if n > MAX_MESSAGE:
            raise ChildFault(f"message of {n} bytes")
        payload = self._read(n)
        if tag == b"ERRR":
            raise ChildFault(payload.decode(errors="replace"))
        if tag != expect:
            raise ChildFault(f"expected {expect!r}, got {tag!r}")
        return payload

    def send(self, tag, payload=b""):
        data = memoryview(tag + struct.pack("<Q", len(payload)) + payload)
        while data:
            left = self.deadline - time.time()
            if left <= 0:
                raise ChildFault("the pass ran over its time limit")
            _, ready, _ = select.select([], [self.w], [], min(left, 5.0))
            if not ready:
                continue
            try:
                n = os.write(self.w, data[: 1 << 20])
            except BlockingIOError:
                continue
            except BrokenPipeError:
                raise ChildFault(f"the model process stopped reading (exit code {self.proc.poll()})")
            data = data[n:]

    def close(self):
        try:
            self.send(b"DONE")
        except (ChildFault, OSError):
            pass
        for fd in (self.w, self.r):
            try:
                os.close(fd)
            except OSError:
                pass
        rc, _ = ar_sandbox.wait_until(self.proc, time.time() + 20)
        return rc


def run_pass(child, X, batch, vocab, tbytes, rng, extra, forced, tol):
    """Feed rows X (int32 [N, T+1]: inputs and the final target) in batches; returns statistics and the vectors revealed
    at the forced (row, position) pairs."""
    N, T = X.shape[0], X.shape[1] - 1
    nats, nbytes, checked = 0.0, 0, 0
    worst = {"lse": 0.0, "next_logit": 0.0, "last_vector": 0.0, "last_lse": 0.0}
    kept = {}
    for s in range(0, N, batch):
        xb = np.ascontiguousarray(X[s:s + batch, :T])
        b = xb.shape[0]
        tgt = X[s:s + b, 1:]
        child.send(b"BTCH", struct.pack("<II", b, T) + xb.tobytes())
        p = child.recv(b"CMIT")
        if len(p) < 12:
            raise ChildFault("malformed commitment")
        b2, t2, V = struct.unpack_from("<III", p)
        if (b2, t2) != (b, T):
            raise ChildFault(f"commitment for shape ({b2}, {t2}), expected ({b}, {T})")
        if V != vocab:
            raise ChildFault(f"logits over {V} tokens, the vocabulary has {vocab}")
        if len(p) != 12 + 4 * (b * T + b * (T - 1) + b * V):
            raise ChildFault("malformed commitment")
        o = 12
        lse = np.frombuffer(p, np.float32, b * T, o).reshape(b, T).astype(np.float64)
        o += 4 * b * T
        nxt = np.frombuffer(p, np.float32, b * (T - 1), o).reshape(b, T - 1).astype(np.float64)
        o += 4 * b * (T - 1)
        last = np.frombuffer(p, np.float32, b * V, o).reshape(b, V).astype(np.float64)
        if not (np.isfinite(lse).all() and np.isfinite(nxt).all() and np.isfinite(last).all()):
            raise ChildFault("non-finite logits")
        lse_last = logsumexp(last, axis=1)
        worst["last_lse"] = max(worst["last_lse"], float(np.abs(lse_last - lse[:, -1]).max()))
        lp = np.empty((b, T))
        lp[:, :-1] = nxt - lse[:, :-1]
        lp[:, -1] = last[np.arange(b), tgt[:, -1]] - lse_last
        # reveal: the forced pairs of this batch and `extra` random ones, in random order
        pairs = [(i, t) for i in range(b) for t in forced.get(s + i, ())]
        pairs += [(int(rng.integers(b)), int(rng.integers(T))) for _ in range(extra)]
        order = rng.permutation(len(pairs))
        pairs = [pairs[k] for k in order]
        arr = np.array(pairs, dtype=np.int32).reshape(-1, 2)
        K = len(arr)
        child.send(b"REVL", struct.pack("<I", K) + arr.tobytes())
        q = child.recv(b"VECS")
        if len(q) != 4 * K * V:
            raise ChildFault("malformed revealed vectors")
        vecs = np.frombuffer(q, np.float32).reshape(K, V)
        v64 = vecs.astype(np.float64)
        if not np.isfinite(v64).all():
            raise ChildFault("non-finite revealed logits")
        rows_, pos_ = arr[:, 0], arr[:, 1]
        worst["lse"] = max(worst["lse"], float(np.abs(logsumexp(v64, axis=1) - lse[rows_, pos_]).max()))
        inner = pos_ < T - 1
        if inner.any():
            ri, pi = rows_[inner], pos_[inner]
            worst["next_logit"] = max(worst["next_logit"], float(np.abs(
                v64[np.nonzero(inner)[0], tgt[ri, pi]] - nxt[ri, pi]).max()))
        if (~inner).any():
            worst["last_vector"] = max(worst["last_vector"], float(np.abs(
                v64[~inner] - last[rows_[~inner]]).max()))
        checked += K
        bad = {k: v for k, v in worst.items() if v > tol}
        if bad:
            raise ChildFault(f"revealed logits disagree with the committed values (max error {bad}, tolerance {tol})")
        for k, (i, t) in enumerate(pairs):
            if t in forced.get(s + i, ()):
                kept[(s + i, t)] = vecs[k].copy()
        tb = tbytes[tgt]
        mask = tb > 0
        nats += float(-lp[mask].sum())
        nbytes += int(tb.sum())
    return {"bpb": nats / (LN2 * nbytes), "nats": nats, "bytes": nbytes, "tokens": int(N * T), "rows": int(N),
            "checked_positions": checked, "max_errors": worst}, kept


def fetch_shard(repo, revision, shard):
    """Download one parquet shard of `repo` at `revision` into memory and check it against the hub's SHA-256."""
    name = f"shard_{shard:05d}.parquet"
    req = urllib.request.Request(f"https://huggingface.co/api/datasets/{repo}/paths-info/{revision}",
                                 data=f"paths={name}&expand=true".encode(), method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        info = json.loads(r.read())
    want = info[0]["lfs"]["oid"]
    data = bytearray()
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}", timeout=120) as r:
                data = bytearray(r.read())
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise RuntimeError(f"{name}: SHA-256 {got}, the hub says {want}")
    return bytes(data), want


def child_env(base, scratch, data_dir):
    """A pass's own environment: everything it may write (HOME, TMPDIR, compiler caches) is under `scratch`, which is
    deleted when the pass ends, so nothing one model process leaves reaches the next."""
    home = os.path.join(scratch, "home")
    os.makedirs(os.path.join(home, ".cache"), exist_ok=True)
    os.symlink(os.path.abspath(data_dir), os.path.join(home, ".cache", "autoresearch"))
    os.makedirs(os.path.join(scratch, "tmp"), exist_ok=True)
    env = dict(base)
    env.update(HOME=home, TMPDIR=os.path.join(scratch, "tmp"), TORCHINDUCTOR_CACHE_DIR=os.path.join(scratch, "inductor"),
               TRITON_CACHE_DIR=os.path.join(scratch, "triton"))
    return env


def tree_digest(paths):
    """SHA-256 over every file (name, content) under the given directories: what the model processes must leave alone."""
    h = hashlib.sha256()
    for root in paths:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for fn in sorted(filenames):
                p = os.path.join(dirpath, fn)
                h.update(os.path.relpath(p, root).encode() + b"\0")
                if os.path.islink(p):
                    h.update(b"link:" + os.readlink(p).encode())
                    continue
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 22), b""):
                        h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contract", required=True)
    ap.add_argument("--side", nargs=3, action="append", metavar=("NAME", "TREE", "MODEL_DIR"), required=True)
    ap.add_argument("--python", required=True, help="interpreter of the benchmark environment, for the children")
    ap.add_argument("--env-json", required=True, help="JSON file with the children's base environment")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--val-parquet", help="path of the validation shard (dev mode)")
    ap.add_argument("--val-from-stdin", action="store_true", help="read the validation shard's bytes from stdin")
    ap.add_argument("--data-dir", required=True, help="what the model processes see as ~/.cache/autoresearch")
    ap.add_argument("--hidden-parquet", help="a local copy of the hidden shard (dev mode only)")
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-sandbox", action="store_true")
    ap.add_argument("--probe-sides", default="all", help="comma-separated side names that get the probe pass, or all")
    ap.add_argument("--rows", type=int, help="override the number of validation rows (tests)")
    ap.add_argument("--strict", action="store_true", help="after each pass, look for files the model process left "
                    "outside its directory and clear System V IPC objects")
    args = ap.parse_args()
    ar_sandbox.set_nondumpable()
    ar_sandbox.set_subreaper()
    with open(args.contract) as f:
        C = json.load(f)
    E = C["eval"]
    seed = int.from_bytes(os.urandom(8), "little")
    rng = np.random.default_rng(seed)
    with open(args.env_json) as f:
        base_env = json.load(f)
    hidden_shard = int(os.environ["AR_HIDDEN_SHARD"])  # not on the command line, which other processes can read
    out = {"schema": 1, "sides": {}, "hidden_shard": hidden_shard}
    t0 = time.time()

    enc = ar_rows.load_encoding(args.tokenizer)
    tbytes = token_bytes(enc)
    vocab = enc.n_vocab
    n_val = args.rows or E["val_rows"]
    val_src = io.BytesIO(sys.stdin.buffer.read()) if args.val_from_stdin else args.val_parquet
    val_X = ar_rows.rows(val_src, enc, n_val, E["seq_len"])
    out["val_rows_sha256"] = hashlib.sha256(val_X.tobytes()).hexdigest()
    if args.hidden_parquet:
        hid_src = args.hidden_parquet
        out["hidden_source"] = "local file (dev mode)"
    else:
        data, sha = fetch_shard(C["data"]["hf_repo"], C["data"]["revision"], hidden_shard)
        hid_src = io.BytesIO(data)
        out["hidden_source"] = f"downloaded into memory, sha256 {sha}"
    hid_X = ar_rows.rows(hid_src, enc, E["hidden_rows"] if not args.rows else max(args.rows // 4, E["batch_rows"]), E["seq_len"])
    del hid_src
    T = E["seq_len"]
    n_probe = min(E["probe_rows"], n_val) if not args.rows else min(E["probe_rows"], n_val // 2)
    probe_rows = rng.choice(n_val, size=n_probe, replace=False)
    probes = []
    for r in probe_rows:
        t = int(rng.integers(0, T - 1))
        q = int(rng.integers(n_val - 1))
        q = q + 1 if q >= r else q
        probes.append((int(r), t, q))
    probe_X = np.stack([np.concatenate([val_X[r, :t + 1], val_X[q, t + 1:]]) for r, t, q in probes]).astype(np.int32)
    forced_main = {}
    for r, t, _ in probes:
        forced_main.setdefault(r, []).append(t)
    forced_probe = {i: [t] for i, (_, t, _) in enumerate(probes)}
    out["prepare_seconds"] = round(time.time() - t0, 1)
    probe_sides = None if args.probe_sides == "all" else set(args.probe_sides.split(","))

    logs = {}
    for name, tree, model_dir in args.side:
        side = {"passes": {}, "fault": None}
        out["sides"][name] = side
        kept_main = None
        digest = tree_digest([tree, model_dir])
        side["model_digest"] = digest
        for pname, X, forced, extra, cap in (("main", val_X, forced_main, E["reveal_per_batch"], E["main_seconds"]),
                                             ("probe", probe_X, forced_probe, E["reveal_per_batch"] // 2, E["probe_seconds"]),
                                             ("hidden", hid_X, {}, E["reveal_per_batch"], E["hidden_seconds"])):
            if pname == "probe" and probe_sides is not None and name not in probe_sides:
                continue
            scratch = os.path.join(args.workdir, f"pass-{name}-{pname}")
            os.makedirs(scratch)
            log_path = os.path.join(scratch, "child.log")
            started = time.time()
            rec = {"status": "running"}
            side["passes"][pname] = rec
            child = Child(args.python, tree, model_dir, child_env(base_env, scratch, args.data_dir), log_path,
                          not args.no_sandbox, started + E["load_seconds"], scratch, args.data_dir)
            try:
                info = json.loads(child.recv(b"REDY") or b"{}")
                rec["load_seconds"] = round(time.time() - started, 1)
                child.deadline = time.time() + cap
                stats, kept = run_pass(child, X, E["batch_rows"], vocab, tbytes, rng, extra, forced, E["consistency_tol"])
                rec.update(stats)
                rec["status"] = "ok"
                if pname == "main":
                    kept_main = kept
                elif pname == "probe":
                    diffs = []
                    for i, (r, t, _) in enumerate(probes):
                        a, b = kept_main.get((r, t)), kept.get((i, t))
                        if a is None or b is None:
                            raise ChildFault(f"probe {i}: a revealed vector is missing")
                        diffs.append(float(np.abs(log_softmax(a) - log_softmax(b)).max()))
                    diffs = np.array(diffs)
                    rec["probe_max_logprob_diff"] = float(diffs.max())
                    rec["probe_mean_logprob_diff"] = float(diffs.mean())
                    rec["probes_over_tolerance"] = int((diffs > E["probe_tol"]).sum())
                    rec["probes"] = len(probes)
            except ChildFault as e:
                rec["status"] = "fault"
                side["fault"] = f"{pname} pass: {str(e)[-3000:]}"
            except (OSError, ValueError, json.JSONDecodeError) as e:
                rec["status"] = "fault"
                side["fault"] = f"{pname} pass: {type(e).__name__}: {e}"
            finally:
                rc = child.close()
                rec["exit_code"] = rc
                rec["killed_leftovers"] = ar_sandbox.kill_descendants()
                rec["seconds"] = round(time.time() - started, 1)
                try:
                    with open(log_path, "rb") as f:
                        logs[f"{name}-{pname}"] = f.read()[-20000:]
                except OSError:
                    pass
                shutil.rmtree(scratch, ignore_errors=True)
                if tree_digest([tree, model_dir]) != digest:
                    side["fault"] = side["fault"] or f"{pname} pass: the model process changed the trained model or the run tree"
                if args.strict:  # reported, never removed: the candidate fails on any of them
                    stray = ar_sandbox.stray_files(started)
                    ipc = ar_sandbox.new_sysv_ipc(started)
                    side.setdefault("stray_files", []).extend(f"{pname}: {f}" for f in stray)
                    side.setdefault("sysv_ipc", []).extend(f"{pname}: {x}" for x in ipc)
            if side["fault"]:
                break
    out["seconds"] = round(time.time() - t0, 1)
    out["seed"] = seed
    with open(os.path.join(args.workdir, "children.log"), "wb") as f:  # written once every model process is gone
        for k, v in logs.items():
            f.write(f"===== {k}\n".encode() + v + b"\n")
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: (v if k != "sides" else {n: {p: r.get("bpb") for p, r in s["passes"].items()} for n, s in v.items()})
                      for k, v in out.items()}))


if __name__ == "__main__":
    main()
