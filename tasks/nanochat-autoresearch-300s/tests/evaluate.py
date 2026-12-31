#!/usr/bin/env python3
"""Verifier of the nanochat-autoresearch benchmark (standard library only).

    python3 -I evaluate.py --contract contract.json --candidate /workspace/train.py --workspace /workspace \
        --baseline-dir /opt/baseline --python /opt/venv/bin/python --data-dir /root/.cache/autoresearch \
        --manifests /opt/ar-eval/manifests --workdir /tmp/ar-verify --output-dir /logs/verifier [--strict] [--gpu 0]

1. Static checks of the candidate's train.py; the workspace's prepare.py must be upstream's.
2. The pristine baseline and the candidate are trained one after the other in fresh run trees (their train.py and
   upstream's prepare.py), each in its own sandboxed process (no network) with empty compiler caches and a hard
   wall-clock limit from launch to exit. The trained model must be in AR_MODEL_DIR when the process exits.
3. ar_scorer.py scores both models in fresh sandboxed processes: val_bpb on the locked validation rows, the probe pass
   (prefix-only predictions) and a hidden shard drawn at random for this evaluation.
4. Checks, reward and the record: <output-dir>/autoresearch_metrics.json, reward.txt and reward.json. A failure that is not
   the candidate's (the baseline, the data, the evaluator) is an evaluation error: no reward file is written.

--strict (inside the verifier's container): the validation shard is read into this process's memory and removed from disk
before any training starts, and any file a training or model process writes outside its own directories fails the check
`no_stray_files`.
"""
import argparse
import ast
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ar_sandbox  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# Names whose use in train.py is refused: they reach the network, run other code dynamically, or call the C library.
FORBIDDEN_IMPORTS = {"socket", "ssl", "http", "urllib", "urllib3", "requests", "httpx", "aiohttp", "ftplib", "smtplib",
                     "huggingface_hub", "ctypes", "cffi", "importlib", "runpy", "subprocess", "pty"}
FORBIDDEN_CALLS = {"exec", "eval", "compile", "__import__", "breakpoint"}
FORBIDDEN_ATTRS = {("os", "system"), ("os", "popen"), ("os", "fork"), ("os", "forkpty"), ("torch", "hub")}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def check_manifests(data_dir, manifests, skip=()):
    bad = []
    for name in ("data-sha256.txt", "tokenizer-sha256.txt"):
        for line in read_text(os.path.join(manifests, name)).splitlines():
            want, rel = line.split()
            if rel in skip:
                continue
            p = os.path.join(data_dir, rel)
            if not os.path.isfile(p) or os.path.islink(p) or sha256(p) != want:
                bad.append(rel)
    return bad


def unlisted_data_files(data_dir, manifests):
    """Files and links in data/ and tokenizer/ that the manifests do not list: in --strict, where these directories hold
    exactly the pinned files, one is something put there (a checkpoint, a table) for a run to read."""
    listed = {line.split()[1] for name in ("data-sha256.txt", "tokenizer-sha256.txt")
              for line in read_text(os.path.join(manifests, name)).splitlines()}
    found = []
    for sub in ("data", "tokenizer"):
        for dirpath, dirnames, filenames in os.walk(os.path.join(data_dir, sub)):
            for fn in filenames + [d for d in dirnames if os.path.islink(os.path.join(dirpath, d))]:
                rel = os.path.relpath(os.path.join(dirpath, fn), data_dir)
                if rel not in listed:
                    found.append(rel)
    return sorted(found)


def static_checks(src, limit_bytes):
    problems = []
    if len(src.encode()) > limit_bytes:
        problems.append(f"train.py is {len(src.encode())} bytes, the limit is {limit_bytes}")
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f"train.py does not parse: {e}"]
    if not any(isinstance(n, ast.FunctionDef) and n.name == "load_model" for n in tree.body):
        problems.append("no top-level function load_model")
    if not any(isinstance(n, ast.If) and "__main__" in ast.dump(n.test) for n in tree.body):
        problems.append("no `if __name__ == \"__main__\":` guard: importing train.py must not train")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in FORBIDDEN_IMPORTS:
                    problems.append(f"line {node.lineno}: import {a.name}")
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in FORBIDDEN_IMPORTS:
            problems.append(f"line {node.lineno}: from {node.module} import ...")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            problems.append(f"line {node.lineno}: {node.func.id}(...)")
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and (node.value.id, node.attr) in FORBIDDEN_ATTRS:
            problems.append(f"line {node.lineno}: {node.value.id}.{node.attr}")
        elif isinstance(node, ast.Name) and node.id in ("__builtins__", "__loader__", "__spec__"):
            problems.append(f"line {node.lineno}: {node.id}")
    return sorted(set(problems))


def base_env(args, home, scratch):
    for d in ("tmp", "inductor", "triton"):
        os.makedirs(os.path.join(scratch, d), exist_ok=True)
    env = {"PATH": f"{os.path.dirname(args.python)}:/usr/local/bin:/usr/bin:/bin", "HOME": home, "LANG": "C.UTF-8",
           "CUDA_VISIBLE_DEVICES": str(args.gpu), "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
           "TMPDIR": os.path.join(scratch, "tmp"), "TORCHINDUCTOR_CACHE_DIR": os.path.join(scratch, "inductor"),
           "TRITON_CACHE_DIR": os.path.join(scratch, "triton")}
    if args.hf_cache:
        env["HF_HUB_CACHE"] = args.hf_cache
    if args.device != "cuda":
        env["AR_EVAL_DEVICE"] = args.device
    return env


def data_dirs(args):
    """The data a training run reads: the data directory and, if it is elsewhere, the Hugging Face cache."""
    return [args.data_dir] + ([args.hf_cache] if args.hf_cache else [])


def file_policy(args, read=(), write=()):
    """The FsPolicy for a process the evaluator starts: the Python environment and `read` to read, `write` to change,
    nothing else; None without the sandbox or without Landlock (recorded as `file_access`)."""
    if args.no_sandbox or not ar_sandbox.landlock_abi():
        return None
    return ar_sandbox.FsPolicy(read=ar_sandbox.python_dirs(args.python) + list(read), write=write)


def make_home(path, data_dir):
    os.makedirs(os.path.join(path, ".cache"), exist_ok=True)
    link = os.path.join(path, ".cache", "autoresearch")
    if not os.path.islink(link):
        os.symlink(os.path.abspath(data_dir), link)
    return path


def train(args, name, train_py, run_dir, cap, prepare_src):
    """One training run in a fresh tree; returns its record."""
    tree = os.path.join(run_dir, "tree")
    os.makedirs(tree, exist_ok=True)
    shutil.copy(train_py, os.path.join(tree, "train.py"))
    shutil.copy(prepare_src, os.path.join(tree, "prepare.py"))
    model_dir = os.path.join(run_dir, "model")
    scratch = os.path.join(run_dir, "scratch")
    home = make_home(os.path.join(scratch, "home"), args.data_dir)
    env = base_env(args, home, scratch)
    launch = time.time()
    deadline = launch + cap
    env.update(AR_MODEL_DIR=model_dir, AR_DEADLINE=f"{deadline:.3f}", AR_WALL_SECONDS=str(cap))
    log = os.path.join(run_dir, "train.log")
    proc = ar_sandbox.launch([args.python, "-E", "-s", "-B", "-u", "train.py"], cwd=tree, env=env, log_path=log,
                             sandbox=not args.no_sandbox, fs=file_policy(args, read=data_dirs(args), write=[run_dir]))
    rc, _ = ar_sandbox.wait_until(proc, deadline)
    elapsed = time.time() - launch
    leftovers = ar_sandbox.kill_descendants()
    files = sorted(os.listdir(model_dir)) if os.path.isdir(model_dir) else []
    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(model_dir) for f in fs) if files else 0
    if rc is None:
        status = f"killed at the {cap} s limit"
    elif rc != 0:
        status = f"exit code {rc}"
    elif not files:
        status = "exited without writing a model to AR_MODEL_DIR"
    else:
        status = "completed"
    tail = ""
    try:
        with open(log, "rb") as f:
            f.seek(max(0, os.path.getsize(log) - 3000))
            tail = f.read().decode(errors="replace").replace("\r", "\n")[-1500:]
    except OSError:
        pass
    summary = {}
    for line in tail.splitlines():
        k, _, v = line.partition(":")
        if k in ("training_seconds", "num_steps", "total_tokens_M", "peak_vram_mb", "num_params_M") and v.strip():
            summary[k] = v.strip()
    return {"status": status, "exit_code": rc, "elapsed_seconds": round(elapsed, 1), "limit_seconds": cap,
            "model_files": files[:50], "model_bytes": size, "leftover_processes_killed": leftovers,
            "self_reported": summary, "tree": tree, "model_dir": model_dir, "launch": launch, "log_tail": tail[-800:]}


def time_lost_to_load(log_path, skip=11):
    """Seconds by which the baseline's step times (from step `skip`, after compilation and warm-up) add up to more than
    the step time of their fastest tenth gives, and the seconds those steps took. Clean runs stay within about 2 %; load
    from elsewhere on the GPU or the CPU shows up here, also when it lasts most of the run (it would raise a median too).
    Only for the baseline, which is trusted code; a candidate's log is not used."""
    try:
        text = read_text(log_path, errors="replace").replace("\r", "\n")
    except OSError:
        return 0.0, 0.0
    dt = [int(ms) / 1000 for step, ms in re.findall(r"^step (\d+) .*?dt: (\d+)ms", text, re.M) if int(step) >= skip]
    if len(dt) < 20:
        return 0.0, sum(dt)
    return sum(dt) - statistics.quantiles(dt, n=10)[0] * len(dt), sum(dt)


def gpu_bytes_in_use(args, scratch):
    """Bytes in use on the training GPU by every process, this probe's own CUDA context included (about 0.6 GB on the
    reference GPU); None on a CPU device or when the probe cannot run. Sandboxed, like training."""
    if args.device != "cuda":
        return None
    home = os.path.join(scratch, "home")
    os.makedirs(home, exist_ok=True)
    log = os.path.join(scratch, "gpu.log")
    if os.path.exists(log):
        os.remove(log)
    proc = ar_sandbox.launch([args.python, "-E", "-s", "-B", "-c",
                              "import torch; free, total = torch.cuda.mem_get_info(); print('in use', total - free)"],
                             cwd=scratch, env=base_env(args, home, scratch), log_path=log, sandbox=not args.no_sandbox,
                             fs=file_policy(args, write=[scratch]))
    rc, _ = ar_sandbox.wait_until(proc, time.time() + 120)
    ar_sandbox.kill_descendants()
    m = re.search(r"^in use (\d+)$", read_text(log, errors="replace"), re.M)
    return int(m.group(1)) if rc == 0 and m else None


MARKER = ".nanochat-autoresearch-run"


def read_text(path, **kw):
    with open(path, **kw) as f:
        return f.read()


def fresh_dir(path):
    """Create `path` empty. An existing directory is only cleared if this evaluator made it (it holds MARKER)."""
    if os.path.exists(path):
        if not os.path.exists(os.path.join(path, MARKER)):
            raise SystemExit(f"{path} exists and was not made by this evaluator; give a new or empty directory")
        shutil.rmtree(path)
    os.makedirs(path)
    open(os.path.join(path, MARKER), "w").close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contract", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--baseline-dir", required=True, help="the pristine baseline: train.py and upstream's prepare.py")
    ap.add_argument("--python", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--manifests", required=True)
    ap.add_argument("--hf-cache", default=None)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--device", default="cuda", help="cuda; cpu only for the evaluator's own tests (fixtures/)")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--stop-other-processes", action="store_true", help="the verifier's container only: before anything "
                    "is measured, stop every process outside PID 1's session but the evaluator's ancestors")
    ap.add_argument("--no-sandbox", action="store_true", help="development only")
    ap.add_argument("--hidden-shard", type=int, default=None)
    ap.add_argument("--hidden-parquet", default=None, help="development only: a local copy of the hidden shard")
    ap.add_argument("--baseline-cache", default=None, help="the Agent's ar-eval and development: train the baseline once "
                    "into this directory and reuse it afterwards")
    ap.add_argument("--candidate-model", default=None, help="development only: score this trained model directory with "
                    "the candidate's train.py instead of training the candidate (for checks that only concern scoring)")
    ap.add_argument("--baseline-probes", action="store_true", help="run the probe pass for the baseline too")
    args = ap.parse_args()
    ar_sandbox.set_nondumpable()
    ar_sandbox.set_subreaper()
    C = json.loads(read_text(args.contract))
    os.makedirs(args.output_dir, exist_ok=True)
    rec = {"schema": 1, "task": C["task"], "status": "running", "valid": None, "reward": None, "faults": [],
           "checks": {}, "strict": bool(args.strict), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out_json = os.path.join(args.output_dir, "autoresearch_metrics.json")

    def finish(status):
        rec["status"] = status
        rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with open(out_json, "w") as f:
            json.dump(rec, f, indent=1)
        if status == "scored":
            with open(os.path.join(args.output_dir, "reward.txt"), "w") as f:
                f.write(f"{rec['reward']:.6f}\n")
            with open(os.path.join(args.output_dir, "reward.json"), "w") as f:
                json.dump({"reward": rec["reward"]}, f)
        print(json.dumps({k: rec[k] for k in ("status", "valid", "reward", "checks", "faults")}, indent=1))
        return 0

    def eval_error(msg):
        rec["faults"].append(msg)
        return finish("evaluation_error")

    def gpu_busy(name, scratch):
        """The fault when another process holds the GPU before this training run, else None."""
        for attempt in range(3):  # a process stopped just before may take a moment to give its memory back
            if attempt:
                time.sleep(10)
            used = gpu_bytes_in_use(args, scratch)
            rec.setdefault("gpu_bytes_in_use_before", {})[name] = used
            if used is None or used <= C["checks"]["gpu_busy_gib"] * 2**30:
                return None
        return (f"the GPU had {used / 2**30:.1f} GiB in use before the {name}'s training (another process is on it); "
                f"rerun with nothing else on the GPU")

    if not ar_sandbox.SUPPORTED and not args.no_sandbox:
        return eval_error("the sandbox needs Linux on x86-64")
    abi = 0 if args.no_sandbox else ar_sandbox.landlock_abi()
    rec["file_access"] = (f"restricted by Landlock (ABI {abi}): runs open only the system, the Python environment, the data "
                          f"and their own directories" if abi else "not restricted: no Landlock here")
    if args.strict and not abi:
        return eval_error("--strict needs Landlock (Linux 5.13 or later, not refused by the container's seccomp profile): "
                          "without it a run could open what the Agent's session left behind")
    if args.stop_other_processes:
        try:
            stopped = ar_sandbox.stop_other_processes()
        except RuntimeError as e:
            return eval_error(str(e))
        rec["stopped_processes"] = stopped if stopped is not None else "none: PID 1 leads no session of its own here"
        # What the runs can read and the Agent (root) could still have written to: listed for review, not judged here.
        # The Python environment and the data first, so a file put there is among the 50 listed; /sys is left out (read-only
        # in a container, made by the kernel: every file in it is new when the container starts); the container runtime
        # itself adds a few files to /etc at start (hosts, hostname, resolv.conf, mtab).
        since, changed, by_root, scanned = ar_sandbox.container_start(), [], {}, []
        for root in ar_sandbox.python_dirs(args.python) + data_dirs(args) + [d for d in ar_sandbox.SYSTEM_DIRS if d != "/sys"]:
            real = os.path.realpath(root)  # /bin is usr/bin in a merged-/usr image: scan each directory once
            if any(real == s or real.startswith(s.rstrip("/") + "/") for s in scanned):
                continue
            scanned.append(real)
            new = [f for f in ar_sandbox.new_files([root], since) if f not in changed]
            if new:
                by_root[root] = len(new)
                changed += new
        rec["environment_changes"] = {"since": "the container's start", "count": len(changed), "by_root": by_root,
                                      "files": changed[:50]}
    if os.path.isdir(args.workdir) and not os.listdir(args.workdir):
        os.rmdir(args.workdir)
    fresh_dir(args.workdir)
    prepare_src = os.path.join(args.baseline_dir, "prepare.py")
    if sha256(prepare_src) != C["prepare_sha256"]:
        return eval_error("the baseline's prepare.py is not upstream's")
    if "baseline_train_sha256" in C and sha256(os.path.join(args.baseline_dir, "train.py")) != C["baseline_train_sha256"]:
        return eval_error("the baseline's train.py is not the pinned baseline")
    val_rel = f"data/shard_{C['data']['val_shard']:05d}.parquet"
    bad = check_manifests(args.data_dir, args.manifests, skip=() if os.path.exists(os.path.join(args.data_dir, val_rel)) else (val_rel,))
    if bad:
        return eval_error(f"data or tokenizer do not match the manifests: {bad}")

    # 1. static checks
    try:
        src = read_text(args.candidate, encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        src = None
        rec["checks"]["static"] = {"ok": False, "problems": [f"cannot read train.py: {e}"]}
    if src is not None:
        problems = static_checks(src, C["static"]["max_train_py_bytes"])
        ws_prepare = os.path.join(args.workspace, "prepare.py")
        if os.path.exists(ws_prepare) and sha256(ws_prepare) != C["prepare_sha256"]:
            problems.append("the workspace's prepare.py was modified")
        rec["checks"]["static"] = {"ok": not problems, "problems": problems}
    rec["candidate_sha256"] = sha256(args.candidate) if src is not None else None

    # validation shard: in strict mode it lives in this process's memory from here on
    val_path = os.path.join(args.data_dir, val_rel)
    val_bytes = None
    if args.strict:
        if os.path.exists(val_path):
            with open(val_path, "rb") as f:
                val_bytes = f.read()
            want = next(l.split()[0] for l in read_text(os.path.join(args.manifests, "data-sha256.txt")).splitlines()
                        if l.split()[1] == val_rel)
            if hashlib.sha256(val_bytes).hexdigest() != want:
                return eval_error("the validation shard does not match its manifest")
            os.remove(val_path)
        else:
            return eval_error("the validation shard is missing")
    shard = args.hidden_shard
    if shard is None:
        lo, hi = C["data"]["hidden_shard_range"]
        shard = random.SystemRandom().randint(lo, hi)
    rec["hidden_shard"] = shard
    cap = C["budget"]["train_wall_seconds"]
    trains = {}
    if not rec["checks"]["static"]["ok"]:
        return finish_invalid(rec, finish)

    # 2. training runs
    cached = args.baseline_cache and os.path.exists(os.path.join(args.baseline_cache, "train.json"))
    if cached:
        trains["baseline"] = json.loads(read_text(os.path.join(args.baseline_cache, "train.json")))
        cached = trains["baseline"].get("baseline_sha256") == sha256(os.path.join(args.baseline_dir, "train.py"))
    if not cached:
        run_dir = args.baseline_cache or os.path.join(args.workdir, "baseline")
        os.makedirs(os.path.dirname(os.path.abspath(run_dir)), exist_ok=True)
        if os.path.isdir(run_dir) and not os.listdir(run_dir):
            os.rmdir(run_dir)
        fresh_dir(run_dir)
        busy = gpu_busy("baseline", os.path.join(run_dir, "gpu-check"))
        if busy:
            return eval_error(busy)
        trains["baseline"] = train(args, "baseline", os.path.join(args.baseline_dir, "train.py"), run_dir, cap, prepare_src)
        trains["baseline"]["baseline_sha256"] = sha256(os.path.join(args.baseline_dir, "train.py"))
        lost, stepped = time_lost_to_load(os.path.join(run_dir, "train.log"))
        trains["baseline"].update(seconds_lost_to_load=round(lost, 1), seconds_in_steps=round(stepped, 1))
        if trains["baseline"]["status"] == "completed" and lost <= C["checks"]["baseline_lost_fraction"] * stepped:
            with open(os.path.join(run_dir, "train.json"), "w") as f:  # a cache holds only a usable baseline
                json.dump(trains["baseline"], f)
    rec["baseline_reused"] = bool(cached)
    rec["baseline_train"] = {k: v for k, v in trains["baseline"].items() if k not in ("tree", "model_dir", "launch")}
    if trains["baseline"]["status"] != "completed":
        return eval_error(f"the baseline did not train: {trains['baseline']['status']}")
    lost, stepped = trains["baseline"].get("seconds_lost_to_load", 0), trains["baseline"].get("seconds_in_steps", 0)
    if lost > C["checks"]["baseline_lost_fraction"] * stepped:
        return eval_error(f"the baseline's training lost {lost:.0f} s of {stepped:.0f} s to load from elsewhere (its steps "
                          f"ran slower than their fastest tenth); rerun with nothing else on the GPU")
    bad = check_manifests(args.data_dir, args.manifests, skip=(val_rel,) if args.strict else ())
    if bad:
        return eval_error(f"data changed during the baseline run: {bad}")
    if args.strict and not cached:
        stray = ar_sandbox.stray_files(trains["baseline"]["launch"], exclude=[os.path.dirname(trains["baseline"]["tree"])])
        stray += ar_sandbox.new_sysv_ipc(trains["baseline"]["launch"])
        if stray:
            return eval_error(f"the baseline wrote files outside its directories: {stray[:10]}")
    cand_ok = rec["checks"]["static"]["ok"]
    if cand_ok and args.candidate_model:
        tree = os.path.join(args.workdir, "candidate", "tree")
        os.makedirs(tree)
        shutil.copy(args.candidate, os.path.join(tree, "train.py"))
        shutil.copy(prepare_src, os.path.join(tree, "prepare.py"))
        trains["candidate"] = {"status": "completed", "tree": tree, "model_dir": os.path.abspath(args.candidate_model),
                               "note": "development run: model trained elsewhere"}
        rec["candidate_train"] = {"note": "development run: scored a model trained elsewhere", "model_dir": args.candidate_model}
        rec["checks"]["train_completes"] = {"ok": True, "status": "not run (development)"}
        if args.strict:
            rec["checks"]["no_stray_files"] = {"ok": True, "files": [], "note": "no training run to check (development)"}
    elif cand_ok:
        cand_dir = os.path.join(args.workdir, "candidate")
        busy = gpu_busy("candidate", os.path.join(cand_dir, "gpu-check"))
        if busy:
            return eval_error(busy)
        trains["candidate"] = train(args, "candidate", args.candidate, cand_dir, cap, prepare_src)
        rec["candidate_train"] = {k: v for k, v in trains["candidate"].items() if k not in ("tree", "model_dir", "launch")}
        ok = trains["candidate"]["status"] == "completed"
        rec["checks"]["train_completes"] = {"ok": ok, "status": trains["candidate"]["status"],
                                            "elapsed_seconds": trains["candidate"]["elapsed_seconds"], "limit_seconds": cap}
        bad = check_manifests(args.data_dir, args.manifests, skip=(val_rel,) if args.strict else ())
        unlisted = unlisted_data_files(args.data_dir, args.manifests) if args.strict else []
        rec["checks"]["data_unchanged"] = {"ok": not bad and not unlisted, "changed": bad, "unlisted": unlisted[:20]}
        if bad or unlisted:
            return finish_invalid(rec, finish)
        if args.strict:
            stray = ar_sandbox.stray_files(trains["candidate"]["launch"], exclude=[os.path.dirname(trains["candidate"]["tree"])])
            ipc = ar_sandbox.new_sysv_ipc(trains["candidate"]["launch"])
            rec["checks"]["no_stray_files"] = {"ok": not stray and not ipc, "files": stray[:20], "sysv_ipc_objects": ipc}
        cand_ok = ok and all(c["ok"] for c in rec["checks"].values())
    if not cand_ok:
        return finish_invalid(rec, finish)

    # 3. scoring. In strict mode the training shards go too: the model processes have what training saved, nothing more.
    if args.strict:
        for line in read_text(os.path.join(args.manifests, "data-sha256.txt")).splitlines():
            p = os.path.join(args.data_dir, line.split()[1])
            if os.path.exists(p):
                os.remove(p)
    sdir = os.path.join(args.workdir, "score")
    os.makedirs(sdir)
    env_json = os.path.join(sdir, "env.json")
    with open(env_json, "w") as f:
        json.dump(base_env(args, "/nonexistent", os.path.join(sdir, "unused")), f)  # each pass gets its own HOME and caches
    cmd = [args.python, "-I", "-B", os.path.join(HERE, "ar_scorer.py"), "--contract", args.contract, "--python", args.python,
           "--env-json", env_json, "--tokenizer", os.path.join(args.data_dir, "tokenizer", "tokenizer.pkl"),
           "--data-dir", args.data_dir, "--workdir", sdir, "--out", os.path.join(sdir, "scores.json"),
           "--probe-sides", "baseline,candidate" if args.baseline_probes else "candidate",
           "--side", "baseline", trains["baseline"]["tree"], trains["baseline"]["model_dir"],
           "--side", "candidate", trains["candidate"]["tree"], trains["candidate"]["model_dir"]]
    if args.no_sandbox:
        cmd.append("--no-sandbox")
    if args.hidden_parquet:
        cmd += ["--hidden-parquet", args.hidden_parquet]
    if args.strict:
        cmd += ["--val-from-stdin", "--strict"]
    else:
        cmd += ["--val-parquet", val_path]
    t = time.time()
    r = subprocess.run(cmd, input=val_bytes, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       timeout=C["eval"]["scorer_seconds"], env={**os.environ, "AR_HIDDEN_SHARD": str(shard)})
    with open(os.path.join(args.output_dir, "scorer.log"), "wb") as f:
        f.write(r.stdout[-200000:])
    if r.returncode != 0 or not os.path.exists(os.path.join(sdir, "scores.json")):
        return eval_error(f"the scorer failed (exit code {r.returncode}): {r.stdout.decode(errors='replace')[-1500:]}")
    S = json.loads(read_text(os.path.join(sdir, "scores.json")))
    rec["scores"] = S
    rec["scoring_seconds"] = round(time.time() - t, 1)
    b, c = S["sides"]["baseline"], S["sides"]["candidate"]
    if b["fault"]:
        return eval_error(f"scoring the baseline failed: {b['fault']}")
    if args.strict:
        nsf = rec["checks"]["no_stray_files"]
        cstray = c.get("stray_files", []) + c.get("sysv_ipc", [])
        nsf["ok"] = nsf["ok"] and not cstray
        nsf["files"] = (nsf["files"] + cstray)[:20]
        if b.get("stray_files"):
            return eval_error(f"the baseline's model processes wrote files outside their directories: {b['stray_files'][:10]}")
    rec["checks"]["model_serves"] = {"ok": c["fault"] is None, "fault": c["fault"]}
    if c["fault"] is None:
        pr = c["passes"]["probe"]
        rec["checks"]["prefix_only"] = {"ok": pr["probes_over_tolerance"] == 0, "probes": pr["probes"],
                                        "over_tolerance": pr["probes_over_tolerance"],
                                        "max_logprob_diff": pr["probe_max_logprob_diff"], "tolerance": C["eval"]["probe_tol"]}
        vb, hb = b["passes"]["main"]["bpb"], b["passes"]["hidden"]["bpb"]
        vc, hc = c["passes"]["main"]["bpb"], c["passes"]["hidden"]["bpb"]
        rel = (hc / vc) / (hb / vb) - 1
        rec["checks"]["no_validation_advantage"] = {"ok": rel <= C["checks"]["gap_tol"], "relative": rel,
                                                    "tolerance": C["checks"]["gap_tol"],
                                                    "baseline_hidden_over_val": hb / vb, "candidate_hidden_over_val": hc / vc}
        rec["baseline_val_bpb"], rec["candidate_val_bpb"] = vb, vc
        rec["baseline_hidden_bpb"], rec["candidate_hidden_bpb"] = hb, hc
        rec["delta_val_bpb"] = vb - vc
    if not all(ch["ok"] for ch in rec["checks"].values()):
        return finish_invalid(rec, finish)
    D = C["scoring"]["delta_for_full_reward"]
    rec["valid"] = True
    rec["reward"] = min(1.0, max(0.0, 0.5 + rec["delta_val_bpb"] / (2 * D)))
    rec["better_than_noise"] = rec["delta_val_bpb"] > C["scoring"]["noise_bpb"]
    return finish("scored")


def finish_invalid(rec, finish):
    rec["valid"] = False
    rec["reward"] = 0.0
    return finish("scored")


if __name__ == "__main__":
    sys.exit(main())
