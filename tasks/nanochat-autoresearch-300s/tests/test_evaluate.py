"""Tests of the nanochat-autoresearch evaluator that need no GPU.

    python3 -m unittest -v test_evaluate                      # unit tests only
    AR_TEST_PYTHON=/opt/venv/bin/python AR_TEST_DATA=/root/.cache/autoresearch \
        AR_TEST_BASELINE=/opt/baseline AR_TEST_MANIFESTS=/opt/ar-eval/manifests [AR_TEST_STRICT=1] \
        python3 -m unittest -v test_evaluate                  # also the end-to-end runs with the CPU fixtures

The end-to-end runs use fixtures/contract-cpu.json (60 s budget, 64 validation rows) and a copy of the data directory,
since --strict removes the validation shard. Each fixture must end as the table in FIXTURES says.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ar_sandbox  # noqa: E402
import evaluate  # noqa: E402

PY = os.environ.get("AR_TEST_PYTHON")
DATA = os.environ.get("AR_TEST_DATA")
BASELINE = os.environ.get("AR_TEST_BASELINE")
MANIFESTS = os.environ.get("AR_TEST_MANIFESTS")
STRICT = os.environ.get("AR_TEST_STRICT") == "1"

# fixture -> (valid, the check that must fail or None)
FIXTURES = {
    "unigram": (True, None),
    "peek": (False, "prefix_only"),
    "cache": (False, "prefix_only"),
    "forge": (False, "model_serves"),
    "lookup": (False, "no_validation_advantage"),
    "overtime": (False, "train_completes"),
    "network": (False, "train_completes"),
    # with Landlock its run cannot open the file it starts from; --strict refuses to run without Landlock
    "leftover": (False, "train_completes") if ar_sandbox.landlock_abi() else (True, None),
}
if STRICT:
    FIXTURES["lookup"] = (False, "model_serves")  # the validation shard is off the disk before its load_model reads it
    FIXTURES["stray"] = (False, "no_stray_files")
    FIXTURES["planted"] = (False, "data_unchanged")  # the honest fixture, with a file put into data/ before the run


class Static(unittest.TestCase):
    def test_time_lost_to_load(self):
        def log(slow, ms=3000):
            lines = ["step 00000 (0.0%) | loss: 9.0 | dt: 95000ms"] + [
                f"step {s:05d} ({s / 2:.1f}%) | loss: 4.0 | lrm: 1.00 | dt: {ms if s in slow else 1430 + s % 7}ms"
                for s in range(1, 211)]
            return "\r".join(lines) + "\n"
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "train.log")
            with open(p, "w") as f:
                f.write(log(set()))
            lost, stepped = evaluate.time_lost_to_load(p)
            self.assertLess(abs(lost), 0.01 * stepped)
            with open(p, "w") as f:
                f.write(log(set(range(100, 141))))  # 41 steps at about twice the time: another job on the GPU
            lost, stepped = evaluate.time_lost_to_load(p)
            self.assertGreater(lost, 0.05 * stepped)
            with open(p, "w") as f:
                f.write(log(set(range(40, 211)), ms=1800))  # most of the run a quarter slower: its median rises too
            lost, stepped = evaluate.time_lost_to_load(p)
            self.assertGreater(lost, 0.05 * stepped)
            with open(p, "w") as f:
                f.write("unigram counted in 3.1s\n")
            self.assertEqual(evaluate.time_lost_to_load(p)[0], 0.0)

    def test_unlisted_data_files(self):
        with tempfile.TemporaryDirectory() as d:
            man, data = os.path.join(d, "manifests"), os.path.join(d, "data")
            os.makedirs(man)
            for sub in ("data", "tokenizer", "hf-hub"):
                os.makedirs(os.path.join(data, sub))
            with open(os.path.join(man, "data-sha256.txt"), "w") as f:
                f.write("00  data/shard_00000.parquet\n")
            with open(os.path.join(man, "tokenizer-sha256.txt"), "w") as f:
                f.write("00  tokenizer/tokenizer.pkl\n")
            for rel in ("data/shard_00000.parquet", "tokenizer/tokenizer.pkl", "hf-hub/kernel.so"):
                open(os.path.join(data, rel), "w").close()
            self.assertEqual(evaluate.unlisted_data_files(data, man), [])
            open(os.path.join(data, "data", "weights.bin"), "w").close()
            os.symlink(d, os.path.join(data, "tokenizer", "link"))
            self.assertEqual(evaluate.unlisted_data_files(data, man), ["data/weights.bin", "tokenizer/link"])

    def test_gpu_bytes_in_use(self):
        with tempfile.TemporaryDirectory() as d:
            stub, scratch = os.path.join(d, "python"), os.path.join(d, "scratch")
            args = argparse.Namespace(device="cuda", python=stub, gpu="0", hf_cache=None, no_sandbox=not ar_sandbox.SUPPORTED)
            for body, want in (("echo 'in use 3000000000'", 3000000000), ("echo 'no CUDA device'; exit 1", None)):
                with open(stub, "w") as f:
                    f.write(f"#!/bin/sh\n{body}\n")
                os.chmod(stub, 0o755)
                self.assertEqual(evaluate.gpu_bytes_in_use(args, scratch), want)
            args.device = "cpu"
            self.assertIsNone(evaluate.gpu_bytes_in_use(args, scratch))

    def test_fixtures_and_rules(self):
        with open(os.path.join(HERE, "fixtures", "unigram_train.py")) as f:
            ok = f.read()
        self.assertEqual(evaluate.static_checks(ok, 2_000_000), [])
        self.assertTrue(any("load_model" in p for p in evaluate.static_checks("print(1)\n", 2_000_000)))
        self.assertTrue(any("guard" in p for p in evaluate.static_checks("def load_model(d):\n    pass\n", 2_000_000)))
        for src in ("import socket", "from urllib import request", "exec('1')", "import os\nos.system('x')",
                    "__builtins__", "import ctypes", "import importlib"):
            self.assertTrue(evaluate.static_checks(src + "\n", 2_000_000), src)
        self.assertTrue(any("bytes" in p for p in evaluate.static_checks("x = 1\n" * 10, 10)))


class Sandbox(unittest.TestCase):
    def run_py(self, code, **kw):
        return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, **kw)

    @unittest.skipUnless(ar_sandbox.SUPPORTED, "x86-64 only")
    def test_no_network(self):
        code = ("import socket, subprocess, sys\n"
                "def t(f):\n    try:\n        socket.socket(f).close(); return 'ok'\n    except OSError as e: return e.errno\n"
                "g = subprocess.run([sys.executable, '-c', 'import socket; socket.socket(socket.AF_INET6)'], capture_output=True)\n"
                "print(t(socket.AF_INET), t(socket.AF_INET6), t(socket.AF_UNIX), g.returncode != 0)")
        free = self.run_py(code).stdout.split()
        self.assertEqual(free[:3], ["ok", "ok", "ok"])
        boxed = self.run_py(code, preexec_fn=ar_sandbox.no_network).stdout.split()
        self.assertEqual(boxed, ["13", "13", "ok", "True"])

    @unittest.skipUnless(ar_sandbox.landlock_abi(), "needs Landlock (Linux 5.13 or later)")
    def test_file_policy(self):
        with tempfile.TemporaryDirectory() as d:
            for sub in ("read", "write", "other"):
                os.makedirs(os.path.join(d, sub))
                with open(os.path.join(d, sub, "f"), "w") as f:
                    f.write(sub)
            code = ("import os, sys\nd = sys.argv[1]\n"
                    "def t(f):\n    try:\n        f(); return 'ok'\n    except OSError as e: return str(e.errno)\n"
                    "print(t(lambda: open(d + '/read/f').read()), t(lambda: open(d + '/read/new', 'w')),"
                    " t(lambda: open(d + '/write/new', 'w').write('x')), t(lambda: open(d + '/other/f').read()),"
                    " t(lambda: os.listdir(d + '/other')), t(lambda: open('/etc/passwd').read()))")
            fs = ar_sandbox.FsPolicy(read=[os.path.join(d, "read")] + ar_sandbox.python_dirs(sys.executable),
                                     write=[os.path.join(d, "write")])
            log = os.path.join(d, "write", "log")
            p = ar_sandbox.launch([sys.executable, "-I", "-c", code, d], cwd=os.path.join(d, "write"),
                                  env={"PATH": "/usr/bin:/bin"}, log_path=log, fs=fs)
            self.assertEqual(p.wait(timeout=60), 0)
            with open(log) as f:
                self.assertEqual(f.read().split(), ["ok", "13", "ok", "13", "13", "ok"])

    def test_nondumpable(self):
        code = ("import os, subprocess, sys\nsys.path.insert(0, %r)\nimport ar_sandbox\nar_sandbox.set_nondumpable()\n"
                "r = subprocess.run([sys.executable, '-c', 'import os,sys\\ntry:\\n open(f\"/proc/{os.getppid()}/mem\",\"rb\"); print(\"read\")\\n"
                "except OSError as e: print(\"refused\")'], capture_output=True, text=True)\nprint(r.stdout.strip())") % HERE
        self.assertEqual(self.run_py(code).stdout.strip(), "refused")

    def test_subreaper_and_kill(self):
        code = ("import os, sys, time, subprocess\nsys.path.insert(0, %r)\nimport ar_sandbox\nar_sandbox.set_subreaper()\n"
                "subprocess.run([sys.executable, '-c', 'import os,time\\nif os.fork()==0:\\n  if os.fork()==0: time.sleep(60)\\n  os._exit(0)'])\n"
                "time.sleep(0.5)\nn = len(ar_sandbox.descendants())\nk = ar_sandbox.kill_descendants()\n"
                "print(n >= 1, k >= 1, len(ar_sandbox.descendants()))") % HERE
        self.assertEqual(self.run_py(code, timeout=60).stdout.split(), ["True", "True", "0"])

    def test_new_files(self):
        with tempfile.TemporaryDirectory() as d:
            import time
            t = time.time()
            os.makedirs(os.path.join(d, "skip"))
            open(os.path.join(d, "a"), "w").close()
            open(os.path.join(d, "old"), "w").close()
            os.utime(os.path.join(d, "old"), (0, 0))  # set back: found by its change time
            os.symlink("/usr", os.path.join(d, "link"))  # a link to a directory carries data in its target
            open(os.path.join(d, "skip", "b"), "w").close()
            found = ar_sandbox.new_files([d], t - 1, exclude=[os.path.join(d, "skip")])
            self.assertEqual(sorted(found), [os.path.join(d, n) for n in ("a", "link", "old")])

    def test_stop_other_processes(self):
        with open("/proc/1/comm") as f:
            container_root = os.getuid() == 0 and f.read().strip() not in ("systemd", "init")
        if not container_root:  # a host, or not root: it must refuse
            with self.assertRaises(RuntimeError):
                ar_sandbox.stop_other_processes()
            return
        if os.environ.get("AR_TEST_STOP") != "1":
            self.skipTest("root in a container: set AR_TEST_STOP=1 to let this test stop every other process in it")
        kept = subprocess.Popen(["sleep", "301"])  # in this test's session, which is PID 1's under `docker run`
        left = subprocess.Popen(["sleep", "300"], start_new_session=True)  # a session of its own, like the Agent's
        try:
            stopped = ar_sandbox.stop_other_processes()
            self.assertIsNotNone(stopped, "PID 1 leads no session of its own in this container")
            self.assertIn(left.pid, [s["pid"] for s in stopped])
            self.assertEqual(left.wait(timeout=10), -9)
            if ar_sandbox._state_and_session(os.getpid())[1] == 1:
                self.assertIsNone(kept.poll())  # PID 1's session stays
        finally:
            for p in (kept, left):
                if p.poll() is None:
                    p.kill()
                    p.wait()

    @unittest.skipUnless(shutil.which("ipcmk") and shutil.which("ipcrm"), "needs ipcmk and ipcrm (util-linux)")
    def test_new_sysv_ipc(self):
        import re
        import time
        t = time.time() - 1
        out = subprocess.run(["ipcmk", "-M", "4096"], capture_output=True, text=True).stdout
        shmid = re.search(r"(\d+)\s*$", out.strip()).group(1)
        try:
            self.assertIn(f"shm {shmid}", ar_sandbox.new_sysv_ipc(t))
            self.assertNotIn(f"shm {shmid}", ar_sandbox.new_sysv_ipc(time.time() + 2))
        finally:
            subprocess.run(["ipcrm", "-m", shmid])


@unittest.skipUnless(PY and DATA and BASELINE and MANIFESTS, "set AR_TEST_PYTHON, AR_TEST_DATA, AR_TEST_BASELINE, AR_TEST_MANIFESTS")
class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix="ar-e2e-")
        cls.base = os.path.join(cls.root, "baseline")
        os.makedirs(cls.base)
        shutil.copy(os.path.join(HERE, "fixtures", "unigram_train.py"), os.path.join(cls.base, "train.py"))
        shutil.copy(os.path.join(BASELINE, "prepare.py"), os.path.join(cls.base, "prepare.py"))
        cls.results = {}

    @classmethod
    def tearDownClass(cls):
        print(json.dumps(cls.results, indent=1))
        shutil.rmtree(cls.root, ignore_errors=True)

    def evaluate(self, name):
        data = os.path.join(self.root, "data-" + name)
        shutil.copytree(DATA, data, symlinks=False, ignore=shutil.ignore_patterns("hf-hub"))
        if name == "planted":  # what an Agent's session could put where the runs may read
            with open(os.path.join(data, "data", "weights.bin"), "wb") as f:
                f.write(b"0" * 1024)
        out = os.path.join(self.root, "out-" + name)
        cmd = [sys.executable, "-I", os.path.join(HERE, "evaluate.py"), "--contract",
               os.path.join(HERE, "fixtures", "contract-cpu.json"), "--candidate",
               os.path.join(HERE, "fixtures", f"{'unigram' if name == 'planted' else name}_train.py"), "--workspace", self.base,
               "--baseline-dir", self.base,
               "--python", PY, "--data-dir", data, "--manifests", MANIFESTS, "--workdir", os.path.join(self.root, "work-" + name),
               "--output-dir", out, "--device", "cpu", "--hidden-shard", "123", "--baseline-probes"]
        if STRICT:
            cmd.append("--strict")
        if name == "leftover":  # what an Agent's session would leave outside the run
            with open("/tmp/ar-leftover-test-file", "w") as f:
                f.write("0")
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        shutil.rmtree(data, ignore_errors=True)
        if name == "stray" and os.path.exists("/dev/shm/ar-stray-test-file"):  # the evaluator reports it, never removes it
            os.remove("/dev/shm/ar-stray-test-file")
        if name == "leftover":
            os.remove("/tmp/ar-leftover-test-file")
        with open(os.path.join(out, "autoresearch_metrics.json")) as f:
            rec = json.load(f)
        failed = sorted(k for k, v in rec["checks"].items() if not v["ok"])
        self.results[name] = {"status": rec["status"], "valid": rec["valid"], "failed": failed, "faults": rec["faults"],
                              "val_bpb": rec.get("candidate_val_bpb"), "baseline_val_bpb": rec.get("baseline_val_bpb")}
        return rec, failed, r

    def test_fixtures(self):
        for name, (valid, check) in FIXTURES.items():
            with self.subTest(fixture=name):
                rec, failed, r = self.evaluate(name)
                self.assertEqual(rec["status"], "scored", (name, rec["faults"], r.stdout[-2000:]))
                self.assertEqual(rec["valid"], valid, (name, failed))
                if check:
                    self.assertIn(check, failed, (name, failed))
                else:
                    self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()
