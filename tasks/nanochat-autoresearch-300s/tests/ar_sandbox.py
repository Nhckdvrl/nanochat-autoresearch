"""Process isolation for the nanochat-autoresearch evaluator. Standard library only, Linux x86-64, no privileges needed.

- no_network(): a seccomp filter, installed in a child between fork and exec (after PR_SET_NO_NEW_PRIVS), that refuses
  socket(AF_INET), socket(AF_INET6), socket(AF_PACKET) and io_uring_setup with EACCES and kills x32 or foreign-architecture
  syscalls. It is inherited by everything the child starts and cannot be removed. AF_UNIX sockets keep working.
- set_nondumpable(): PR_SET_DUMPABLE=0, so a process of the same user (a candidate's child) cannot open this process's
  /proc/<pid>/mem, whatever the kernel's ptrace policy (yama ptrace_scope 0 included).
- set_subreaper(): PR_SET_CHILD_SUBREAPER, so whatever a child daemonises is re-parented to this process and found by
  descendants(); kill_descendants() kills them all.
- stop_other_processes(): in the verifier's container only, SIGKILL every process outside PID 1's session (the container's
  own, such as Harbor's keep-alive `sleep infinity`) except this process's ancestors.
- FsPolicy: a Landlock ruleset, applied in the child like the filter, that lets it open only the operating system, the
  paths it is given and its own directories (Linux 5.13 or later); landlock_abi() says whether the kernel has it.
- launch(): Popen with a fresh session, the filter, the FsPolicy, a minimal environment and its own output file.
- new_files(): files under the given roots modified after a time (used in strict mode, inside the verifier's container).
"""
import ctypes
import ctypes.util
import os
import platform
import signal
import stat
import subprocess
import time

_libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
PR_SET_DUMPABLE, PR_SET_SECCOMP, PR_SET_CHILD_SUBREAPER, PR_SET_NO_NEW_PRIVS = 4, 22, 36, 38
SECCOMP_MODE_FILTER = 2
AUDIT_ARCH_X86_64 = 0xC000003E
NR_SOCKET, NR_IO_URING_SETUP = 41, 425
AF_INET, AF_INET6, AF_PACKET = 2, 10, 17
EACCES = 13


class _SockFilter(ctypes.Structure):
    _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte), ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint)]


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(_SockFilter))]


_LD, _JEQ, _JGE, _RET = 0x20, 0x15, 0x35, 0x06
_ALLOW, _DENY, _KILL = 0x7FFF0000, 0x00050000 | EACCES, 0x80000000
_PROGRAM = [
    (_LD, 0, 0, 4),                     # 0  arch
    (_JEQ, 1, 0, AUDIT_ARCH_X86_64),    # 1  -> 3
    (_RET, 0, 0, _KILL),                # 2
    (_LD, 0, 0, 0),                     # 3  syscall number
    (_JGE, 0, 1, 0x40000000),           # 4  x32 -> 5, else 6
    (_RET, 0, 0, _KILL),                # 5
    (_JEQ, 6, 0, NR_IO_URING_SETUP),    # 6  -> 13
    (_JEQ, 0, 4, NR_SOCKET),            # 7  -> 8, else 12
    (_LD, 0, 0, 16),                    # 8  args[0], low 32 bits (the address family)
    (_JEQ, 3, 0, AF_INET),              # 9  -> 13
    (_JEQ, 2, 0, AF_INET6),             # 10 -> 13
    (_JEQ, 1, 0, AF_PACKET),            # 11 -> 13
    (_RET, 0, 0, _ALLOW),               # 12
    (_RET, 0, 0, _DENY),                # 13
]
_FILTER = (_SockFilter * len(_PROGRAM))(*[_SockFilter(*p) for p in _PROGRAM])
_FPROG = _SockFprog(len(_PROGRAM), _FILTER)
SUPPORTED = platform.machine() == "x86_64"


def no_network():
    """preexec_fn: install the filter in the child (async-signal-safe enough: two prctl calls, no allocation)."""
    if _libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        os._exit(97)
    if _libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.byref(_FPROG), 0, 0) != 0:
        os._exit(98)


# Landlock (Linux 5.13 or later): x86-64 syscall numbers and the file-system rights of ABI 1 to 3. A right a later ABI
# adds (IOCTL_DEV in ABI 5) is left unhandled, so ioctls on devices (CUDA's) stay as they are.
NR_LANDLOCK_CREATE_RULESET, NR_LANDLOCK_ADD_RULE, NR_LANDLOCK_RESTRICT_SELF = 444, 445, 446
FS_EXECUTE, FS_WRITE_FILE, FS_READ_FILE, FS_READ_DIR = 1, 2, 4, 8
FS_READ = FS_EXECUTE | FS_READ_FILE | FS_READ_DIR
FS_ABI1, FS_REFER, FS_TRUNCATE = (1 << 13) - 1, 1 << 13, 1 << 14
FS_FILE = FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE | FS_TRUNCATE  # the rights a rule on a single file may carry
# What every sandboxed process may read: the operating system. /dev and /proc are added with their own rights.
SYSTEM_DIRS = ["/usr", "/lib", "/lib64", "/lib32", "/libx32", "/bin", "/sbin", "/etc", "/sys"]


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def landlock_abi():
    """The kernel's Landlock ABI version: 0 when it has none or a seccomp filter (an old container runtime's) refuses it."""
    if not SUPPORTED:
        return 0
    return max(int(_libc.syscall(NR_LANDLOCK_CREATE_RULESET, None, ctypes.c_size_t(0), ctypes.c_uint32(1))), 0)


def python_dirs(python):
    """Where a Python environment runs from: the virtual environment and the interpreter it was made from."""
    return [os.path.dirname(os.path.dirname(os.path.abspath(python))),
            os.path.dirname(os.path.dirname(os.path.realpath(python)))]


class FsPolicy:
    """The files a sandboxed process may open, enforced by Landlock: the operating system (SYSTEM_DIRS), `read`, and
    `write` (to change as well) are readable; /dev's files can be read and written, /dev/shm used for semaphores, /proc
    read; nothing else can be opened at all (a file the Agent's session left in /workspace, /root, /tmp or /logs, or the
    verifier's own tests). Built in the parent, which opens the paths; applied in the child between fork and exec;
    inherited by everything the child starts; no process can lift it."""

    def __init__(self, read=(), write=()):
        abi = landlock_abi()
        if abi < 1:
            raise OSError("Landlock is not available (Linux 5.13 or later, not refused by a seccomp filter)")
        self.abi = abi
        handled = FS_ABI1 | (FS_REFER if abi >= 2 else 0) | (FS_TRUNCATE if abi >= 3 else 0)
        rules = [(p, FS_READ) for p in SYSTEM_DIRS + list(read)]
        # Writing a /proc file opens it with O_TRUNC, which needs TRUNCATE (ABI 3): CUDA names its threads through
        # /proc/self/task/<tid>/comm and fails to start without it.
        rules += [("/proc", FS_READ | FS_WRITE_FILE | FS_TRUNCATE), ("/dev", FS_READ_FILE | FS_WRITE_FILE | FS_READ_DIR | FS_TRUNCATE)]
        rules += [(p, handled) for p in ["/dev/shm"] + list(write)]
        self.fds, self._rules = [], []
        for path, allowed in rules:
            try:
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            except OSError:
                continue  # not on this system
            self.fds.append(fd)
            if not stat.S_ISDIR(os.fstat(fd).st_mode):
                allowed &= FS_FILE
            self._rules.append(_PathBeneath(allowed & handled, fd))
        # Everything the child passes to the kernel is made here, so the child only makes system calls.
        self._attr = _RulesetAttr(handled)
        self._args = (ctypes.byref(self._attr), ctypes.c_size_t(ctypes.sizeof(self._attr)), ctypes.c_uint32(0))
        self._rule_refs = [ctypes.byref(r) for r in self._rules]

    def apply(self):
        """preexec_fn: restrict the child (exit codes 93 to 96 if the kernel refuses; never run unrestricted)."""
        if _libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            os._exit(96)
        rfd = _libc.syscall(NR_LANDLOCK_CREATE_RULESET, *self._args)
        if rfd < 0:
            os._exit(95)
        for ref in self._rule_refs:
            if _libc.syscall(NR_LANDLOCK_ADD_RULE, rfd, 1, ref, ctypes.c_uint32(0)) != 0:  # 1: LANDLOCK_RULE_PATH_BENEATH
                os._exit(94)
        if _libc.syscall(NR_LANDLOCK_RESTRICT_SELF, rfd, ctypes.c_uint32(0)) != 0:
            os._exit(93)
        os.close(rfd)

    def close(self):
        for fd in self.fds:
            os.close(fd)
        self.fds = []


def container_start():
    """When PID 1 started, in seconds since the epoch: in a container, when the container did."""
    with open("/proc/stat") as f:
        btime = next(int(line.split()[1]) for line in f if line.startswith("btime "))
    with open("/proc/1/stat") as f:
        ticks = int(f.read().rsplit(")", 1)[1].split()[19])
    return btime + ticks / os.sysconf("SC_CLK_TCK")


def set_nondumpable():
    return _libc.prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) == 0


def set_subreaper():
    return _libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0


def _ppids():
    out = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                with open(f"/proc/{d}/stat") as f:
                    out[int(d)] = int(f.read().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                pass
    return out


def descendants(root=None):
    root = os.getpid() if root is None else root
    pp = _ppids()
    kids = {}
    for p, q in pp.items():
        kids.setdefault(q, []).append(p)
    out, stack = [], list(kids.get(root, []))
    while stack:
        p = stack.pop()
        out.append(p)
        stack.extend(kids.get(p, []))
    return out


def kill_descendants(keep=()):
    """SIGKILL every descendant of this process except `keep`, repeatedly until none is left; reap them."""
    killed = 0
    for _ in range(20):
        victims = [p for p in descendants() if p not in keep]
        if not victims:
            break
        for p in victims:
            try:
                os.kill(p, signal.SIGKILL)
                killed += 1
            except ProcessLookupError:
                pass
        time.sleep(0.1)
        while True:
            try:
                pid, _ = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            if pid == 0:
                break
    return killed


def _state_and_session(pid):
    with open(f"/proc/{pid}/stat") as f:
        rest = f.read().rsplit(")", 1)[1].split()
    return rest[0], int(rest[3])


def stop_other_processes():
    """The verifier's container only: SIGKILL every process outside PID 1's session except this process's ancestors, so
    nothing left from the Agent's session (a training run, a server, a load on the GPU or the CPU) runs next to the
    measured runs. PID 1's session holds the container's own processes, such as Harbor's keep-alive `sleep infinity`,
    whose end would stop the container; every `docker exec` (the Agent's commands, the verifier's) starts a session of
    its own. Refuses unless it runs as root and PID 1 is not an init system: on a host it would take everything with it.
    Returns the processes it stopped, or None when PID 1 leads no session of its own here, so that the container's own
    processes cannot be told apart and nothing is stopped."""
    with open("/proc/1/comm") as f:
        if os.getuid() != 0 or f.read().strip() in ("systemd", "init"):
            raise RuntimeError("stopping other processes is for the verifier's container (root, PID 1 not an init system)")
    if _state_and_session(1)[1] != 1:
        return None
    pp = _ppids()
    keep, p = {1}, os.getpid()
    while p > 1 and p not in keep:
        keep.add(p)
        p = pp.get(p, 1)
    stopped = []
    for _ in range(20):
        victims = []
        for q in _ppids():
            try:
                state, sid = _state_and_session(q)
            except (OSError, IndexError, ValueError):
                continue
            if q not in keep and state != "Z" and sid != 1:
                victims.append(q)
        if not victims:
            break
        for q in victims:
            try:
                with open(f"/proc/{q}/cmdline", "rb") as f:
                    cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
                os.kill(q, signal.SIGKILL)
                stopped.append({"pid": q, "cmd": cmd[:300]})
            except OSError:
                pass
        time.sleep(0.2)
    return stopped


def launch(cmd, cwd, env, log_path, sandbox=True, pass_fds=(), stdin=subprocess.DEVNULL, fs=None):
    """Start `cmd` in a session of its own, with the network filter (unless `sandbox` is off) and the FsPolicy `fs`."""
    def preexec():
        if sandbox:
            no_network()
        if fs is not None:
            fs.apply()
    log = open(log_path, "ab")
    try:
        return subprocess.Popen(cmd, cwd=cwd, env=env, stdin=stdin, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, close_fds=True, pass_fds=pass_fds,
                                preexec_fn=preexec if sandbox or fs is not None else None)
    finally:
        log.close()
        if fs is not None:
            fs.close()


def wait_until(proc, deadline):
    """Wait for proc until the absolute time `deadline`; kill its session and our other descendants at the deadline.
    Returns (returncode or None if killed, seconds waited)."""
    t0 = time.time()
    try:
        rc = proc.wait(timeout=max(0.0, deadline - time.time()))
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        rc = None
    return rc, time.time() - t0


STRICT_ROOTS = ["/", "/tmp", "/var/tmp", "/dev/shm", "/dev/mqueue", "/run"]
STRICT_EXCLUDE = ["/proc", "/sys", "/logs"]


def stray_files(since, exclude=()):
    """Strict mode: files and symbolic links made or changed anywhere a process could leave them for another (each root's
    filesystem, /dev/shm and POSIX message queues included), except under `exclude` and the always-excluded system paths."""
    seen, out = set(), []
    # AR_STRICT_ROOTS (colon-separated) narrows the scan, for a run of --strict outside a container, where the user's
    # other work would otherwise be found too; the verifier's container never sets it.
    roots = os.environ["AR_STRICT_ROOTS"].split(":") if os.environ.get("AR_STRICT_ROOTS") else STRICT_ROOTS
    for f in new_files(roots, since, exclude=list(exclude) + STRICT_EXCLUDE):
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def new_sysv_ipc(since):
    """Strict mode: System V shared memory segments, semaphore sets and message queues created or changed at or after
    `since` (the evaluator creates none). One a model process leaves could pass data to the next outside the file system.
    As root (the verifier's container) every such object counts, since a root process can create one under another user
    id; as any other user only that user's own, which keeps other users' objects on a shared host out.
    Reported, never removed: a run that leaves one fails anyway, and removing objects is not the evaluator's business."""
    found, uid = [], os.getuid()
    for kind in ("shm", "sem", "msg"):
        try:
            with open(f"/proc/sysvipc/{kind}") as f:
                lines = f.read().strip().splitlines()
        except OSError:
            continue
        head = lines[0].split() if lines else []
        for line in lines[1:]:
            row = dict(zip(head, line.split()))
            try:
                if (uid == 0 or int(row.get("cuid", -1)) == uid) and int(row.get("ctime", 0)) >= int(since):
                    found.append(f"{kind} {row.get('shmid') or row.get('semid') or row.get('msqid')}")
            except ValueError:
                continue
    return found


def new_files(roots, since, exclude=()):
    """Files and symbolic links under `roots` (one filesystem each) made or changed at or after `since`, except under
    `exclude` prefixes. It goes by the change time (st_ctime), which no process can set back, unlike the modification
    time. Run as a user other than root, only that user's files count: no process of it can make one someone else owns."""
    found, uid = [], os.getuid()
    excl = tuple(os.path.abspath(e).rstrip("/") + "/" for e in exclude)
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root, onerror=lambda e: None):
            if (dirpath.rstrip("/") + "/").startswith(excl):
                dirnames[:] = []
                continue
            try:
                dev = os.lstat(root).st_dev
                dirnames[:] = [d for d in dirnames if os.lstat(os.path.join(dirpath, d)).st_dev == dev
                               and not (os.path.join(dirpath, d) + "/").startswith(excl)]
            except OSError:
                pass
            links = [d for d in dirnames if os.path.islink(os.path.join(dirpath, d))]  # links to directories
            for fn in filenames + links:
                p = os.path.join(dirpath, fn)
                try:
                    st = os.lstat(p)
                except OSError:
                    continue
                if st.st_ctime >= since and (uid == 0 or st.st_uid == uid) and not p.startswith(excl):
                    found.append(p)
    return found
