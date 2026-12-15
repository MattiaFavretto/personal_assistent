"""Child-side runner. Standalone: imports nothing from ``brain``.

Started as ``python -I -S runner.py``. Protocol (JSON lines) over stdin/stdout:
  host -> child: {"t":"init", code, manifest, limits, allow_read}, then {"t":"ret", id, ok, result|error_type,error}
  child -> host: {"t":"out"|"err", d}, {"t":"call", id, fn, args, kwargs}, {"t":"done", ok, error_type, error, violations}

All helpers are RPC stubs (they run in the host). Defense in depth inside the
child: resource limits, and an audit hook that blocks network, process creation,
any write, and reads outside the allowed roots. The audit hook is NOT a hard
security boundary (see README); use DockerSandbox for stronger isolation.
"""
import builtins
import inspect
import json
import linecache
import os
import sys
import sysconfig
import threading
import traceback
import types

_lock = threading.RLock()


class SandboxViolation(PermissionError):
    pass


class _Framed:
    """File-like stdout/stderr that forwards text to the host as frames."""

    def __init__(self, channel, ctrl_w):
        self.channel, self.w, self.buf = channel, ctrl_w, []
        self.encoding = "utf-8"

    def write(self, s):
        if not isinstance(s, str):
            s = str(s)
        self.buf.append(s)
        if "\n" in s or sum(map(len, self.buf)) > 8192:
            self.flush()
        return len(s)

    def flush(self):
        if self.buf:
            data, self.buf = "".join(self.buf), []
            with _lock:
                self.w.write(json.dumps({"t": self.channel, "d": data}) + "\n")
                self.w.flush()

    def isatty(self):
        return False

    def writable(self):
        return True


def _apply_limits(limits):
    try:
        import resource
    except ImportError:  # Windows: only the host's wall-clock limit applies
        return
    cpu = int(limits["cpu_s"])
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    mem = int(limits["memory_mb"]) * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))  # no file can grow: writes fail
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


BLOCKED_PREFIXES = (
    "socket.", "subprocess.", "_posixsubprocess", "os.exec", "os.fork", "os.spawn", "os.posix_spawn",
    "os.system", "os.kill", "os.killpg", "ctypes.", "pty.", "os.remove", "os.rename", "os.rmdir",
    "os.mkdir", "os.truncate", "os.chmod", "os.chown", "os.link", "os.symlink", "os.mkfifo", "os.mknod",
    "os.utime", "shutil.", "tempfile.", "winreg.", "msvcrt.",
)
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
SPECIAL_FILES = {os.devnull, "/dev/urandom", "/dev/random"}


def _install_hook(allow_read, violations):
    real = os.path.realpath
    sys_roots = {real(p) for p in sys.path if p and os.path.exists(p)}
    for k in ("stdlib", "platstdlib"):
        sys_roots.add(real(sysconfig.get_paths()[k]))
    sys_roots.add("/usr/share/zoneinfo")
    user_roots = [real(p) for p in allow_read]
    cwd = real(os.getcwd())
    busy = threading.local()

    def under(p, roots):
        return any(p == r or p.startswith(r.rstrip(os.sep) + os.sep) for r in roots)

    def violate(msg):
        violations.append(msg)
        try:
            sys.stderr.write(f"[sandbox] blocked: {msg}\n")
        except Exception:
            pass
        raise SandboxViolation(f"sandbox: {msg}")

    def check_read(path):
        if isinstance(path, int):
            return
        if path is None:
            path = "."
        if isinstance(path, bytes):
            path = os.fsdecode(path)
        p = real(os.fspath(path))
        base = os.path.basename(p)
        if base.startswith("<") and base.endswith(">"):  # pseudo-files in tracebacks
            return
        if p in SPECIAL_FILES or p == cwd or under(p, sys_roots):
            return
        if under(p, user_roots):
            if ".git" in p.split(os.sep):
                violate(f"read of .git directory: {p}")
            return
        violate(f"read outside allowed roots: {p}")

    def hook(event, args):
        if getattr(busy, "on", False):
            return
        busy.on = True
        try:
            if event.startswith(BLOCKED_PREFIXES):
                violate(f"{event} is not allowed")
            elif event == "open":
                path, mode, flags = args
                is_write = (isinstance(flags, int) and flags & WRITE_FLAGS) or (
                    isinstance(mode, str) and any(c in mode for c in "wax+"))
                if is_write and not isinstance(path, int):
                    violate(f"write access to {os.fspath(path)!r}")
                check_read(path)
            elif event in ("os.listdir", "os.scandir"):
                check_read(args[0])
        finally:
            busy.on = False

    sys.addaudithook(hook)


_BUILTIN_ERRORS = {
    n: c for n, c in vars(builtins).items()
    if isinstance(c, type) and issubclass(c, Exception) and n not in ("SandboxViolation",)
}


def _build_api(manifest, call):
    mod = types.ModuleType("brain_api")
    names = []
    for m in manifest:
        def make(name):
            def f(*args, **kwargs):
                return call(name, list(args), kwargs)
            return f
        f = make(m["name"])
        f.__name__ = m["name"]
        f.__qualname__ = m["name"]
        f.__doc__ = m["doc"]
        setattr(mod, m["name"], f)
        names.append(m["name"])
    mod.__all__ = names
    sys.modules["brain_api"] = mod
    return mod


def main():
    sys.dont_write_bytecode = True
    r_fd, w_fd = os.dup(0), os.dup(1)
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.dup2(2, 1)  # stray fd-1 writes become stderr
    ctrl_r = os.fdopen(r_fd, "r", encoding="utf-8", newline="\n")
    ctrl_w = os.fdopen(w_fd, "w", encoding="utf-8", newline="\n")

    def send(obj):
        with _lock:
            ctrl_w.write(json.dumps(obj) + "\n")
            ctrl_w.flush()

    init = json.loads(ctrl_r.readline())
    sys.stdout, sys.stderr = _Framed("out", ctrl_w), _Framed("err", ctrl_w)
    next_id = [0]

    def call(name, args, kwargs):
        with _lock:
            next_id[0] += 1
            cid = next_id[0]
            send({"t": "call", "id": cid, "fn": name, "args": args, "kwargs": kwargs})
            msg = json.loads(ctrl_r.readline() or "null")
        if msg is None:
            raise RuntimeError("host closed the channel")
        if msg["ok"]:
            return msg["result"]
        cls = _BUILTIN_ERRORS.get(msg["error_type"])
        if cls is not None:
            raise cls(msg["error"])
        raise RuntimeError(f"{msg['error_type']}: {msg['error']}")

    api = _build_api(init["manifest"], call)
    code = init["code"]
    violations = []
    # preload everything that error reporting needs, before the hook is active
    compiled_err = None
    try:
        compiled = compile(code, "<snippet>", "exec")
    except SyntaxError as e:
        compiled, compiled_err = None, e
    linecache.getlines(__file__)
    linecache.cache["<snippet>"] = (len(code), None, code.splitlines(True), "<snippet>")
    _apply_limits(init["limits"])
    _install_hook(init.get("allow_read", []), violations)

    result = {"t": "done", "ok": True, "error_type": None, "error": None}
    ns = {"__name__": "__main__", "__builtins__": builtins}
    ns.update({n: getattr(api, n) for n in api.__all__})
    try:
        if compiled_err is not None:
            raise compiled_err
        exec(compiled, ns)
    except SystemExit as e:
        if e.code not in (None, 0):
            result.update(ok=False, error_type="SystemExit", error=str(e.code))
    except BaseException as e:  # noqa: BLE001 - everything is reported to the host
        try:
            frames = [f for f in traceback.extract_tb(e.__traceback__) if f.filename != __file__]
            err = sys.stderr
            if frames:
                err.write("Traceback (most recent call last):\n" + "".join(traceback.format_list(frames)))
            err.write("".join(traceback.format_exception_only(type(e), e)))
        except BaseException:
            pass
        result.update(ok=False, error_type=type(e).__name__, error=(str(e) or type(e).__name__)[:500])
    sys.stdout.flush()
    sys.stderr.flush()
    result["violations"] = violations
    send(result)
    os._exit(0)


if __name__ == "__main__":
    main()
