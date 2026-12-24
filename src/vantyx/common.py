"""Config, logging, resume state, subprocess and system probes (stdlib only)."""
import ctypes, hashlib, json, logging, os, platform, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger("vantyx")


class StageError(Exception):
    code = 1

class ConfigError(StageError):
    code = 2

class PreflightError(StageError):
    code = 3

class Incomplete(StageError):
    code = 75  # training paused with a checkpoint; run again to continue


def _merge(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return out


def _read_config(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ConfigError(f"cannot read config {path}: {e}")
    parent = data.pop("extends", None)
    return _merge(_read_config(Path(path).parent / parent), data) if parent else data


REQUIRED = {
    "name": str, "base_model": str, "artifacts": str, "model_file": str, "llama_dir": str,
    "data": dict, "train": dict, "quantize": dict, "benchmark": dict, "serve": dict, "release": dict,
}


def load_config(path=None):
    cfg = _read_config(path or ROOT / "configs" / "default.json")
    for key, typ in REQUIRED.items():
        if not isinstance(cfg.get(key), typ):
            raise ConfigError(f"config key '{key}' must be a {typ.__name__}")
    t = cfg["train"]
    for key in ("epochs", "batch_size", "learning_rate", "lora_r", "max_length"):
        if not isinstance(t.get(key), (int, float)) or t[key] <= 0:
            raise ConfigError(f"train.{key} must be a positive number")
    if not 0 < cfg["data"].get("validation_fraction", 0) < 1:
        raise ConfigError("data.validation_fraction must be between 0 and 1")
    if not cfg["model_file"].endswith(".gguf"):
        raise ConfigError("model_file must end with .gguf")
    for key in ("context", "threads", "batch_size", "port"):
        if not isinstance(cfg["serve"].get(key), int) or cfg["serve"][key] < 0:
            raise ConfigError(f"serve.{key} must be a non-negative integer")
    return cfg


def path(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def art(cfg, *parts):
    return path(cfg["artifacts"]).joinpath(*parts)


def gguf_path(cfg):
    return art(cfg, "gguf", cfg["model_file"])


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(p, data):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)  # atomic: a crash never leaves half a state file


def fingerprint(obj, files):
    """Changes when the settings or any input file's contents change (stable across fresh checkouts)."""
    items = [json.dumps(obj, sort_keys=True)]
    for f in files:
        f = Path(f)
        for x in sorted(f.rglob("*")) if f.is_dir() else [f]:
            if x.is_file():
                items.append(f"{x}:{sha256(x)}")
    return hashlib.sha256("\n".join(items).encode()).hexdigest()


def run(cmd, cwd=None):
    cmd = [str(c) for c in cmd]
    log.info("$ %s", " ".join(cmd))
    try:
        r = subprocess.run(cmd, cwd=cwd)
    except OSError as e:
        raise PreflightError(f"cannot start {cmd[0]}: {e}")
    if r.returncode:
        raise StageError(f"command failed with exit code {r.returncode}: {cmd[0]}")


def llama_bin(cfg, name):
    exe = name + (".exe" if os.name == "nt" else "")
    for p in [path(cfg["llama_dir"]) / "bin" / exe]:
        if p.is_file():
            return p
    found = shutil.which(name)
    if found:
        return Path(found)
    raise PreflightError(f"{name} not found. Run: python scripts/setup_llama.py")


class _MemStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (n, ctypes.c_ulonglong) for n in
        ("total", "avail", "tp", "ap", "tv", "av", "ave")]


def ram_mb():
    """(total, available) in MiB, or (None, None) if this OS is unsupported."""
    if os.name == "nt":
        s = _MemStatus()
        s.length = ctypes.sizeof(s)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.total >> 20, s.avail >> 20
    try:
        info = dict(l.split(":", 1) for l in open("/proc/meminfo"))
        return tuple(int(info[k].split()[0]) // 1024 for k in ("MemTotal", "MemAvailable"))
    except OSError:
        return None, None


def peak_rss_mb(proc):
    """Peak resident memory of a still-running subprocess.Popen, in MiB."""
    if os.name == "nt":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
                (n, ctypes.c_size_t) for n in
                ("peak", "ws", "a", "b", "c", "d", "pagefile", "peakpagefile")]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(int(proc._handle)), ctypes.byref(c), c.cb)
        return c.peak >> 20 if ok else None
    try:
        for line in open(f"/proc/{proc.pid}/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) // 1024
    except OSError:
        return None


def diagnostics(cfg):
    total, avail = ram_mb()
    target = art(cfg)
    while not target.exists():
        target = target.parent
    gpu = None
    if shutil.which("nvidia-smi"):
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True)
        gpu = r.stdout.strip() if r.returncode == 0 else None
    from importlib.util import find_spec
    return {
        "os": f"{platform.system()} {platform.release()} {platform.machine()}",
        "python": platform.python_version(),
        "cpus": os.cpu_count(), "ram_total_mb": total, "ram_available_mb": avail,
        "disk_free_gb": round(shutil.disk_usage(target).free / 1e9, 1), "gpu": gpu,
        "modules": {m: find_spec(m) is not None for m in
                    ("torch", "transformers", "peft", "gguf", "bitsandbytes", "mcp")},
        "ffmpeg": bool(shutil.which("ffmpeg")), "ffprobe": bool(shutil.which("ffprobe")),
    }


def require_modules(*names):
    from importlib.util import find_spec
    missing = [n for n in names if find_spec(n) is None]
    if missing:
        raise PreflightError(f"missing Python packages {missing}. Run: pip install -r requirements/train.txt")


def setup_logging(cfg):
    d = art(cfg, "logs")
    d.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(d / "vantyx.log", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
