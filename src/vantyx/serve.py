"""Run llama-server (OpenAI-compatible: /v1/chat/completions, /v1/models, /health) and benchmark it."""
import json, subprocess, tempfile, time, urllib.error, urllib.request
from .common import (PreflightError, StageError, art, gguf_path, llama_bin, log, peak_rss_mb,
                     path, ram_mb, sha256, write_json)


def command(cfg, model, context=None, port=None, extra=()):
    s = cfg["serve"]
    cmd = [llama_bin(cfg, "llama-server"), "-m", model, "--alias", cfg["name"],
           "--host", s.get("host", "127.0.0.1"), "--port", port or s["port"],
           "-c", context or s["context"], "-b", s["batch_size"], "-ub", min(s["batch_size"], 512),
           "--parallel", 1, "--jinja", "--reasoning", "off", "--cors-origins", "localhost", "--cache-ram", 0, "--no-webui", "--fit", "off"]
    if s.get("kv_type", "f16") != "f16":  # q8_0 halves the KV cache
        cmd += ["-fa", "on", "-ctk", s["kv_type"], "-ctv", s["kv_type"]]
    if s.get("mmap") is False:
        cmd += ["-lm", "none"]
    if s["threads"]:
        cmd += ["-t", s["threads"]]
    return [str(c) for c in cmd + list(extra)]


def preflight(cfg, model):
    if not model.is_file():
        raise PreflightError(f"model not found: {model}. Run workflows 1-5 or copy the GGUF there.")
    total, avail = ram_mb()
    need = (model.stat().st_size >> 20) + cfg["serve"].get("overhead_mb", 400)
    if avail and need > avail:
        raise PreflightError(f"not enough free RAM: need roughly {need} MiB, {avail} MiB available. "
                             "Close programs, lower serve.context, or use the smaller quantization.")


def request(url, payload=None, timeout=600):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class Server:
    def __init__(self, cfg, model, context, port, extra=("-lm", "none")):  # no mmap: weights count fully in the peak
        # -lm none loads all weights into process memory, so the peak counts them in full.
        self.cmd = command(cfg, model, context, port, extra)
        self.url = f"http://127.0.0.1:{port}"
        self.timeout = cfg["benchmark"].get("load_timeout_s", 300)

    def __enter__(self):
        try:  # a stale server on this port would be benchmarked by mistake
            request(self.url + "/health", timeout=2)
            raise PreflightError(f"port already in use: {self.url}")
        except (urllib.error.URLError, OSError):
            pass
        self.log = tempfile.TemporaryFile(mode="w+")
        start = time.monotonic()
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT)
        while time.monotonic() - start < self.timeout:
            if self.proc.poll() is not None:
                break
            try:
                if request(self.url + "/health", timeout=5).get("status") == "ok":
                    self.load_s = round(time.monotonic() - start, 2)
                    return self
            except (urllib.error.URLError, OSError, ValueError):
                time.sleep(0.2)
        code = self.proc.poll()
        self.__exit__()
        hint = " The process was killed: most likely out of memory." if code in (-9, 137) else ""
        raise StageError(f"llama-server did not start (exit {code}).{hint}\n{self.tail}")

    def __exit__(self, *exc):
        self.proc.terminate()
        try:
            self.proc.wait(20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.seek(0)
        self.tail = self.log.read()[-3000:]
        self.log.close()


def check_tool_case(reply, case):
    calls = reply["choices"][0]["message"].get("tool_calls") or []
    if not calls:
        return False
    fn = calls[0]["function"]
    try:
        args = json.loads(fn["arguments"])
    except ValueError:
        return False
    return fn["name"] == case["expect_tool"] and all(
        str(args.get(k)) == str(v) for k, v in case.get("expect_args", {}).items())


def benchmark(cfg):
    b = cfg["benchmark"]
    model = gguf_path(cfg)
    preflight(cfg, model)
    try:
        cases = json.loads(path(b["cases"]).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise StageError(f"cannot read benchmark cases: {e}")
    total, _ = ram_mb()
    report = {"weights": cfg.get("weights", "real"), "kv_type": cfg["serve"].get("kv_type", "f16"), "model": model.name, "sha256": sha256(model), "file_mb": round(model.stat().st_size / 2**20, 1),
              "ram_total_mb": total, "budget_mb": b["memory_budget_mb"], "contexts": []}
    failures = []
    for i, ctx in enumerate(b["contexts"]):
        row = {"context": ctx}
        try:
            with Server(cfg, model, ctx, b["port"]) as srv:
                row["load_s"] = srv.load_s
                chat = srv.url + "/v1/chat/completions"
                # Fill most of the context so the KV cache pages are really touched.
                long = request(srv.url + "/completion", {"prompt": "brand " * int(ctx * 0.8), "n_predict": b["n_predict"]})
                tm = long["timings"]
                row.update(prompt_tokens=tm["prompt_n"], prompt_tok_s=round(tm["prompt_per_second"], 1),
                           generation_tok_s=round(tm["predicted_per_second"], 1))
                if i == 0:
                    ok = [check_tool_case(request(chat, {"messages": c["messages"], "tools": c["tools"],
                                                        "temperature": 0, "max_tokens": 128}), c)
                          for c in cases["tools"]]
                    text = []
                    for c in cases["text"]:
                        r = request(chat, {"messages": c["messages"], "temperature": 0, "max_tokens": 128})
                        got = (r["choices"][0]["message"].get("content") or "").lower()
                        text.append(c["expect_substring"].lower() in got)
                    report["tool_accuracy"] = sum(ok) / len(ok)
                    report["text_accuracy"] = sum(text) / len(text)
                row["peak_rss_mb"] = peak_rss_mb(srv.proc)
        except (StageError, urllib.error.URLError, OSError, KeyError) as e:
            row["error"] = str(e)[-1500:]
        report["contexts"].append(row)
        log.info("benchmark %s", row)
    first = report["contexts"][0]
    if first.get("error"):
        failures.append(f"inference failed at {first['context']} context")
    elif first["peak_rss_mb"] is None:
        failures.append("peak memory could not be measured on this OS")
    elif first["peak_rss_mb"] > b["memory_budget_mb"]:
        failures.append(f"peak {first['peak_rss_mb']} MiB exceeds budget {b['memory_budget_mb']} MiB")
    for key in ("tool_accuracy", "text_accuracy"):
        if report.get(key, 0) < b[f"min_{key}"]:
            failures.append(f"{key} {report.get(key, 0):.2f} below {b[f'min_{key}']}")
    report["passed"], report["failures"] = not failures, failures
    write_json(art(cfg, "benchmarks", "benchmark.json"), report)
    rows = "".join(f"| {r['context']} | {r.get('peak_rss_mb', '-')} | {r.get('load_s', '-')} | "
                   f"{r.get('prompt_tok_s', '-')} | {r.get('generation_tok_s', '-')} | {'error' if 'error' in r else 'ok'} |\n"
                   for r in report["contexts"])
    art(cfg, "benchmarks", "benchmark.md").write_text(
        f"# Benchmark: {model.name}\n\nWeights: **{report['weights']}**. KV cache: {report['kv_type']}. mmap: off.\n\nFile: {report['file_mb']} MiB. Budget: {b['memory_budget_mb']} MiB "
        f"(process peak, excludes the OS).\n\n| Context | Peak RSS MiB | Load s | Prompt tok/s | Gen tok/s | Status |\n"
        f"|---|---|---|---|---|---|\n{rows}\nTool accuracy: {report.get('tool_accuracy')}. "
        f"Text accuracy: {report.get('text_accuracy')}.\nResult: {'PASS' if not failures else 'FAIL: ' + '; '.join(failures)}\n",
        encoding="utf-8")
    if failures:
        hint = " A smaller fallback quantization was built next to the main file; test it." if cfg["quantize"].get("fallback_type") else ""
        raise StageError("benchmark failed: " + "; ".join(failures) + "." + hint)
    return report
