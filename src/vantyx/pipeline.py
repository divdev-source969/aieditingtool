"""The seven workflows' shared runner: validation, resume, verification, diagnostics."""
import argparse, importlib.util, json, sys, time, traceback
from .common import (ROOT, ConfigError, Incomplete, PreflightError, StageError, art, diagnostics, fingerprint,
                     load_config, log, setup_logging, write_json)


def stage(n):
    hits = list((ROOT / "workflows").glob(f"workflow_{n}_*/run.py"))
    if not hits:
        raise ConfigError(f"no workflow {n}")
    spec = importlib.util.spec_from_file_location(f"wf{n}", hits[0])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _state(cfg):
    f = art(cfg, "state.json")
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        return {}


def run_stage(cfg, n, resume=False, skip_training=False):
    mod = stage(n)
    state = _state(cfg)
    stamp = fingerprint([cfg, n], mod.inputs(cfg))
    if resume and state.get(str(n)) == stamp:
        try:
            mod.verify(cfg)
            log.info("[%d] %s: already done, skipping", n, mod.TITLE)
            return
        except StageError as e:
            log.warning("[%d] previous output invalid (%s); rerunning", n, e)
    if skip_training and n in (1, 2):
        mod.verify(cfg)  # raises if there is no matching adapter to reuse
        log.info("[%d] reusing existing adapter", n)
    else:
        log.info("[%d] %s: start", n, mod.TITLE)
        start = time.monotonic()
        state.pop(str(n), None)
        write_json(art(cfg, "state.json"), state)
        mod.run(cfg)
        mod.verify(cfg)
        seconds = round(time.monotonic() - start, 1)
        write_json(art(cfg, "evidence", f"workflow_{n}.json"), {
            "workflow": n, "title": mod.TITLE, "executed_and_verified": True, "seconds": seconds,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "weights": cfg.get("weights"), "base_model": cfg["base_model"]})
        log.info("[%d] %s: done in %.1f s", n, mod.TITLE, seconds)
    state[str(n)] = stamp
    write_json(art(cfg, "state.json"), state)


def preflight(cfg, stages):
    d = diagnostics(cfg)
    log.info("system: %s", json.dumps(d))
    problems = []
    need = set()
    if set(stages) & {1, 2, 3, 4}:
        need |= {"torch", "transformers", "peft"}
    if set(stages) & {4, 5, 6}:
        need.add("gguf")
    problems += [f"Python package missing: {m}" for m in sorted(need) if not d["modules"][m]]
    if set(stages) & {1, 2} and not d["gpu"] and not cfg["train"].get("allow_cpu"):
        problems.append("training needs a CUDA GPU (see docs/TRAINING.md) or --skip-training with adapters")
    if set(stages) & {1, 2, 3, 4, 5} and d["disk_free_gb"] < cfg.get("min_free_disk_gb", 30):
        problems.append(f"only {d['disk_free_gb']} GB free disk, need {cfg.get('min_free_disk_gb', 30)}")
    if problems:
        raise PreflightError("; ".join(problems))


def execute(cfg, stages, resume=False, skip_training=False):
    current = None
    try:
        for current in stages:
            run_stage(cfg, current, resume, skip_training)
        return 0
    except Incomplete as e:
        log.info("%s", e)
        return e.code
    except KeyboardInterrupt:
        log.error("interrupted; rerun with --resume")
        return 130
    except Exception as e:  # top level only: every failure becomes a report and an exit code
        code = getattr(e, "code", 1) if isinstance(e, StageError) else 1
        report = art(cfg, "logs", f"diagnostic-{time.strftime('%Y%m%d-%H%M%S')}.json")
        write_json(report, {"stage": current, "error": str(e), "exit_code": code,
                            "traceback": traceback.format_exc(), "system": diagnostics(cfg)})
        log.error("workflow %s failed: %s", current, e)
        log.error("diagnostic report: %s", report)
        return code


def cli(argv=None, only=None):
    ap = argparse.ArgumentParser(description="VANTYX AI FACTORY")
    ap.add_argument("command", nargs="?", choices=["serve", "diagnostics"])
    ap.add_argument("--config", help="JSON config (default configs/default.json)")
    if only is None:
        ap.add_argument("--workflow", type=int, choices=range(7), default=0)
        ap.add_argument("--rebuild", choices=["gguf", "zip"])
    ap.add_argument("--resume", action="store_true", help="skip stages whose inputs are unchanged")
    ap.add_argument("--skip-training", action="store_true", help="reuse existing adapters")
    ap.add_argument("--source-only", action="store_true", help="workflow 6: package without a model")
    a = ap.parse_args(argv)
    try:
        cfg = load_config(a.config)
    except ConfigError as e:
        print(f"configuration error: {e}", file=sys.stderr)
        return 2
    setup_logging(cfg)
    if a.command == "diagnostics":
        print(json.dumps(diagnostics(cfg), indent=2))
        return 0
    if a.command == "serve":
        from . import serve
        from .common import gguf_path, run
        try:
            serve.preflight(cfg, gguf_path(cfg))
            run(serve.command(cfg, gguf_path(cfg)))
        except KeyboardInterrupt:
            return 0
        except StageError as e:
            log.error("%s", e)
            return e.code
        return 0
    cfg["release"]["source_only"] = a.source_only
    n = only if only is not None else a.workflow
    stages = [n] if n else list(range(1, 7))
    if only is None and a.rebuild:
        stages = [4, 5] if a.rebuild == "gguf" else [6]
    try:
        preflight(cfg, [s for s in stages if not (a.skip_training and s in (1, 2))
                        and not (s in (4, 5, 6) and a.source_only)])
    except PreflightError as e:
        log.error("preflight failed: %s", e)
        write_json(art(cfg, "logs", "diagnostic-preflight.json"), {"error": str(e), "system": diagnostics(cfg)})
        return 3
    return execute(cfg, stages, a.resume, a.skip_training)
