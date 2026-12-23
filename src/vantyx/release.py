"""Verify the repository and build dist/VANTYX-AI-FACTORY.zip."""
import json, re, shutil, time, zipfile
from .common import ROOT, StageError, art, gguf_path, log, path, sha256, write_json
from . import gguf

TOP = "VANTYX-AI-FACTORY"
# Allowlist: anything not listed here (.env, private data, weights, caches) cannot leak into the ZIP.
INCLUDE_DIRS = ["src", "workflows", "configs", "scripts", "tests", "docs", "requirements",
                "datasets/examples", "video", "mcp", "opencode", "notebooks", ".github", "adapters"]
INCLUDE_FILES = ["README.md", "LICENSE", ".gitignore", ".gitattributes", ".env.example", "pyproject.toml",
                 "main.py", "datasets/private/.gitkeep", "datasets/private/marketing/.gitkeep",
                 "datasets/private/automation/.gitkeep", "RUN_ALL.bat", "RUN_MODEL.bat",
                 "RUN_VIDEO_FACTORY.bat", "RUN_MCP_SETUP.bat", "RUN_DIAGNOSTICS.bat", "run_all.sh",
                 "run_model.sh", "run_video_factory.sh", "run_mcp_setup.sh", "run_diagnostics.sh"]
DOCS = ["INSTALL", "WINDOWS", "LINUX", "TRAINING", "OPENCODE", "MCP", "VIDEO", "TROUBLESHOOTING",
        "MODEL_CARD", "LICENSES", "MEMORY_REPORT", "STATUS"]
SECRET = re.compile(r"(sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|"
                    r"shpat_[a-f0-9]{30,}|AKIA[0-9A-Z]{16}|EAA[A-Za-z0-9]{60,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")


def collect():
    files = [ROOT / f for f in INCLUDE_FILES]
    missing = [f for f in INCLUDE_FILES if not (ROOT / f).is_file()]
    missing += [f"docs/{d}.md" for d in DOCS if not (ROOT / "docs" / f"{d}.md").is_file()]
    for n in range(7):
        if not list((ROOT / "workflows").glob(f"workflow_{n}_*/run.py")):
            missing.append(f"workflow {n}")
    if missing:
        raise StageError(f"mandatory files missing: {missing}")
    for d in INCLUDE_DIRS:
        files += [f for f in sorted((ROOT / d).rglob("*"))
                  if f.is_file() and not {"__pycache__", ".pytest_cache"} & set(f.parts)]
    for f in files:
        if f.is_symlink():
            raise StageError(f"refusing to package symlink {f}")
        if SECRET.search(f.read_text(encoding="utf-8", errors="ignore")):
            raise StageError(f"possible secret in {f.relative_to(ROOT)}; remove it before releasing")
    for f in files:
        if f.suffix == ".json":
            try:
                json.loads(f.read_text(encoding="utf-8"))
            except ValueError as e:
                raise StageError(f"invalid JSON {f.relative_to(ROOT)}: {e}")
        if f.suffix == ".py":
            try:
                compile(f.read_text(encoding="utf-8"), str(f), "exec")
            except SyntaxError as e:
                raise StageError(f"syntax error: {e}")
    return files


def release(cfg, source_only=False, dist="dist"):
    files = collect()
    r = cfg["release"]
    extra, model_info = [], None
    if not source_only:
        model = gguf_path(cfg)
        meta = gguf.validate(model, expect_quantized=True)
        if not str(cfg.get("weights", "")).startswith("real"):
            raise StageError(f"refusing to release a model whose weights are '{cfg.get('weights')}'")
        report = art(cfg, "benchmarks", "benchmark.json")
        if not report.is_file():
            raise StageError("no benchmark report; run workflow 5")
        bench = json.loads(report.read_text())
        if not bench.get("passed") or bench.get("sha256") != sha256(model):
            raise StageError("benchmark did not pass for this exact model file; rerun workflow 5")
        model_info = {"file": model.name, "sha256": bench["sha256"], **meta}
        extra += [(report, "artifacts/benchmarks/benchmark.json"),
                  (report.with_suffix(".md"), "artifacts/benchmarks/benchmark.md")]
        if r.get("include_model"):
            extra.append((model, f"models/{model.name}"))
    out = path(dist)
    for f in sorted(art(cfg, "evidence").glob("*.json")):
        extra.append((f, f"artifacts/evidence/{f.name}"))
    stage = out / "release" / TOP
    if stage.exists():
        shutil.rmtree(stage)
    for src, rel in [(f, f.relative_to(ROOT).as_posix()) for f in files] + extra:
        dst = stage / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    listed = sorted(f for f in stage.rglob("*") if f.is_file())
    sums = {f.relative_to(stage).as_posix(): sha256(f) for f in listed}
    write_json(stage / "MANIFEST.json", {
        "name": TOP, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_only": source_only, "model": model_info,
        "model_included": bool(model_info and r.get("include_model")), "files": len(sums)})
    sums["MANIFEST.json"] = sha256(stage / "MANIFEST.json")
    (stage / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sorted(sums.items())), newline="\n")
    zpath = out / f"{TOP}.zip"
    tmp = zpath.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(stage.rglob("*")):
            if f.is_file():
                z.write(f, f"{TOP}/{f.relative_to(stage).as_posix()}")
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None or f"{TOP}/SHA256SUMS" not in z.namelist():
            raise StageError("ZIP validation failed")
    tmp.replace(zpath)
    (out / f"{TOP}.zip.sha256").write_text(f"{sha256(zpath)}  {zpath.name}\n")
    log.info("release: %s (%d files%s)", zpath, len(sums) + 1, ", SOURCE ONLY, no model" if source_only else "")
    return zpath
