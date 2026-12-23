import asyncio, json, shutil, sys, zipfile
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vantyx import common, data, mcp, pipeline, release, serve, video  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    c = common.load_config(ROOT / "configs" / "smoke.json")
    c["artifacts"] = str(tmp_path)
    return c


def test_configs_load_and_bad_config_rejected(tmp_path):
    for f in (ROOT / "configs").glob("*.json"):
        common.load_config(f)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"extends": str(ROOT / "configs/default.json"), "train": {"epochs": 0}}))
    with pytest.raises(common.ConfigError):
        common.load_config(bad)


def test_all_workflows_load():
    for n in range(7):
        pipeline.stage(n)


def test_dataset_formats_dedupe_invalid_and_synthetic(tmp_path):
    (tmp_path / "a.jsonl").write_text('{"instruction":"a","output":"b"}\nnot json\n{"instruction":"A","output":"B"}\n'
                                      '{"instruction":"s","output":"s","synthetic":true}\n')
    (tmp_path / "b.json").write_text('[{"instruction":"c","output":"d"},{"instruction":"","output":"x"}]')
    (tmp_path / "c.csv").write_text('instruction,output\ne,"multi\nline"\n')
    (tmp_path / "d.md").write_text("### Instruction\nq\n### Response\nr\n")
    tr, va, st = data.load([tmp_path], 0.25)
    assert (len(tr) + len(va), st["invalid"], st["duplicates_removed"], st["synthetic_excluded"]) == (4, 2, 1, 1)


def test_tool_call_to_unknown_tool_is_invalid():
    with pytest.raises(ValueError):
        data.normalise({"messages": [{"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "x", "arguments": {}}}]}]})


def test_tool_case_scoring():
    case = {"expect_tool": "get_price", "expect_args": {"sku": "A"}}
    reply = lambda a: {"choices": [{"message": {"tool_calls": [{"function": {"name": "get_price", "arguments": a}}]}}]}
    assert serve.check_tool_case(reply('{"sku":"A"}'), case)
    assert not serve.check_tool_case(reply('{"sku":"B"}'), case)
    assert not serve.check_tool_case(reply("not json"), case)


def test_resume_and_failure_stops(cfg, monkeypatch):
    calls = []

    class Stage:
        TITLE = "x"
        def __init__(self, n): self.n = n
        def inputs(self, c): return []
        def verify(self, c): pass
        def run(self, c):
            calls.append(self.n)
            if self.n == 2:
                raise common.StageError("boom")
    monkeypatch.setattr(pipeline, "stage", Stage)
    assert pipeline.execute(cfg, [1, 2, 3]) == 1 and calls == [1, 2]
    assert pipeline.execute(cfg, [1], resume=True) == 0 and calls == [1, 2]
    evidence = common.art(cfg, "evidence")
    assert (evidence / "workflow_1.json").is_file() and not (evidence / "workflow_2.json").exists()
    assert list(common.art(cfg, "logs").glob("diagnostic-*.json"))


def test_gguf_validation_rejects_junk(tmp_path):
    pytest.importorskip("gguf")
    from vantyx import gguf
    f = tmp_path / "x.gguf"
    f.write_bytes(b"GGUF" + b"\0" * 2000)
    with pytest.raises(common.StageError):
        gguf.validate(f)
    with pytest.raises(common.StageError):
        gguf.validate(tmp_path / "missing.gguf")


def test_mcp_registry_and_secret_rules(tmp_path):
    servers = mcp.load_registry()
    assert not any(s["enabled"] for s in servers.values())
    bad = tmp_path / "r.json"
    bad.write_text(json.dumps({"servers": {"x": {"transport": "http", "enabled": False, "url": "https://x",
                                                 "headers": {"Authorization": "Bearer literal"}}}}))
    with pytest.raises(common.ConfigError):
        mcp.load_registry(bad)


def test_approval_gate_denies_without_human():
    srv = {"auto_approve": ["get_price", "refund_order"]}
    assert not mcp.needs_approval(srv, "get_price")
    assert mcp.needs_approval(srv, "refund_order")  # risky words override the allowlist
    assert mcp.needs_approval(srv, "anything_else")
    out = asyncio.run(mcp.call_tool(srv, "refund_order", {}, approve=lambda *a: False))
    assert out.startswith("DENIED")


def test_mcp_round_trip_with_demo_server():
    """Real MCP stdio connection; only the model is scripted."""
    pytest.importorskip("mcp")
    servers = {"demo": {**mcp.load_registry()["demo"], "enabled": True}}
    call = lambda i, n, a: {"role": "assistant", "content": "", "tool_calls": [
        {"id": str(i), "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}]}
    script = iter([call(1, "demo__get_price", {"sku": "TEE-01"}),
                   call(2, "demo__update_price", {"sku": "TEE-01", "price": 1}),
                   {"role": "assistant", "content": "done"}])
    answer, msgs = asyncio.run(mcp.agent("t", servers, lambda m, t: next(script), approve=lambda *a: False))
    results = [m["content"] for m in msgs if m["role"] == "tool"]
    assert answer == "done" and "24.0 USD" in results[0] and results[1].startswith("DENIED")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_video_render(tmp_path):
    board = {"format": "1:1", "scenes": [{"duration": 1, "text": "Hi: 100% 'ok'"}, {"duration": 1}]}
    final, content = video.render(board, tmp_path, tmp_path / "out")
    assert final.is_file() and "not AI video" in content


def test_video_validation(tmp_path):
    with pytest.raises(common.ConfigError):
        video.validate({"format": "9:16", "scenes": [{"duration": 2, "color": "red;rm"}]}, tmp_path)


def test_release_zip_checksums_and_no_secrets(cfg, tmp_path):
    z = release.release(cfg, source_only=True, dist=str(tmp_path / "dist"))
    with zipfile.ZipFile(z) as f:
        names = f.namelist()
        assert not any(n.endswith((".gguf", "/.env", ".safetensors")) for n in names)
        sums = f.read("VANTYX-AI-FACTORY/SHA256SUMS").decode().split("\n")
        import hashlib
        for line in filter(None, sums):
            digest, name = line.split("  ", 1)
            assert hashlib.sha256(f.read("VANTYX-AI-FACTORY/" + name)).hexdigest() == digest
    assert "VANTYX-AI-FACTORY/.github/workflows/ci.yml" in names


def test_release_requires_real_model(cfg, tmp_path):
    with pytest.raises(common.StageError):
        release.release(cfg, source_only=False, dist=str(tmp_path / "dist"))


def test_release_blocks_secret(tmp_path):
    assert release.SECRET.search("token = ghp_" + "a" * 36)
