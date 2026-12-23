"""Load, validate, deduplicate and split instruction datasets.

Record: {"messages": [...], "tools": [...]?, "synthetic": bool?}
Also accepted: {"instruction": .., "input": ..?, "output": ..} (JSON/JSONL/CSV),
Markdown/text blocks written as "### Instruction" / "### Response".
"""
import csv, json, random, re
from pathlib import Path
from .common import ConfigError, path

ROLES = {"system", "user", "assistant", "tool"}
MD = re.compile(r"^###\s*Instruction\s*\n(.*?)^###\s*Response\s*\n(.*?)(?=^###\s*Instruction|\Z)",
                re.S | re.M | re.I)


def normalise(rec):
    """Return a clean record or raise ValueError saying why it is invalid."""
    if not isinstance(rec, dict):
        raise ValueError("record is not an object")
    msgs = rec.get("messages")
    if msgs is None:
        ins, out = str(rec.get("instruction") or "").strip(), str(rec.get("output") or "").strip()
        if not ins or not out:
            raise ValueError("needs 'messages' or non-empty 'instruction' and 'output'")
        extra = str(rec.get("input") or "").strip()
        msgs = [{"role": "user", "content": f"{ins}\n\n{extra}" if extra else ins},
                {"role": "assistant", "content": out}]
    if not isinstance(msgs, list) or not msgs:
        raise ValueError("'messages' must be a non-empty list")
    tools = rec.get("tools")
    names = {t.get("function", {}).get("name") for t in tools or []}
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            raise ValueError("bad message role")
        calls = m.get("tool_calls") or []
        if calls and m["role"] != "assistant":
            raise ValueError("only assistant messages may call tools")
        if not calls and not str(m.get("content") or "").strip():
            raise ValueError("empty message")
        for c in calls:
            fn = c.get("function", {})
            if fn.get("name") not in names:
                raise ValueError(f"tool call to undeclared tool {fn.get('name')!r}")
            if not isinstance(fn.get("arguments"), dict):
                raise ValueError("tool arguments must be a JSON object")
    if msgs[-1]["role"] != "assistant":
        raise ValueError("conversation must end with an assistant message")
    out = {"messages": msgs, "synthetic": str(rec.get("synthetic", "")).lower() in ("true", "1")}
    if tools:
        out["tools"] = tools
    return out


def read_file(p):
    """Yield (location, raw_record_or_error)."""
    p = Path(p)
    ext = p.suffix.lower()
    text = p.read_text(encoding="utf-8-sig")
    if ext == ".jsonl":
        for i, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    yield f"{p.name}:{i}", json.loads(line)
                except ValueError as e:
                    yield f"{p.name}:{i}", e
    elif ext == ".json":
        try:
            data = json.loads(text)
        except ValueError as e:
            yield p.name, e
            return
        for i, rec in enumerate(data if isinstance(data, list) else [data]):
            yield f"{p.name}[{i}]", rec
    elif ext == ".csv":
        for i, row in enumerate(csv.DictReader(text.splitlines(keepends=True)), 2):
            yield f"{p.name}:{i}", row
    elif ext in (".md", ".txt"):
        found = MD.findall(text)
        if not found:
            yield p.name, ValueError("no '### Instruction' / '### Response' blocks")
        synthetic = "synthetic" in text[:300].lower()
        for i, (a, b) in enumerate(found):
            yield f"{p.name}#{i + 1}", {"instruction": a, "output": b, "synthetic": synthetic}


def load(sources, validation_fraction=0.1, seed=42, allow_synthetic=False):
    """Return (train, validation, stats) from files or directories."""
    files = []
    for s in sources:
        s = path(s)
        if not s.exists():
            raise ConfigError(f"dataset path does not exist: {s}")
        files += sorted(x for x in s.rglob("*") if x.is_file()) if s.is_dir() else [s]
    files = [f for f in files if f.suffix.lower() in (".jsonl", ".json", ".csv", ".md", ".txt")
             and f.name.lower() != "readme.md"]
    records, seen, invalid, dups, skipped_syn = [], set(), [], 0, 0
    for f in files:
        for where, raw in read_file(f):
            try:
                if isinstance(raw, Exception):
                    raise ValueError(str(raw))
                rec = normalise(raw)
            except (ValueError, AttributeError, TypeError) as e:
                invalid.append(f"{where}: {e}")
                continue
            key = " ".join(json.dumps([rec["messages"], rec.get("tools")], sort_keys=True).lower().split())
            if key in seen:
                dups += 1
            elif rec["synthetic"] and not allow_synthetic:
                skipped_syn += 1
            else:
                seen.add(key)
                records.append(rec)
    if len(records) < 2:
        hint = (f" {skipped_syn} synthetic records were excluded (data.allow_synthetic=false): "
                "add your own data under datasets/private/." if skipped_syn else "")
        raise ConfigError(f"need at least 2 valid records, found {len(records)}.{hint}")
    random.Random(seed).shuffle(records)
    n_val = max(1, int(len(records) * validation_fraction))
    stats = {"files": len(files), "valid": len(records), "invalid": len(invalid),
             "duplicates_removed": dups, "synthetic_excluded": skipped_syn,
             "synthetic_used": sum(r["synthetic"] for r in records),
             "train": len(records) - n_val, "validation": n_val, "errors": invalid[:50]}
    return records[n_val:], records[:n_val], stats
