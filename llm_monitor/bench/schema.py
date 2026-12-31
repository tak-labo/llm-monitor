"""Result records (docs/bench-schema.md): JSON Lines, one record per line, two schemas at version 1.

Only the fields listed here ever leave load(): the static page may be published, so anything else an input
file carries (error texts, URLs, host names) is dropped.
"""

import json
import math
from pathlib import Path

VERSION = 1
SPEED = "llm-monitor/speed"
QUALITY = "llm-monitor/quality"
MAX_TEXT = 500

_TEXT, _NUM, _BOOL = "text", "number", "bool"
_COMMON = {"model": _TEXT, "quant": _TEXT, "file": _TEXT, "engine": _TEXT, "engine_version": _TEXT,
           "config": _TEXT, "hardware": _TEXT, "flags": _TEXT, "timestamp": _TEXT}
FIELDS = {
    SPEED: _COMMON | {
        "experiment": _BOOL, "context_window": _NUM, "prompt_target": _NUM, "prompt_tokens": _NUM,
        "output_tokens": _NUM, "concurrency": _NUM, "ok": _NUM, "errors": _NUM, "prefill_tps": _NUM,
        "decode_tps": _NUM, "total_decode_tps": _NUM, "total_tps": _NUM, "ttft_s": _NUM, "vram_mib": _NUM,
        "power_w": _NUM, "temp_c": _NUM},
    QUALITY: _COMMON | {
        "eval": _TEXT, "eval_version": _TEXT, "dataset_sha256": _TEXT, "subset": _TEXT, "n": _NUM, "passed": _NUM,
        "pass_at_1": _NUM, "errors": _NUM, "truncated": _NUM, "seed": _NUM, "temperature": _NUM,
        "max_tokens": _NUM, "sandbox": _TEXT, "extra_body": _TEXT},
}
REQUIRED = {SPEED: ("model", "engine", "concurrency"), QUALITY: ("model", "engine", "eval", "n", "pass_at_1")}


def clean(record):
    """-> a record with only known, well-typed fields; raises ValueError if it cannot be used."""
    if not isinstance(record, dict):
        raise ValueError("a record must be a JSON object")
    schema = record.get("schema")
    if schema not in FIELDS:
        raise ValueError(f"unknown schema {schema!r}")
    if record.get("version") != VERSION:
        raise ValueError(f"unsupported {schema} version {record.get('version')!r}")
    out = {"schema": schema, "version": VERSION}
    for name, kind in FIELDS[schema].items():
        value = record.get(name)
        if value is None or value == "":
            continue
        if kind == _TEXT:
            out[name] = str(value)[:MAX_TEXT]
        elif kind == _BOOL:
            out[name] = bool(value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            out[name] = value
        else:
            raise ValueError(f"{name} must be a number, got {value!r}")
    missing = [n for n in REQUIRED[schema] if n not in out]
    if missing:
        raise ValueError("missing " + ", ".join(missing))
    return out


def is_legacy(record):
    """A line of the older bench.py output: {"label", "prompt_target", "conc", "pp_tps", ...}."""
    return isinstance(record, dict) and "schema" not in record and "label" in record and "conc" in record


def _engine_from_label(label):
    return next((name for prefix, name in (("llama", "llama.cpp"), ("vllm", "vLLM"), ("strata", "Strata"))
                 if label.startswith(prefix)), "unknown")


def from_legacy(row, manifest=None):
    """One bench.py line plus the manifest entry for its label (that format names no model or engine)."""
    manifest = manifest or {}
    label = str(row["label"])
    meta = dict(manifest.get("defaults") or {})
    meta.update((manifest.get("labels") or {}).get(label) or {})
    gpu = row.get("gpu") or {}
    record = {name: meta[name] for name in FIELDS[SPEED] if name in meta}
    record.update({
        "schema": SPEED, "version": VERSION,
        "model": meta.get("model", label), "engine": meta.get("engine", _engine_from_label(label)),
        "config": meta.get("config", label),
        "prompt_target": row.get("prompt_target"), "prompt_tokens": row.get("prompt_tokens"),
        "output_tokens": row.get("output_tokens"), "concurrency": row.get("conc"), "ok": row.get("ok"),
        "errors": len(row.get("errors") or []), "prefill_tps": row.get("pp_tps"),
        "decode_tps": row.get("tg_tps_per_req"), "total_decode_tps": row.get("tg_tps_total"),
        "total_tps": row.get("e2e_output_tps"), "ttft_s": row.get("ttft_s"), "vram_mib": gpu.get("vram_max_mib"),
        "power_w": gpu.get("power_avg_w"), "temp_c": gpu.get("temp_max_c"),
    })
    return clean(record)


def files_in(paths):
    for path in map(Path, paths):
        if path.is_dir():
            yield from sorted(path.glob("*.jsonl"))
        else:
            yield path


def load(paths, manifest=None):
    """-> (records, problems). A bad line is reported and skipped, not fatal."""
    records, problems = [], []
    for path in files_in(paths):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as e:
            problems.append(f"{path.name}: {type(e).__name__}")
            continue
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                records.append(from_legacy(row, manifest) if is_legacy(row) else clean(row))
            except (ValueError, TypeError, AttributeError) as e:
                problems.append(f"{path.name}:{number}: {e}")
    return records, problems


def unmatched_labels(paths, manifest):
    """Legacy labels the manifest does not describe."""
    known, found = set((manifest or {}).get("labels") or {}), set()
    for path in files_in(paths):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if is_legacy(row):
                found.add(str(row["label"]))
    return sorted(found - known)
