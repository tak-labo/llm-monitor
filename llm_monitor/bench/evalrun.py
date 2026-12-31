"""HumanEval+ pass@1 against any OpenAI-compatible chat endpoint."""

import gzip
import hashlib
import json
import random
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from .schema import QUALITY, VERSION, clean

DATASET = {
    "eval": "HumanEval+", "eval_version": "v0.1.10",
    "url": "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz",
    "sha256": "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101",
}
INSTRUCTION = ("Complete the following Python function. Reply with the complete function, including its imports "
               "and any helpers, in a single ```python code block.\n\n```python\n{prompt}\n```")
_FENCE = re.compile(r"```[\w+-]*[ \t]*\n(.*?)(?:```|\Z)", re.S)
_THINK = re.compile(r"\A.*?</think>", re.S)


def load_dataset(path=None, cache="~/.cache/llm-monitor", sha256=DATASET["sha256"]):
    """The pinned file, downloaded once; refused unless its hash matches."""
    if path is None:
        path = Path(cache).expanduser() / f"HumanEvalPlus-{DATASET['eval_version']}.jsonl.gz"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(DATASET["url"], timeout=120) as resp:
                path.write_bytes(resp.read())
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"{path}: SHA-256 does not match the pinned dataset")
    return [json.loads(line) for line in gzip.decompress(raw).decode("utf-8").splitlines() if line.strip()]


def select(tasks, limit, seed):
    """All tasks, or a fixed random subset in dataset order."""
    if not limit or limit >= len(tasks):
        return tasks, "all"
    chosen = sorted(random.Random(seed).sample(range(len(tasks)), limit))
    return [tasks[i] for i in chosen], f"random-{limit}-seed{seed}"


def extract_code(text, entry_point):
    text = _THINK.sub("", text or "")
    blocks = _FENCE.findall(text)
    if not blocks:
        return text
    defining = [b for b in blocks if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", b, re.M)]
    return (defining or blocks)[-1]


def complete(url, model, key, prompt, seed, max_tokens, extra, timeout=1800, retries=2):
    """-> (content, finish_reason)."""
    body = {"model": model, "messages": [{"role": "user", "content": INSTRUCTION.format(prompt=prompt)}],
            "temperature": 0, "seed": seed, "max_tokens": max_tokens} | extra
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    base = url.rstrip("/")
    endpoint = base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions")
    for attempt in range(retries + 1):
        try:
            request = urllib.request.Request(endpoint, json.dumps(body).encode(), headers)
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                choice = json.load(resp)["choices"][0]
            return choice["message"].get("content") or "", choice.get("finish_reason")
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            if attempt == retries:
                raise
            time.sleep(2 ** attempt)


def run(tasks, ask, sandbox, parallel=1, timeout=60.0, samples=None, progress=print):
    """ask(prompt) -> (content, finish_reason). -> counts."""

    def one(task):
        result = {"task_id": task["task_id"], "passed": False, "error": None, "finish_reason": None}
        try:
            content, result["finish_reason"] = ask(task["prompt"])
        except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
            result["error"] = type(e).__name__ + (f" {e.code}" if isinstance(e, urllib.error.HTTPError) else "")
            return result
        result["completion"] = content
        result["passed"] = sandbox.grade(task, extract_code(content, task["entry_point"]), timeout)
        return result

    counts = {"n": len(tasks), "passed": 0, "errors": 0, "truncated": 0}
    out = open(samples, "w", encoding="utf-8") if samples else None
    try:
        with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
            for done, result in enumerate(pool.map(one, tasks), 1):
                counts["passed"] += result["passed"]
                counts["errors"] += result["error"] is not None
                counts["truncated"] += result["finish_reason"] == "length"
                if out:
                    out.write(json.dumps(result, ensure_ascii=False) + "\n")
                    out.flush()
                mark = result["error"] or ("pass" if result["passed"] else "fail")
                progress(f"{done}/{len(tasks)} {result['task_id']} {mark}  (passed {counts['passed']})")
    finally:
        if out:
            out.close()
    return counts


def record(meta, counts, subset, seed, max_tokens, sandbox_kind, extra):
    return clean(meta | counts | {
        "schema": QUALITY, "version": VERSION, "eval": DATASET["eval"], "eval_version": DATASET["eval_version"],
        "dataset_sha256": DATASET["sha256"], "subset": subset, "seed": seed, "temperature": 0,
        "max_tokens": max_tokens, "sandbox": sandbox_kind, "extra_body": json.dumps(extra) if extra else None,
        "pass_at_1": round(counts["passed"] / counts["n"], 4),
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
    })
