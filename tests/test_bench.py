import gzip
import hashlib
import json
import os
import shutil
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from conftest import FIXTURES

from llm_monitor import config
from llm_monitor.bench import cli, evalrun, grader, render, sandbox, schema
from llm_monitor.server import make_server

BENCH = FIXTURES / "bench"
LEGACY = FIXTURES / "bench_legacy.jsonl"
MANIFEST = FIXTURES.parent.parent / "examples" / "bench-manifest.json"
TASK = {"task_id": "T/0", "entry_point": "double", "atol": 0,
        "prompt": 'def helper(x):\n    return x\n\ndef double(x):\n    """Twice x."""\n',
        "canonical_solution": "    return 2 * helper(x)\n", "base_input": [[1], [2]], "plus_input": [[-3], [0.5]]}


def test_fixtures_are_valid():
    records, problems = schema.load([BENCH])
    assert problems == [] and len(records) == 57


def test_legacy_import_uses_the_manifest_and_drops_error_texts():
    manifest = json.loads(MANIFEST.read_text())
    records, problems = schema.load([LEGACY], manifest)
    assert problems == []
    first, second = records[0], records[1]
    assert (first["model"], first["engine"], first["config"]) == ("demo-20b", "llama.cpp", "default")
    assert (first["prefill_tps"], first["decode_tps"], first["total_tps"]) == (2000.0, 60.0, 48.0)
    assert (first["vram_mib"], first["power_w"], first["temp_c"], first["concurrency"]) == (15000.0, 65.0, 70.0, 1)
    assert second["errors"] == 1 and "internal.example" not in json.dumps(records)
    assert records[2]["experiment"] is True
    assert records[3]["model"] == "llama-unknown"
    assert schema.unmatched_labels([LEGACY], manifest) == ["llama-unknown"]


@pytest.mark.parametrize("change", [{"version": 2}, {"schema": "other"}, {"model": ""}, {"concurrency": "4"},
                                    {"ttft_s": float("nan")}])
def test_bad_records_are_rejected(change):
    record = {"schema": schema.SPEED, "version": 1, "model": "m", "engine": "e", "concurrency": 1} | change
    with pytest.raises(ValueError):
        schema.clean(record)


def test_bad_lines_are_skipped(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text('nonsense\n[1]\n{"schema": "llm-monitor/speed", "version": 1, "model": "m", "engine": "e",'
                    ' "concurrency": 1, "secret_url": "x"}\n')
    records, problems = schema.load([path])
    assert len(records) == 1 and len(problems) == 2 and "secret_url" not in records[0]


def test_static_page_is_self_contained_and_escaped(tmp_path):
    html = render.page({"records": [{"model": "</script><b>"}]})
    assert "</script><b>" not in html and "\\u003c/script>" in html
    assert "default-src 'none'" in html and "connect-src" not in html
    assert "https://" not in html and "http://" not in html.replace("http://www.w3.org/2000/svg", "")
    assert render.SLOT not in html


def test_cli_import_then_render(tmp_path):
    speed, page = tmp_path / "speed.jsonl", tmp_path / "out.html"
    assert cli.main(["import", str(LEGACY), "--manifest", str(MANIFEST), "-o", str(speed)]) == 0
    assert cli.main(["render", str(speed), str(BENCH / "quality.jsonl"), "-o", str(page)]) == 0
    assert "llm-monitor/quality" in page.read_text()
    assert cli.main(["render", str(tmp_path / "missing.jsonl"), "-o", str(page)]) == 2


def test_live_page(tmp_path):
    cfg = config.load({"LLM_MONITOR_PORT": "0", "LLM_MONITOR_BENCH": str(BENCH)})
    server = make_server(cfg, None, None)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        assert 'type="application/json" id="data">null<' in opener.open(base + "/bench").read().decode()
        assert len(json.load(opener.open(base + "/api/bench"))["records"]) == 57
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("candidate,passed", [
    ("def double(x):\n    return x * 2\n", True),
    ("def double(x):\n    return helper(x) + x\n", True),  # helpers from the prompt stay available
    ("    return x * 2\n", True),  # only the body
    ("def double(x):\n    return x * x\n", False),
    ("def other(x):\n    return 2 * x\n", False),  # the stub was not replaced
])
def test_grader(candidate, passed):  # trusted snippets, so no sandbox here
    assert grader.grade(TASK, candidate) is passed


def test_grader_float_tolerance():
    assert grader.matches(0.1 + 0.2, 0.3, 0)
    assert grader.matches([1.0000001], [1.0], 1e-4)
    assert not grader.matches([1.0, 2.0], [1.0], 1e-4)
    assert not grader.matches(1.1, 1.0, 0)


def test_extract_code():
    text = "<think>```python\ndef f(): return 0\n```</think>Here:\n```python\ndef f():\n    return 1\n```\n"
    assert evalrun.extract_code(text, "f").strip() == "def f():\n    return 1"
    assert evalrun.extract_code("x\n</think>\ndef f(): pass", "f").strip() == "def f(): pass"
    two = "```python\ndef f():\n    return 1\n```\nTest:\n```python\nprint(f())\n```"
    assert "return 1" in evalrun.extract_code(two, "f")


def test_dataset_must_match_the_pin(tmp_path):
    path = tmp_path / "d.jsonl.gz"
    path.write_bytes(gzip.compress(json.dumps(TASK).encode()))
    with pytest.raises(ValueError):
        evalrun.load_dataset(path)
    assert evalrun.load_dataset(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest()) == [TASK]


def test_subset_is_fixed_by_the_seed():
    tasks = list(range(100))
    assert evalrun.select(tasks, 10, 0) == evalrun.select(tasks, 10, 0)
    assert evalrun.select(tasks, 10, 0)[1] == "random-10-seed0"
    assert evalrun.select(tasks, 0, 0) == (tasks, "all")


def test_no_sandbox_means_no_run(monkeypatch):
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: None)
    with pytest.raises(sandbox.SandboxError):
        sandbox.pick()


def fake_endpoint(seen):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers.get("Authorization"), body))
            reply = {"choices": [{"message": {"content": "```python\ndef double(x):\n    return 2 * x\n```"},
                                  "finish_reason": "stop"}]}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_eval_run_and_record(tmp_path, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    seen, server = [], None

    class Box:
        def grade(self, task, candidate, timeout):
            return grader.grade(task, candidate)

    try:
        server = fake_endpoint(seen)
        url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        counts = evalrun.run([TASK], lambda p: evalrun.complete(url, "m", "k", p, 0, 100, {"top_k": 1}), Box(),
                             samples=tmp_path / "s.jsonl", progress=lambda line: None)
    finally:
        server.shutdown()
        server.server_close()
    assert counts == {"n": 1, "passed": 1, "errors": 0, "truncated": 0}
    path, auth, body = seen[0]
    assert (path, auth, body["temperature"], body["seed"], body["top_k"]) == (
        "/v1/chat/completions", "Bearer k", 0, 0, 1)
    record = evalrun.record({"model": "m", "engine": "e"}, counts, "all", 0, 100, "docker", {"top_k": 1})
    assert record["pass_at_1"] == 1.0 and record["eval"] == "HumanEval+"
    assert "completion" in (tmp_path / "s.jsonl").read_text()


def test_failed_requests_are_counted_as_errors():
    def ask(prompt):
        raise OSError("down")

    counts = evalrun.run([TASK], ask, None, progress=lambda line: None)
    assert (counts["passed"], counts["errors"]) == (0, 1)


# The real sandbox. CI sets LLM_MONITOR_TEST_SANDBOX so that a missing sandbox fails instead of skipping.
REQUIRED = os.environ.get("LLM_MONITOR_TEST_SANDBOX")


@pytest.fixture(scope="module")
def box():
    if not REQUIRED and not shutil.which("bwrap"):
        pytest.skip("no bwrap here")
    try:
        return sandbox.pick(REQUIRED or "bwrap")
    except sandbox.SandboxError as e:
        if REQUIRED:
            raise
        pytest.skip(str(e))


def test_sandbox_grades(box):
    assert box.grade(TASK, "def double(x):\n    return 2 * x\n")
    assert not box.grade(TASK, "def double(x):\n    raise SystemExit(0)\n")


@pytest.mark.parametrize("attack", [
    "import socket\nsocket.create_connection(('192.0.2.1', 9), 1)",
    f"open({str(FIXTURES / 'bench_legacy.jsonl')!r}).read()",
    "open('/usr/escape', 'w')",
    "bytearray(4 << 30)",
])
def test_sandbox_blocks(box, attack):
    assert not box.grade(TASK, attack + "\ndef double(x):\n    return 2 * x\n")


def test_sandbox_timeout(box):
    assert not box.grade(TASK, "import time\ntime.sleep(60)\n", timeout=2)
