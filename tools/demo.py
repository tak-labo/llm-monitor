"""Run the dashboard against fake engines with fictional numbers: python3 tools/demo.py [--port 8765]

Starts stand-ins for Strata, llama.cpp, vLLM and LiteLLM plus a fake nvidia-smi, seeds an hour of history,
then runs the real monitor against them. Used for screenshots and for trying the page without a GPU.
"""

import argparse
import json
import math
import os
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llm_monitor import config  # noqa: E402
from llm_monitor.collector import Collector  # noqa: E402
from llm_monitor.server import make_server  # noqa: E402
from llm_monitor.store import Store  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"
START = time.time()


def read(name):
    return (FIXTURES / name).read_text(encoding="utf-8")


def strata(path):
    if path != "/metrics":
        return None
    data = json.loads(read("strata_metrics.json"))
    data["live"]["generated"] = 412 + int((time.time() - START) * 54) % 4000
    return json.dumps(data)


def llamacpp(path):
    elapsed = time.time() - START
    if path == "/slots":
        slots = json.loads(read("llamacpp_slots.json"))
        slots[0]["next_token"][0]["n_decoded"] += int(elapsed * 23)
        slots[1]["n_prompt_tokens_processed"] += int(elapsed * 900)
        slots[1]["n_prompt_tokens"] += int(elapsed * 900)
        return json.dumps(slots)
    return {"/metrics": read("llamacpp_metrics.txt"), "/props": read("llamacpp_props.json")}.get(path)


def vllm(path):
    elapsed = time.time() - START
    if path == "/v1/models":
        return read("vllm_models.json")
    if path == "/metrics":
        return (read("vllm_metrics.txt").replace("20000.0", str(20000 + elapsed * 61))
                .replace("100000.0", str(100000 + elapsed * 1900)))
    return None


def litellm(path):
    return {"/health/liveliness": '"ok"', "/metrics/": read("litellm_metrics.txt")}.get(path)


def serve(route, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = route(self.path)
            self.send_response(404 if body is None else 200)
            self.end_headers()
            self.wfile.write((body or "").encode())

        def log_message(self, *args):
            pass

    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError:  # the usual port is taken: any free one
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


def fake_nvidia_smi(folder):
    path = folder / "nvidia-smi"
    path.write_text(f"#!/bin/sh\nif [ \"$1\" = dmon ]; then cat '{FIXTURES}/nvidia_dmon.txt'; "
                    f"else cat '{FIXTURES}/nvidia_smi.csv'; fi\n")
    path.chmod(0o755)
    return str(path)


class FakeHost:
    """Fixed numbers, so a screenshot says nothing about the machine that took it."""

    def read(self, now):
        return {"cpu_pct": 47.0, "load1": 6.2, "cpus": 16, "ram_total": 64 * 2**30, "ram_used": 38 * 2**30,
                "swap_used": 0, "major_faults_s": 0.0, "mem_pressure_pct": 0.0}


def seed(store, ids):
    """One hour of made-up history, with idle gaps so they can be seen."""
    now = int(time.time())
    shapes = {"decode_tps": (52, 6), "prefill_tps": (1700, 180), "ctx_pct": (30, 12), "running": (1.6, 0.8),
              "waiting": (0.7, 0.6)}
    scale = {"strata": 1.0, "llamacpp": 0.6, "vllm": 1.25}
    for ts in range(now - 3600, now, 10):
        wave = math.sin(ts / 190)
        rows = []
        for i, source in enumerate(ids):
            for metric, (base, swing) in shapes.items():
                speed = metric in ("decode_tps", "prefill_tps")
                if speed and math.sin(ts / 420 + i * 2) < -0.6:
                    continue
                rows.append((source, metric, (base + swing * math.sin(ts / 150 + i)) * scale[source.split("@")[0]]))
        rows += [("gpu0", "gpu_util", 70 + 25 * wave), ("gpu0", "gpu_mem_gib", 14.9 + 0.05 * wave),
                 ("gpu0", "gpu_power_w", 58 + 11 * wave), ("gpu0", "gpu_temp_c", 68 + 6 * wave),
                 ("gpu0", "pcie_rx_mbs", 3200 + 2000 * wave), ("host", "cpu_pct", 48 + 14 * wave),
                 ("host", "ram_gib", 38 + 2 * wave)]
        store.add(ts, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="8765")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        urls = {"strata": serve(strata, 8080), "llamacpp": serve(llamacpp, 8081), "vllm": serve(vllm, 8000)}
        cfg = config.load({
            "LLM_MONITOR_PORT": args.port, "LLM_MONITOR_DB": os.path.join(tmp, "demo.sqlite3"),
            "LLM_MONITOR_ENGINES": ",".join(f"{k}={u}" for k, u in urls.items()),
            "LLM_MONITOR_LITELLM_URL": serve(litellm, 4000), "LLM_MONITOR_NVIDIA_SMI": fake_nvidia_smi(Path(tmp)),
            "LLM_MONITOR_RAM_BANDWIDTH_GBS": "42.7", "LLM_MONITOR_BENCH": str(FIXTURES / "bench"),
        })
        store = Store(cfg.db)
        collector = Collector(cfg, store, host=FakeHost())
        collector.scan()
        seed(store, [f"{k}@{u.rsplit(':', 1)[1]}" for k, u in urls.items()])
        collector.start()
        print(f"demo: http://127.0.0.1:{cfg.port}/ (fictional data)")
        try:
            make_server(cfg, collector, store).serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
