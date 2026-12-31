"""Config, history, the collector and the HTTP server."""

import json
import threading
import urllib.error
import urllib.request

import pytest
from conftest import FakeHttp, fixture

from llm_monitor import config, promtext
from llm_monitor.collector import Collector
from llm_monitor.server import host_allowed, make_server
from llm_monitor.store import Store
from llm_monitor.system import parse_gpus


class FakeGpu:
    def read(self):
        return parse_gpus(fixture("nvidia_smi.csv"))


class FakeHost:
    def read(self, now):
        return {"cpu_pct": 50.0, "ram_used": 2**34, "ram_total": 2**36}


@pytest.fixture
def app(tmp_path, all_routes):
    cfg = config.load({"LLM_MONITOR_PORT": "0", "LLM_MONITOR_RECORD_S": "1"})
    store = Store(str(tmp_path / "h.sqlite3"))
    http = FakeHttp(all_routes)
    collector = Collector(cfg, store, fetch=http, gpu=FakeGpu(), host=FakeHost())
    yield cfg, store, collector, http
    store.close()


def test_defaults_are_local():
    cfg = config.load({})
    assert (cfg.bind, cfg.retention_days, cfg.engines, cfg.api_keys) == ("127.0.0.1", 14, (), {})


def test_engine_list_and_key_files(tmp_path):
    key = tmp_path / "k"
    key.write_text("example-key\n")
    cfg = config.load({"LLM_MONITOR_ENGINES": "strata=http://127.0.0.1:8080/,http://127.0.0.1:9000",
                       "LLM_MONITOR_STRATA_API_KEY_FILE": str(key)})
    assert cfg.engines == (("strata", "http://127.0.0.1:8080"), (None, "http://127.0.0.1:9000"))
    assert cfg.api_keys == {"strata": "example-key"}
    with pytest.raises(ValueError):
        config.parse_engines("file:///etc/passwd")


def test_collects_all_engines_and_records(app):
    _, store, collector, http = app
    collector.poll(now=0, wall=1000)
    collector.poll(now=2, wall=1002)
    snap = collector.snapshot()
    assert sorted(e["id"] for e in snap["engines"]) == ["llamacpp@8081", "strata@8080", "vllm@8000"]
    assert snap["litellm"]["models"][0]["model"] == "coder"
    history = store.history("decode_tps", 3600, now=1003)
    assert history["series"]["strata@8080"][0][1] == 54.2
    assert store.history("gpu_power_w", 3600, now=1003)["series"]["gpu0"][0][1] == 69.42
    assert all(key == "" for _, key, _ in http.calls)


def test_key_is_not_sent_while_probing(app):
    cfg, store, _, _ = app
    cfg.api_keys = {"strata": "example-key"}
    http = FakeHttp({})
    Collector(cfg, store, fetch=http, gpu=FakeGpu(), host=FakeHost()).scan()
    assert http.calls and all(key == "" for _, key, _ in http.calls)


def test_key_is_sent_to_a_configured_engine(app):
    cfg, store, _, _ = app
    cfg.engines, cfg.api_keys = (("strata", "http://127.0.0.1:8080"),), {"strata": "example-key"}
    cfg.litellm_url = ""
    http = FakeHttp({})
    collector = Collector(cfg, store, fetch=http, gpu=FakeGpu(), host=FakeHost())
    collector.poll(now=0, wall=1)
    assert http.calls == [("http://127.0.0.1:8080/metrics", "example-key", "application/json")]


def test_a_port_that_changes_engine_is_detected_again(app):
    cfg, store, collector, http = app
    collector.poll(now=0, wall=1)
    base = "http://127.0.0.1:8081"
    swapped = {base + "/metrics": fixture("vllm_metrics.txt"), base + "/v1/models": fixture("vllm_models.json")}
    http.routes = swapped
    collector.poll(now=31, wall=2)  # seen as down
    collector.poll(now=62, wall=3)  # rescanned
    assert "vllm@8081" in [e["id"] for e in collector.snapshot()["engines"]]


def test_no_litellm_hides_the_panel(app, tmp_path):
    cfg, store, _, _ = app
    collector = Collector(cfg, store, fetch=FakeHttp({}), gpu=FakeGpu(), host=FakeHost())
    collector.poll(now=0, wall=1)
    assert collector.snapshot()["litellm"] is None


def test_retention(tmp_path):
    store = Store(str(tmp_path / "r.sqlite3"), retention_days=1)
    store.add(0, [("a", "m", 1.0)])
    store.add(100000, [("a", "m", 3.0), ("a", "n", None)])
    store.prune(now=100000)
    assert store.history("m", 200000, now=100000)["series"]["a"][0][1] == 3.0
    assert store.history("n", 200000, now=100000)["series"] == {}
    assert store._db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    store.close()


def test_host_header_guard():
    cfg = config.load({})
    assert host_allowed("127.0.0.1:8765", cfg) and host_allowed("[::1]:8765", cfg)
    assert not host_allowed("rebind.example:8765", cfg)
    cfg = config.load({"LLM_MONITOR_BIND": "0.0.0.0", "LLM_MONITOR_ALLOWED_HOSTS": "gpu.example"})
    assert host_allowed("GPU.example:8765", cfg) and not host_allowed("0.0.0.0", cfg)


def test_http_endpoints(app):
    cfg, store, collector, _ = app
    collector.poll(now=0, wall=1000)
    server = make_server(cfg, collector, store)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def get(path, host=None):
        req = urllib.request.Request(base + path, headers={"Host": host} if host else {})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=5) as resp:
            return resp.headers, resp.read().decode()

    try:
        headers, page = get("/")
        assert 'lang="ja"' in page and "default-src 'none'" in headers["Content-Security-Policy"]
        assert len(json.loads(get("/api/state")[1])["engines"]) == 3
        assert "series" in json.loads(get("/api/history?metric=decode_tps&range=600")[1])
        metrics = promtext.parse(get("/metrics")[1])
        assert metrics["llmmon_gpu_power_watts"][0][1] == 69.42
        assert metrics["llmmon_gpu_throttle"][0][0]["reason"] == "sw_power_cap"
        assert len(metrics["llmmon_engine_up"]) == 3
        assert ({"model": "coder"}, 143.0) in metrics["llmmon_litellm_requests_total"]
        for path, status in (("/nope", 404), ("/api/history?range=x", 400)):
            with pytest.raises(urllib.error.HTTPError) as error:
                get(path)
            assert error.value.code == status
        with pytest.raises(urllib.error.HTTPError) as error:
            get("/api/state", host="rebind.example")
        assert error.value.code == 403
    finally:
        server.shutdown()
        server.server_close()


def test_page_makes_no_external_requests():
    from llm_monitor.server import INDEX
    page = INDEX.read_text(encoding="utf-8")
    assert "http://" not in page.replace("http://www.w3.org", "") and "https://" not in page
