"""Poll everything on a timer, keep the latest snapshot, and record averages into the store."""

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

from . import engines, litellm
from .config import DEFAULT_CANDIDATES
from .fetch import get
from .logtail import LogTail
from .system import Gpu, Host

log = logging.getLogger(__name__)
RESCAN_S = 30.0


def engine_id(kind, url):
    netloc = urlsplit(url).netloc
    host, _, port = netloc.rpartition(":")
    local = host in ("127.0.0.1", "localhost", "[::1]")
    return f"{kind}@{port if local and port else netloc}"


class Collector:
    def __init__(self, cfg, store, fetch=get, gpu=None, host=None):
        self.cfg, self.store, self.fetch = cfg, store, fetch
        self.gpu = gpu or Gpu(cfg.nvidia_smi)
        self.host = host or Host()
        self.log = LogTail(cfg.strata_log) if cfg.strata_log else None
        self.engines = {}  # url -> adapter
        self._pool = ThreadPoolExecutor(max_workers=8)
        self._lock = threading.Lock()
        self._snapshot = {"ts": None, "engines": [], "gpus": [], "host": {}, "litellm": None}
        self._next_scan = 0.0
        self._acc = {}  # (source, metric) -> [sum, count]
        self._next_record = None
        self._next_prune = 0.0
        self._stop = threading.Event()

    def _add_engine(self, kind, url):
        extra = {"log": self.log} if kind == "strata" else {}
        self.engines[url] = engines.ADAPTERS[kind](url, key=self.cfg.api_keys.get(kind, ""),
                                                   hold_s=self.cfg.hold_s, fetch=self.fetch, **extra)

    def scan(self):
        """Find engines. A key is only ever sent to a URL the user configured."""
        targets = self.cfg.engines or tuple((None, u) for u in DEFAULT_CANDIDATES)
        down = {e["url"] for e in self.snapshot()["engines"] if e["stage"] == "down"}
        for kind, url in targets:
            # an auto-detected port that went quiet may come back as another engine
            if url in self.engines and (kind or url not in down):
                continue
            if kind is None:
                key = ""
                if self.cfg.engines:  # configured without a kind: one key shared by all kinds, if any
                    keys = set(self.cfg.api_keys.values())
                    key = keys.pop() if len(keys) == 1 else ""
                kind = engines.detect(url, key, self.fetch)
            if kind and (url not in self.engines or self.engines[url].kind != kind):
                self._add_engine(kind, url)

    def poll(self, now=None, wall=None):
        now = time.monotonic() if now is None else now
        wall = time.time() if wall is None else wall
        if now >= self._next_scan:
            self.scan()
            self._next_scan = now + RESCAN_S
        jobs = {url: self._pool.submit(e.poll, now) for url, e in self.engines.items()}
        gpu_job = self._pool.submit(self.gpu.read)
        lite_job = (self._pool.submit(litellm.read, self.cfg.litellm_url, self.cfg.litellm_key, self.fetch)
                    if self.cfg.litellm_url else None)
        states = []
        for url, job in jobs.items():
            try:
                state = job.result()
            except Exception:  # one odd answer must not stop the other panels
                log.exception("polling %s failed", url)
                continue
            state["id"] = engine_id(state["kind"], url)
            states.append(state)
        snapshot = {"ts": wall, "engines": states, "gpus": gpu_job.result(), "host": self.host.read(now),
                    "litellm": lite_job.result() if lite_job else None,
                    "ram_bandwidth_gbs": self.cfg.ram_bandwidth_gbs}
        with self._lock:
            self._snapshot = snapshot
        self.record(snapshot, now)

    def snapshot(self):
        with self._lock:
            return self._snapshot

    def record(self, snap, now):
        for source, metric, value in samples(snap):
            if value is not None:
                acc = self._acc.setdefault((source, metric), [0.0, 0])
                acc[0] += value
                acc[1] += 1
        if self._next_record is None:
            self._next_record = now + self.cfg.record_s
        if now >= self._next_record:
            self.store.add(snap["ts"], [(s, m, a[0] / a[1]) for (s, m), a in self._acc.items()])
            self._acc = {}
            self._next_record = now + self.cfg.record_s
        if now >= self._next_prune:
            self.store.prune(snap["ts"])
            self._next_prune = now + 3600

    def start(self):
        if self.log:
            self.log.start()
        threading.Thread(target=self._loop, name="collector", daemon=True).start()

    def stop(self):
        self._stop.set()

    def _loop(self):
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                self.poll()
            except Exception:
                log.exception("poll failed")
            self._stop.wait(max(0.1, self.cfg.poll_s - (time.monotonic() - started)))


def _live(rate):
    return rate["value"] if rate and rate["live"] else None


def samples(snap):
    """The numbers that go into history. Held values are not recorded again: a gap means no work."""
    for e in snap["engines"]:
        src = e["id"]
        up = e["stage"] not in ("down", "auth")
        yield src, "prefill_tps", _live(e["prefill_tps"])
        yield src, "decode_tps", _live(e["decode_tps"])
        yield src, "running", e["running"] if up else None
        yield src, "waiting", e["waiting"] if up else None
        yield src, "ctx_pct", ctx_pct(e) if up else None
    for g in snap["gpus"]:
        src = f"gpu{g['index']}"
        yield src, "gpu_util", g["util"]
        yield src, "gpu_mem_gib", None if g["mem_used_mib"] is None else g["mem_used_mib"] / 1024
        yield src, "gpu_power_w", g["power_w"]
        yield src, "gpu_temp_c", g["temp_c"]
        yield src, "pcie_rx_mbs", g.get("pcie_rx_mbs")
    host = snap["host"]
    yield "host", "cpu_pct", host.get("cpu_pct")
    yield "host", "ram_gib", None if host.get("ram_used") is None else host["ram_used"] / 2**30
    for m in (snap["litellm"] or {}).get("models", []):
        yield m["model"], "litellm_requests", m["requests"]
        yield m["model"], "litellm_errors", m["errors"]


def ctx_pct(e):
    if e["kv_ratio"] is not None:
        return 100 * e["kv_ratio"]
    if e["ctx_used"] is not None and e["ctx_max"]:
        return 100 * e["ctx_used"] / e["ctx_max"]
    return None
