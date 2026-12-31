"""Settings, read from LLM_MONITOR_* environment variables."""

import os
from dataclasses import dataclass, field

KINDS = ("strata", "llamacpp", "vllm")
DEFAULT_CANDIDATES = tuple(f"http://127.0.0.1:{p}" for p in (8080, 8081, 8000, 8001))


@dataclass
class Config:
    bind: str = "127.0.0.1"
    port: int = 8765
    allowed_hosts: tuple = ()
    engines: tuple = ()  # ((kind or None, url), ...); empty = probe DEFAULT_CANDIDATES
    api_keys: dict = field(default_factory=dict)  # kind -> key
    strata_log: str = ""  # journal:UNIT | docker:NAME | file:PATH
    litellm_url: str = "http://127.0.0.1:4000"
    litellm_key: str = ""
    nvidia_smi: str = "nvidia-smi"
    db: str = "llm-monitor.sqlite3"
    retention_days: float = 14.0
    poll_s: float = 2.0
    record_s: float = 10.0
    hold_s: float = 600.0
    bench: str = "bench-results"  # .jsonl file or directory shown at /bench
    ram_bandwidth_gbs: float | None = None  # theoretical peak, shown as a reference only


def parse_engines(text):
    """'strata=http://127.0.0.1:8080,http://127.0.0.1:8000' -> ((kind, url), ...)."""
    out = []
    for item in filter(None, (x.strip() for x in text.split(","))):
        if item == "auto":
            continue
        head, sep, tail = item.partition("=")
        kind, url = (head, tail) if sep and head in KINDS else (None, item)
        if not url.startswith(("http://", "https://")):
            raise ValueError(f"engine URL must start with http:// or https://: {item!r}")
        out.append((kind, url.rstrip("/")))
    return tuple(out)


def _secret(env, name):
    """NAME, or the contents of the file named by NAME_FILE (systemd credentials, Docker secrets)."""
    path = env.get(name + "_FILE")
    if path:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    return env.get(name, "")


def load(env=None):
    env = os.environ if env is None else env

    def get(name, default=""):
        return env.get("LLM_MONITOR_" + name, default)

    d = Config()
    shared = _secret(env, "LLM_MONITOR_API_KEY")
    keys = {k: _secret(env, f"LLM_MONITOR_{k.upper()}_API_KEY") or shared for k in KINDS}
    ram = get("RAM_BANDWIDTH_GBS")
    return Config(
        bind=get("BIND", d.bind),
        port=int(get("PORT", d.port)),
        allowed_hosts=tuple(h.strip().lower() for h in get("ALLOWED_HOSTS").split(",") if h.strip()),
        engines=parse_engines(get("ENGINES", "auto")),
        api_keys={k: v for k, v in keys.items() if v},
        strata_log=get("STRATA_LOG"),
        litellm_url=get("LITELLM_URL", d.litellm_url).rstrip("/"),
        litellm_key=_secret(env, "LLM_MONITOR_LITELLM_KEY"),
        nvidia_smi=get("NVIDIA_SMI", d.nvidia_smi),
        db=get("DB", d.db),
        retention_days=float(get("RETENTION_DAYS", d.retention_days)),
        poll_s=max(0.5, float(get("POLL_S", d.poll_s))),
        record_s=max(1.0, float(get("RECORD_S", d.record_s))),
        hold_s=float(get("HOLD_S", d.hold_s)),
        bench=get("BENCH", d.bench),
        ram_bandwidth_gbs=float(ram) if ram else None,
    )
