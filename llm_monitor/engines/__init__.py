"""Engine adapters and auto-detection."""

from .. import promtext
from ..fetch import get, parse_json
from .llamacpp import LlamaCpp
from .strata import Strata
from .vllm import Vllm

ADAPTERS = {c.kind: c for c in (Strata, LlamaCpp, Vllm)}


def detect(url, key="", fetch=get):
    """Which engine listens at url? Returns its kind or None.

    Strata is asked for JSON first: in Prometheus form it answers with vLLM's and llama.cpp's metric names.
    """
    status, body = fetch(url + "/metrics", key=key, accept="application/json")
    data = parse_json(body) if status == 200 else None
    if isinstance(data, dict) and "live" in data and "engine" in data:
        return "strata"
    if status == 200:
        names = promtext.parse(body)
        for prefix, kind in (("llamacpp:", "llamacpp"), ("vllm:", "vllm")):
            if any(n.startswith(prefix) for n in names):
                return kind
    status, body = fetch(url + "/props", key=key, accept="application/json")
    data = parse_json(body) if status == 200 else None
    if isinstance(data, dict) and "default_generation_settings" in data:
        return "llamacpp"
    return None
