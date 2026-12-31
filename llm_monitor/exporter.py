"""This monitor's own /metrics, for VictoriaMetrics or Prometheus. Only live readings, never held ones."""

from . import promtext
from .collector import ctx_pct
from .engines.base import STAGES


def _scale(value, factor):
    return None if value is None else value * factor


def render(snap):
    engine = {name: [] for name in ("up", "stage", "prefill", "decode", "running", "waiting", "ctx", "ctx_max")}
    for e in snap["engines"]:
        base = {"engine": e["id"], "kind": e["kind"]}
        if e["model"]:
            base["model"] = e["model"]
        ident = {"engine": e["id"]}
        engine["up"].append((ident | {"kind": e["kind"]}, int(e["stage"] not in ("down", "auth"))))
        engine["stage"] += [(ident | {"stage": s}, int(e["stage"] == s)) for s in STAGES]
        for name, key in (("prefill", "prefill_tps"), ("decode", "decode_tps")):
            rate = e[key]
            if rate and rate["live"]:
                extra = {"scope": e["decode_scope"]} if name == "decode" else {}
                engine[name].append((base | extra, rate["value"]))
        engine["running"].append((ident, e["running"]))
        engine["waiting"].append((ident, e["waiting"]))
        pct = ctx_pct(e)
        engine["ctx"].append((ident, None if pct is None else pct / 100))
        engine["ctx_max"].append((ident, e["ctx_max"]))

    families = [
        ("llmmon_engine_up", "gauge", "1 if the engine answers", engine["up"]),
        ("llmmon_engine_stage", "gauge", "1 for the current stage", engine["stage"]),
        ("llmmon_engine_prefill_tokens_per_second", "gauge", "Prompt processing speed", engine["prefill"]),
        ("llmmon_engine_decode_tokens_per_second", "gauge", "Generation speed; see the scope label",
         engine["decode"]),
        ("llmmon_engine_requests_running", "gauge", "Requests being processed", engine["running"]),
        ("llmmon_engine_requests_waiting", "gauge", "Requests queued", engine["waiting"]),
        ("llmmon_engine_context_usage_ratio", "gauge", "Context or KV cache fill, 0-1", engine["ctx"]),
        ("llmmon_engine_context_max_tokens", "gauge", "Context window", engine["ctx_max"]),
    ]
    gpus = [({"gpu": str(g["index"])}, g) for g in snap["gpus"]]
    for name, help_text, key, factor in (
            ("llmmon_gpu_utilization_ratio", "GPU busy, 0-1", "util", 0.01),
            ("llmmon_gpu_memory_used_bytes", "GPU memory in use", "mem_used_mib", 2**20),
            ("llmmon_gpu_memory_total_bytes", "GPU memory", "mem_total_mib", 2**20),
            ("llmmon_gpu_power_watts", "Power draw", "power_w", 1),
            ("llmmon_gpu_power_limit_watts", "Power limit", "power_limit_w", 1),
            ("llmmon_gpu_temperature_celsius", "Temperature", "temp_c", 1),
            ("llmmon_gpu_sm_clock_hertz", "SM clock", "clock_sm_mhz", 1e6),
            ("llmmon_gpu_pcie_generation", "Current PCIe generation", "pcie_gen", 1),
            ("llmmon_gpu_pcie_width", "Current PCIe lanes", "pcie_width", 1),
            ("llmmon_gpu_pcie_rx_bytes_per_second", "PCIe receive", "pcie_rx_mbs", 1e6),
            ("llmmon_gpu_pcie_tx_bytes_per_second", "PCIe transmit", "pcie_tx_mbs", 1e6)):
        families.append((name, "gauge", help_text, [(lab, _scale(g.get(key), factor)) for lab, g in gpus]))
    families.append(("llmmon_gpu_throttle", "gauge", "1 while the reason limits the clocks",
                     [(lab | {"reason": r}, 1) for lab, g in gpus for r in g["throttle"] or []]))
    host = snap["host"]
    for name, help_text, value in (
            ("llmmon_host_cpu_usage_ratio", "CPU busy, 0-1", _scale(host.get("cpu_pct"), 0.01)),
            ("llmmon_host_memory_used_bytes", "RAM in use", host.get("ram_used")),
            ("llmmon_host_memory_total_bytes", "RAM", host.get("ram_total")),
            ("llmmon_host_swap_used_bytes", "Swap in use", host.get("swap_used")),
            ("llmmon_host_major_page_faults_per_second", "Major page faults", host.get("major_faults_s"))):
        families.append((name, "gauge", help_text, [({}, value)]))
    models = (snap["litellm"] or {}).get("models", [])
    for name, key in (("llmmon_litellm_requests_total", "requests"), ("llmmon_litellm_errors_total", "errors")):
        families.append((name, "counter", f"LiteLLM {key} since it started",
                         [({"model": m["model"]}, m[key]) for m in models]))
    return promtext.render(families)
