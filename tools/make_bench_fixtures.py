"""Write the fictional benchmark results used by the tests and screenshots."""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "bench"
# model, quant, engine, version, single decode tok/s, prefill, VRAM MiB, pass@1, batching gain per extra request
RUNS = [
    ("demo-9b", "Q4", "llama.cpp", "b0000", 40, 1800, 10200, 0.71, 0.75),
    ("demo-9b", "AWQ", "vLLM", "0.0.0", 24, 2100, 14800, 0.69, 0.92),
    ("demo-20b", "Q4", "llama.cpp", "b0000", 68, 2100, 15200, 0.80, 0.45),
    ("demo-moe-35b", "Q4", "llama.cpp", "b0000", 37, 1400, 15600, 0.88, 0.45),
    ("demo-moe-35b", "native", "Strata", "0.0.0", 60, 1700, 15100, 0.87, 0.12),
]


def speed(model, quant, engine, version, decode, prefill, vram, gain, prompt, conc, config, boost=1.0):
    per_request = decode * boost * (1 - 0.000002 * prompt) / (1 + (conc - 1) * (1 - gain))
    prefill = prefill * boost * min(1.0, 0.7 + prompt / 20000)
    ttft = prompt * conc / prefill / 2 + prompt / prefill / 2
    wall = ttft + 256 / per_request
    return {
        "schema": "llm-monitor/speed", "version": 1, "model": model, "quant": quant, "file": f"{model}-{quant}",
        "engine": engine, "engine_version": version, "config": config, "experiment": config == "ub4096",
        "hardware": "demo-gpu-16g", "context_window": 131072, "prompt_target": prompt, "prompt_tokens": prompt + 30,
        "output_tokens": 256, "concurrency": conc, "ok": conc, "errors": 0, "prefill_tps": round(prefill, 1),
        "decode_tps": round(per_request, 1), "total_decode_tps": round(per_request * conc, 1),
        "total_tps": round(256 * conc / wall, 1), "ttft_s": round(ttft, 2), "vram_mib": vram,
        "power_w": round(56 + 3 * gain + conc, 1), "temp_c": 70 + conc, "timestamp": "2026-01-01",
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, quality = [], []
    for model, quant, engine, version, decode, prefill, vram, passed, gain in RUNS:
        args = (model, quant, engine, version, decode, prefill, vram, gain)
        for prompt in (512, 4096, 16384):
            rows += [speed(*args, prompt, conc, "default") for conc in (1, 4, 8)]
        rows.append(speed(*args, 65536, 1, "default"))
        quality.append({
            "schema": "llm-monitor/quality", "version": 1, "model": model, "quant": quant, "engine": engine,
            "engine_version": version, "config": "default", "hardware": "demo-gpu-16g", "eval": "HumanEval+",
            "eval_version": "v0.1.10", "n": 164, "passed": round(164 * passed), "pass_at_1": round(passed, 4),
            "errors": 0, "seed": 0, "temperature": 0, "max_tokens": 4096, "timestamp": "2026-01-01",
        })
    moe = RUNS[3]
    for conc in (1, 8):
        rows.append(speed(*moe[:7], moe[8], 4096, conc, "ub4096", boost=1.4))
    for name, records in (("speed.jsonl", rows), ("quality.jsonl", quality)):
        (OUT / name).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


if __name__ == "__main__":
    main()
