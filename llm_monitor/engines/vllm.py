"""vLLM: cumulative counters and histograms from /metrics, the model and its window from /v1/models."""

from .. import promtext
from ..fetch import parse_json
from .base import Engine, Rate, Ratio, blank


class Vllm(Engine):
    kind = "vllm"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._prompt = Rate()
        self._gen = Rate()
        self._prefill = Ratio()
        self._info = (None, None)

    def read(self, now):
        state = blank(self.kind, self.url)
        status, body = self.get("/metrics")
        metrics = promtext.parse(body) if status == 200 else {}
        if not any(k.startswith("vllm:") for k in metrics):
            state["stage"] = "auth" if status in (401, 403) else "down"
            self._info = (None, None)
            return state
        if self._info[0] is None:
            self._info = self._models()
        labelled = next((labels.get("model_name") for name, rows in metrics.items() if name.startswith("vllm:")
                         for labels, _ in rows if labels.get("model_name")), None)
        state["model"] = labelled or self._info[0]
        if labelled and self._info[0] and labelled != self._info[0]:
            self._info = self._models()
        state["ctx_max"] = self._info[1]
        running = promtext.total(metrics, "vllm:num_requests_running")
        waiting = promtext.total(metrics, "vllm:num_requests_waiting")
        state["running"] = None if running is None else int(running)
        state["waiting"] = None if waiting is None else int(waiting)
        state["kv_ratio"] = promtext.peak(metrics, "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")

        prompt = promtext.total(metrics, "vllm:prompt_tokens_total")
        gen = promtext.total(metrics, "vllm:generation_tokens_total")
        prompt_rate = self._prompt.update(prompt, now)
        gen_rate = self._gen.update(gen, now)
        per_request = self._prefill.update(
            promtext.total(metrics, "vllm:request_prefill_kv_computed_tokens_sum"),
            promtext.total(metrics, "vllm:request_prefill_time_seconds_sum"))
        state["prefill_tps"] = per_request or prompt_rate
        state["decode_tps"] = gen_rate
        state["prompt_tokens_total"], state["generation_tokens_total"] = prompt, gen
        # vLLM has no stage: decoding if tokens came out, else it is still reading prompts
        state["stage"] = "idle" if not running else "generating" if gen_rate else "prefill"
        return state

    def _models(self):
        status, body = self.get("/v1/models")
        data = parse_json(body) if status == 200 else None
        try:
            first = data["data"][0]
            return first.get("id"), first.get("max_model_len")
        except (TypeError, KeyError, IndexError):
            return None, None
