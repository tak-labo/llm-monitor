"""llama.cpp llama-server: /metrics (needs --metrics), /props and /slots.

The /metrics speed gauges are averaged per slot and their window restarts on every scrape (by anyone), so
speed comes from the live per-slot counters in /slots; the counters are the fallback.
"""

from .. import promtext
from ..fetch import parse_json
from .base import Engine, Rate, Ratio, blank


class LlamaCpp(Engine):
    kind = "llamacpp"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._slot_rates = {}  # slot id -> (task id, prefill Rate, decode Rate)
        self._prefill_done = Ratio()
        self._decode_done = Ratio()

    def read(self, now):
        state = blank(self.kind, self.url)
        m_status, m_body = self.get("/metrics")
        p_status, p_body = self.get("/props")
        props = parse_json(p_body) if p_status == 200 else None
        metrics = promtext.parse(m_body) if m_status == 200 else {}
        if not any(k.startswith("llamacpp:") for k in metrics):
            metrics = {}  # something else listens here now
        if props is None and not metrics:
            state["stage"] = ("auth" if {m_status, p_status} & {401, 403}
                              else "loading" if 503 in (m_status, p_status) else "down")
            return state
        props = props or {}
        name = props.get("model_alias") or (props.get("model_path") or "").rsplit("/", 1)[-1]
        state["model"] = name or None
        state["ctx_max"] = (props.get("default_generation_settings") or {}).get("n_ctx")

        s_status, s_body = self.get("/slots")
        raw_slots = parse_json(s_body) if s_status == 200 else None
        slots, prefill, decode = self._slots(raw_slots or [], state["ctx_max"], now)
        state["slots"] = slots
        busy = [s for s in slots if s["state"] != "idle"]

        running = promtext.total(metrics, "llamacpp:requests_processing")
        state["running"] = len(busy) if running is None else int(running)
        deferred = promtext.total(metrics, "llamacpp:requests_deferred")
        state["waiting"] = None if deferred is None else int(deferred)
        if busy:
            state["stage"] = "prefill" if all(s["state"] == "reading" for s in busy) else "generating"
            state["ctx_used"] = max(s["ctx_used"] or 0 for s in busy)
            state["generated"] = sum(s["generated"] or 0 for s in busy)
        else:
            state["stage"] = "generating" if state["running"] else "idle"
            state["ctx_used"] = max((s["ctx_used"] or 0 for s in slots), default=None)
        state["kv_ratio"] = promtext.peak(metrics, "llamacpp:kv_cache_usage_ratio")  # older builds only

        done_prefill = self._prefill_done.update(promtext.total(metrics, "llamacpp:prompt_tokens_total"),
                                                 promtext.total(metrics, "llamacpp:prompt_seconds_total"))
        done_decode = self._decode_done.update(promtext.total(metrics, "llamacpp:tokens_predicted_total"),
                                               promtext.total(metrics, "llamacpp:tokens_predicted_seconds_total"))
        if raw_slots:
            state["prefill_tps"] = prefill or done_prefill
            state["decode_tps"] = decode or (None if busy else done_decode)
            if not decode and not busy:
                state["decode_scope"] = "per_slot"  # finished-request counters add up slot-seconds
        else:
            state["decode_scope"] = "per_slot"
            state["prefill_tps"] = done_prefill or promtext.total(metrics, "llamacpp:prompt_tokens_seconds")
            state["decode_tps"] = done_decode or promtext.total(metrics, "llamacpp:predicted_tokens_seconds")
        state["prompt_tokens_total"] = promtext.total(metrics, "llamacpp:prompt_tokens_total")
        state["generation_tokens_total"] = promtext.total(metrics, "llamacpp:tokens_predicted_total")
        if not metrics:
            state["note"] = "/metrics がありません (llama-server に --metrics を付けてください)"
        return state

    def _slots(self, raw, default_ctx, now):
        slots, prefill, decode, seen = [], 0.0, 0.0, set()
        for item in raw:
            sid = item.get("id")
            seen.add(sid)
            nxt = item.get("next_token") or {}
            nxt = nxt[0] if isinstance(nxt, list) and nxt else nxt if isinstance(nxt, dict) else {}
            decoded = nxt.get("n_decoded") or 0
            processed = item.get("n_prompt_tokens_processed")
            task, p_rate, d_rate = self._slot_rates.get(sid, (None, Rate(), Rate()))
            if task != item.get("id_task"):
                task, p_rate, d_rate = item.get("id_task"), Rate(), Rate()
            self._slot_rates[sid] = (task, p_rate, d_rate)
            busy = bool(item.get("is_processing"))
            p = p_rate.update(processed if busy else None, now)
            d = d_rate.update(decoded if busy and decoded else None, now)
            prefill += p or 0
            decode += d or 0
            prompt = item.get("n_prompt_tokens")
            slots.append({
                "id": sid, "state": "idle" if not busy else "generating" if decoded else "reading",
                "prompt_tokens": prompt, "generated": decoded if busy else None,
                "ctx_used": None if prompt is None else prompt + (decoded if busy else 0),
                "ctx_max": item.get("n_ctx") or default_ctx, "tok_s": None if d is None else round(d, 1),
            })
        for sid in set(self._slot_rates) - seen:
            del self._slot_rates[sid]
        return slots, prefill or None, decode or None
