"""Strata: the JSON form of GET /metrics, with the server log as a fallback for the stage."""

from ..fetch import parse_json
from .base import Engine, Rate, Ratio, blank

PHASES = (("thinking", "thinking"), ("answering", "answering"), ("writing a tool call", "tool_call"),
          ("tool call complete", "tool_call"), ("reading", "prefill"))


def phase_stage(phase):
    text = (phase or "").lower()
    return next((stage for prefix, stage in PHASES if text.startswith(prefix)), "generating")


class Strata(Engine):
    kind = "strata"

    def __init__(self, *args, log=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.log = log  # logtail.LogTail or None
        self._read_rate = Rate()
        self._prefill_done = Ratio()
        self._decode_done = Ratio()

    def read(self, now):
        state = blank(self.kind, self.url)
        status, body = self.get("/metrics", accept="application/json")
        data = parse_json(body) if status == 200 else None
        if not isinstance(data, dict) or "live" not in data:
            state["stage"] = "auth" if status in (401, 403) else "down"
            self._from_log(state)
            return state
        live, engine, totals = data.get("live") or {}, data.get("engine") or {}, data.get("totals") or {}
        state["model"] = engine.get("model")
        state["ctx_max"] = engine.get("max_context")
        slots = [self._slot(s, state["ctx_max"]) for s in live.get("slots") or []]
        state["slots"] = slots
        busy = [s for s in slots if s["state"] != "idle"]
        parallel = bool(live.get("parallel"))

        raw = live.get("state")
        if raw == "unloaded":
            stage = "unloaded"
        elif busy and all(s["state"] == "reading" for s in busy):
            stage = "prefill"
        elif raw == "reading" and not busy:
            stage = "prefill"
        elif raw in ("reading", "generating") or busy:
            stage = phase_stage(live.get("phase"))
            if stage == "prefill":  # the newest request reads while other slots write
                stage = "generating"
            if stage == "generating" and self.log:
                stage = self.log.stage() or stage
        else:
            stage = "idle"
        state["stage"] = stage
        if live.get("phase") and ": " in live["phase"] and stage == "tool_call":
            state["tool"] = live["phase"].split(": ", 1)[1]

        state["running"] = live.get("running") if parallel else int(raw in ("reading", "generating"))
        state["waiting"] = (live.get("queued") or 0) + (live.get("waiting") or 0)
        state["prompt_total"] = live.get("prompt_total") or live.get("prompt_tokens")
        state["prompt_read"] = live.get("prompt_read")
        state["generated"] = sum(s["generated"] or 0 for s in busy) if busy else live.get("generated")

        # prefill: the engine's own mean, else the progress of the read, else the finished requests
        read_rate = self._read_rate.update(live.get("prompt_read"), now)
        done_prefill = self._prefill_done.update(
            _minus(totals.get("prompt_tokens"), totals.get("reused")), _seconds(totals.get("prompt_ms")))
        done_decode = self._decode_done.update(totals.get("output_tokens"), _seconds(totals.get("decode_ms")))
        reading = stage == "prefill" or any(s["state"] == "reading" for s in busy)
        state["prefill_tps"] = (live.get("prefill_tok_s_mean") or read_rate) if reading else done_prefill
        # decode: in parallel mode the server total is the sum of the slots
        slot_sum = sum(s["tok_s"] or 0 for s in busy if s["state"] != "reading")
        generating = stage in ("thinking", "answering", "tool_call", "generating")
        state["decode_tps"] = (slot_sum or live.get("tok_s")) if generating else done_decode

        if busy:
            state["ctx_used"] = max(s["ctx_used"] or 0 for s in busy)
        elif raw in ("reading", "generating"):
            state["ctx_used"] = (live.get("prompt_tokens") or 0) + (live.get("generated") or 0)
        elif slots:
            state["ctx_used"] = max(s["ctx_used"] or 0 for s in slots)
        elif data.get("requests"):
            last = data["requests"][0]
            state["ctx_used"] = (last.get("prompt_total") or last.get("prompt_tokens") or 0) + (
                last.get("output_tokens") or 0)
        state["prompt_tokens_total"] = totals.get("prompt_tokens")
        state["generation_tokens_total"] = totals.get("output_tokens")
        return state

    @staticmethod
    def _slot(raw, ctx_max):
        idle = raw.get("state") == "idle"
        used = raw.get("held_tokens") if idle else (raw.get("prompt_tokens") or 0) + (raw.get("generated") or 0)
        return {"id": raw.get("slot"), "state": raw.get("state"), "prompt_tokens": raw.get("prompt_tokens"),
                "generated": raw.get("generated"), "ctx_used": used, "ctx_max": ctx_max, "tok_s": raw.get("tok_s")}

    def _from_log(self, state):
        """Without /metrics (no key, or an old server) a fresh log line still tells what the engine does."""
        event = self.log.latest() if self.log else None
        if event:
            state["stage"] = event["stage"]
            state["generated"] = event.get("generated")
            state["decode_tps"] = event.get("tok_s")
            state["note"] = "ログから取得 (/metrics は読めません)"


def _minus(a, b):
    return None if a is None else a - (b or 0)


def _seconds(ms):
    return None if ms is None else ms / 1000
