"""The state every engine adapter reports, and the helpers for honest rates."""

import time

from ..fetch import get

STAGES = ("down", "auth", "unloaded", "loading", "idle", "prefill", "thinking", "answering", "tool_call",
          "generating")


class Rate:
    """Per-second rate of a cumulative counter. A counter that went backwards (restart) starts over."""

    def __init__(self):
        self._last = None

    def update(self, value, now):
        last, self._last = self._last, None if value is None else (value, now)
        if value is None or last is None or now <= last[1] or value < last[0]:
            return None
        return (value - last[0]) / (now - last[1])


class Ratio:
    """Delta of one counter over delta of another, e.g. tokens per second of engine time."""

    def __init__(self):
        self._last = None

    def update(self, top, bottom):
        if top is None or bottom is None:
            self._last = None
            return None
        last, self._last = self._last, (top, bottom)
        if last is None or bottom <= last[1] or top < last[0]:
            return None
        return (top - last[0]) / (bottom - last[1])


class Held:
    """Keeps the last real reading with its age: engines only report speed while they work."""

    def __init__(self, hold_s):
        self.hold_s = hold_s
        self._value = None

    def update(self, value, now):
        if value is not None and value > 0:
            self._value = (value, now)
            return {"value": round(value, 1), "age_s": 0, "live": True}
        if self._value is None or now - self._value[1] > self.hold_s:
            return None
        return {"value": round(self._value[0], 1), "age_s": round(now - self._value[1]), "live": False}

    def clear(self):
        self._value = None


def blank(kind, url):
    return {
        "kind": kind, "url": url, "model": None, "stage": "down",
        "prefill_tps": None, "decode_tps": None,
        "decode_scope": "total",  # "total": the whole server; "per_slot": average of one slot
        "running": None, "waiting": None, "ctx_used": None, "ctx_max": None, "kv_ratio": None,
        "slots": [], "prompt_total": None, "prompt_read": None, "generated": None, "tool": None,
        "prompt_tokens_total": None, "generation_tokens_total": None, "note": None,
    }


class Engine:
    kind = ""

    def __init__(self, url, key="", hold_s=600.0, fetch=get):
        self.url, self.key, self.fetch = url, key, fetch
        self._held = {"prefill_tps": Held(hold_s), "decode_tps": Held(hold_s)}
        self._model = None

    def get(self, path, accept="*/*"):
        return self.fetch(self.url + path, key=self.key, accept=accept)

    def read(self, now):
        """Return a blank() dict filled in; prefill_tps / decode_tps are plain numbers or None."""
        raise NotImplementedError

    def poll(self, now=None):
        now = time.monotonic() if now is None else now
        state = self.read(now)
        if state["stage"] in ("down", "auth") or (state["model"] and self._model and state["model"] != self._model):
            for held in self._held.values():
                held.clear()  # never carry one model's speed over to the next
        self._model = state["model"] or self._model
        for name, held in self._held.items():
            state[name] = held.update(state[name], now)
        return state
