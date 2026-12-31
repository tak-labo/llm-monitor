"""LiteLLM proxy: liveness, and per-model requests and errors from its Prometheus callback."""

from . import promtext
from .fetch import get

TOTAL = ("litellm_proxy_total_requests_metric_total", "litellm_proxy_total_requests_metric")
FAILED = ("litellm_proxy_failed_requests_metric_total", "litellm_proxy_failed_requests_metric")


def per_model(metrics):
    """Counts since LiteLLM started."""
    out = {}

    def row(labels):
        name = labels.get("requested_model") or labels.get("model") or "?"
        return out.setdefault(name, {"model": name, "requests": 0, "errors": 0, "error_types": {}})

    for name in TOTAL[:1] if TOTAL[0] in metrics else TOTAL[1:]:
        for labels, value in metrics.get(name, []):
            row(labels)["requests"] += int(value)
    for name in FAILED[:1] if FAILED[0] in metrics else FAILED[1:]:
        for labels, value in metrics.get(name, []):
            item = row(labels)
            item["errors"] += int(value)
            kind = labels.get("exception_class") or labels.get("exception_status") or "error"
            item["error_types"][kind] = item["error_types"].get(kind, 0) + int(value)
    return sorted(out.values(), key=lambda r: -r["requests"])


def read(url, key="", fetch=get):
    """None when nothing answers at url (the panel is then hidden)."""
    status, _ = fetch(url + "/health/liveliness", key="", accept="*/*")
    if status != 200:
        return None
    # /metrics redirects to /metrics/ and redirects are not followed
    status, body = fetch(url + "/metrics/", key=key, accept="text/plain")
    if status != 200:
        note = ("/metrics の認証に失敗しました (LLM_MONITOR_LITELLM_KEY)" if status in (401, 403)
                else "/metrics がありません (litellm_settings.callbacks に prometheus を追加してください)")
        return {"url": url, "models": [], "note": note}
    return {"url": url, "models": per_model(promtext.parse(body)), "note": None}
