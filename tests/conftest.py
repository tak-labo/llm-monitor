import json
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def fixture(name):
    return (FIXTURES / name).read_text(encoding="utf-8")


class FakeHttp:
    """Stands in for fetch.get: routes[url] is a body (200) or a status number."""

    def __init__(self, routes):
        self.routes, self.calls = dict(routes), []

    def __call__(self, url, key="", accept="*/*", timeout=3.0):
        self.calls.append((url, key, accept))
        value = self.routes.get(url, 0)
        return (value, "") if isinstance(value, int) else (200, value)


def strata_routes(base="http://127.0.0.1:8080", name="strata_metrics.json"):
    return {base + "/metrics": fixture(name)}


def llamacpp_routes(base="http://127.0.0.1:8081"):
    return {base + "/metrics": fixture("llamacpp_metrics.txt"), base + "/props": fixture("llamacpp_props.json"),
            base + "/slots": fixture("llamacpp_slots.json")}


def vllm_routes(base="http://127.0.0.1:8000"):
    return {base + "/metrics": fixture("vllm_metrics.txt"), base + "/v1/models": fixture("vllm_models.json")}


def litellm_routes(base="http://127.0.0.1:4000"):
    return {base + "/health/liveliness": '"I\'m alive!"', base + "/metrics/": fixture("litellm_metrics.txt")}


def edit_json(body, **paths):
    """Return body with dotted paths replaced, e.g. edit_json(b, **{"live.state": "idle"})."""
    data = json.loads(body)
    for path, value in paths.items():
        *head, last = path.split(".")
        node = data
        for part in head:
            node = node[int(part) if isinstance(node, list) else part]
        node[int(last) if isinstance(node, list) else last] = value
    return json.dumps(data)


@pytest.fixture
def all_routes():
    return strata_routes() | llamacpp_routes() | vllm_routes() | litellm_routes()
