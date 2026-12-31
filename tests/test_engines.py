import pytest
from conftest import FakeHttp, edit_json, fixture, llamacpp_routes, strata_routes, vllm_routes

from llm_monitor import engines
from llm_monitor.engines import LlamaCpp, Strata, Vllm
from llm_monitor.logtail import LogTail, command, parse_line

S, L, V = "http://127.0.0.1:8080", "http://127.0.0.1:8081", "http://127.0.0.1:8000"


@pytest.mark.parametrize("routes,url,kind", [
    (strata_routes(), S, "strata"), (llamacpp_routes(), L, "llamacpp"), (vllm_routes(), V, "vllm"),
    ({L + "/metrics": 501, L + "/props": fixture("llamacpp_props.json")}, L, "llamacpp"),
    ({}, S, None), ({S + "/metrics": 401}, S, None),
])
def test_detect(routes, url, kind):
    assert engines.detect(url, fetch=FakeHttp(routes)) == kind


def test_detect_asks_strata_for_json():
    http = FakeHttp(strata_routes())
    engines.detect(S, fetch=http)
    assert http.calls[0][2] == "application/json"


def test_strata_solo():
    state = Strata(S, fetch=FakeHttp(strata_routes())).poll(0)
    assert (state["model"], state["stage"], state["tool"]) == ("demo-moe-35b", "tool_call", "read_file")
    assert state["decode_tps"] == {"value": 54.2, "age_s": 0, "live": True}
    assert state["decode_scope"] == "total"
    assert (state["ctx_used"], state["ctx_max"]) == (31412, 131072)
    assert (state["running"], state["waiting"]) == (1, 1)


def test_strata_parallel_sums_slots():
    state = Strata(S, fetch=FakeHttp(strata_routes(name="strata_parallel.json"))).poll(0)
    assert state["stage"] == "generating"
    assert state["decode_tps"]["value"] == 27.0
    assert (state["running"], state["waiting"]) == (3, 2)
    assert [s["ctx_used"] for s in state["slots"]] == [12300, 4100, 9000]


def test_strata_prefill_then_held_decode_with_age():
    http = FakeHttp(strata_routes())
    engine = Strata(S, fetch=http, hold_s=60)
    engine.poll(0)
    reading = edit_json(fixture("strata_metrics.json"), **{
        "live.state": "reading", "live.phase": "reading the prompt", "live.prefill_tok_s_mean": None,
        "live.prompt_read": 1000, "live.prompt_total": 31000, "live.generated": 0})
    http.routes[S + "/metrics"] = reading
    engine.poll(10)
    http.routes[S + "/metrics"] = edit_json(reading, **{"live.prompt_read": 5000})
    state = engine.poll(12)
    assert state["stage"] == "prefill"
    assert state["prefill_tps"] == {"value": 2000.0, "age_s": 0, "live": True}
    assert state["decode_tps"] == {"value": 54.2, "age_s": 12, "live": False}
    assert engine.poll(61)["decode_tps"] is None  # the hold expired


def test_strata_drops_held_values_when_down():
    http = FakeHttp(strata_routes())
    engine = Strata(S, fetch=http)
    engine.poll(0)
    http.routes = {}
    state = engine.poll(1)
    assert state["stage"] == "down"
    assert state["decode_tps"] is None


def test_strata_without_key_uses_the_log():
    tail = LogTail("journal:strata.service")
    tail.feed("[strata] thinking: 120 of budget 4096 (max 8192) tokens, 52.3 tok/s, 5 s")
    state = Strata(S, fetch=FakeHttp({S + "/metrics": 401}), log=tail).poll(0)
    assert state["stage"] == "thinking"
    assert state["decode_tps"]["value"] == 52.3


def test_log_lines():
    stages = [parse_line(line)["stage"] for line in fixture("strata.log").splitlines()]
    assert stages == ["prefill", "thinking", "answering", "tool_call", "idle"]
    assert parse_line("[strata] almost ready ...") is None


def test_log_event_expires():
    tail = LogTail("docker:strata")
    tail.feed("[strata] done: 5 tokens in 1 s", now=100)
    assert tail.latest(now=101) == {"stage": "idle"}
    assert tail.latest(now=200) is None


@pytest.mark.parametrize("source", ["", "journal:", "journal:-x", "shell:rm"])
def test_log_source_rejected(source):
    with pytest.raises(ValueError):
        command(source)


def test_llamacpp_live_rates_come_from_slots():
    http = FakeHttp(llamacpp_routes())
    engine = LlamaCpp(L, fetch=http)
    first = engine.poll(0)
    assert first["prefill_tps"] is None and first["decode_tps"] is None
    http.routes[L + "/slots"] = edit_json(fixture("llamacpp_slots.json"), **{
        "0.next_token.0.n_decoded": 180, "1.n_prompt_tokens_processed": 6096})
    state = engine.poll(2)
    assert state["decode_tps"]["value"] == 30.0  # slot 0: 60 tokens in 2 s
    assert state["prefill_tps"]["value"] == 1000.0
    assert state["decode_scope"] == "total"
    assert [s["state"] for s in state["slots"]] == ["generating", "reading", "idle", "idle"]
    assert (state["model"], state["running"], state["waiting"], state["ctx_max"]) == ("demo-20b", 2, 1, 32768)


def test_llamacpp_without_slots_says_per_slot():
    routes = llamacpp_routes()
    routes[L + "/slots"] = 501
    state = LlamaCpp(L, fetch=FakeHttp(routes)).poll(0)
    assert state["decode_scope"] == "per_slot"
    assert state["decode_tps"]["value"] == 31.0


def test_llamacpp_loading():
    assert LlamaCpp(L, fetch=FakeHttp({L + "/metrics": 503, L + "/props": 503})).poll(0)["stage"] == "loading"


def test_vllm_rates_are_server_totals():
    http = FakeHttp(vllm_routes())
    engine = Vllm(V, fetch=http)
    first = engine.poll(0)
    assert (first["model"], first["ctx_max"], first["kv_ratio"]) == ("demo-9b", 16384, 0.42)
    assert first["stage"] == "prefill"
    body = fixture("vllm_metrics.txt")
    http.routes[V + "/metrics"] = body.replace("20000.0", "20100.0").replace("100000.0", "104000.0")
    state = engine.poll(2)
    assert state["stage"] == "generating"
    assert state["decode_tps"]["value"] == 50.0
    assert state["prefill_tps"]["value"] == 2000.0
    assert (state["running"], state["waiting"]) == (3, 2)


def test_vllm_counter_reset_is_not_a_negative_rate():
    http = FakeHttp(vllm_routes())
    engine = Vllm(V, fetch=http)
    engine.poll(0)
    http.routes[V + "/metrics"] = fixture("vllm_metrics.txt").replace("20000.0", "5.0")
    assert engine.poll(2)["decode_tps"] is None
