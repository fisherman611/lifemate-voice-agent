import time

import pytest

from lifemate.agent import Agent
from lifemate.config import AgentConfig
from lifemate.decisions import GoldDecider, Kind
from lifemate.llm import BudgetExceeded, TokenCounter, VLLMClient


class Script(GoldDecider):
    """Plays a fixed list of calls, then stops."""

    def __init__(self, *calls):
        super().__init__(None)
        self.script, self.questions = iter(calls), []

    def choose(self, text, labels, options, kind, param):
        self.questions.append((kind, param, options))
        if kind is Kind.TOOL:
            self.gold = next(self.script, None)
        return super().choose(text, labels, options, kind, param)


def call(name, **arguments):
    return {"name": name, "arguments": arguments}


@pytest.fixture
def agent(apps, tokenizer):
    return Agent(apps, tokenizer, client=None)


def test_multi_step_request_uses_an_id_from_a_previous_result(agent, sample, env):
    calls = [call("contacts.search", query="Lan"), call("sms.send", contact_id="ct_1", text="Tôi về muộn")]
    decider = Script(*calls)
    result = agent.run(sample, env, decider=decider)
    assert result.tool_calls == calls
    assert (result.stop_reason, result.steps, result.state_hash) == ("done", 3, "state-2")
    assert (Kind.VALUE, "contact_id", ["ct_1", "ct_2"]) in decider.questions


def test_an_empty_search_is_retried_without_its_text_filter(agent, sample, env):
    result = agent.run(sample, env, decider=Script(call("events.search", query="hòa nhát")))
    assert result.tool_calls == [call("events.search", query="hòa nhát"), call("events.search")]


def test_asking_the_user_ends_the_turn(agent, sample, env):
    ask = call("sys.ask_missing_info", tool_name="sms.send")
    result = agent.run(sample, env, decider=Script(ask, call("smart_home.light_set", power="on")))
    assert (result.tool_calls, result.stop_reason) == ([ask], "asked_user")


def test_the_same_call_is_not_repeated_forever(agent, sample, env):
    result = agent.run(sample, env, decider=Script(*[call("smart_home.light_set", power="on")] * 6))
    assert (len(result.tool_calls), result.stop_reason) == (3, "repeated_call")


def test_rejected_calls_are_never_executed(agent, sample, env, monkeypatch):
    monkeypatch.setattr(env, "validate", lambda *_: {"ok": False, "error": "bad value"})
    result = agent.run(sample, env, decider=Script(*[call("smart_home.light_set", power="on")] * 6))
    assert (result.tool_calls, result.invalid_calls, result.stop_reason) == ([], 3, "invalid_calls")


def test_calls_made_before_the_deadline_are_kept(agent, sample, env):
    class OutOfTime(Script):
        def choose(self, text, labels, options, kind, param):
            if env.calls:
                raise BudgetExceeded
            return super().choose(text, labels, options, kind, param)

    result = agent.run(sample, env, decider=OutOfTime(call("smart_home.light_set", power="on")))
    assert (len(result.tool_calls), result.stop_reason) == (1, "time_budget")


def test_time_spent_on_speech_counts_towards_the_budget(agent, sample, env):
    result = agent.run(sample, env, elapsed=29, decider=Script(call("smart_home.light_set", power="on")))
    assert (result.tool_calls, result.stop_reason) == ([], "time_budget")


def test_context_overflow_stops_before_calling_the_model(apps, tokenizer, sample, env):
    agent = Agent(apps, tokenizer, VLLMClient("http://127.0.0.1:9"), config=AgentConfig(context_limit=50))
    assert agent.run(sample, env).stop_reason == "context_limit"


def test_client_gives_up_at_the_deadline():
    started = time.monotonic()
    with pytest.raises(BudgetExceeded):
        VLLMClient("http://127.0.0.1:9").complete("x", 1, deadline=time.monotonic() + 1)
    assert time.monotonic() - started < 6


def test_token_counter_matches_a_full_count_near_the_limit(tokenizer):
    counter, text = TokenCounter(tokenizer, limit=300), "một hai"
    for _ in range(10):
        text += " ba bốn"
        assert counter.count(text) == len(tokenizer(text).input_ids)
