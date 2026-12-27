"""The agent against a real HTTP server that answers like vLLM."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from lifemate.agent import Agent
from lifemate.llm import VLLMClient


@pytest.fixture
def server():
    """Yields (url, requests, answers); each POST pops the next answer, an int meaning an HTTP error."""
    requests, answers = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            answer = answers.pop(0)
            self.send_response(answer if isinstance(answer, int) else 200)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"text": answer}]}).encode())

        def log_message(self, *_):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}", requests, answers
    http.shutdown()
    http.server_close()


def test_decisions_are_restricted_to_the_offered_labels(server, apps, tokenizer, sample, env):
    url, requests, answers = server
    # tools: A contacts, B sms, C light, D events, E ask, F stop
    answers += [" C", " A", " không", " F"]
    result = Agent(apps, tokenizer, VLLMClient(url)).run(sample, env)
    assert result.stop_reason == "done"
    assert result.tool_calls == [{"name": "smart_home.light_set", "arguments": {"power": "on"}}]
    assert [len(r["allowed_token_ids"]) for r in requests] == [6, 2, 2, 6]
    assert all(r["max_tokens"] == 1 and r["temperature"] == 0 for r in requests)


def test_free_text_is_generated_until_the_end_of_the_parameter(server, apps, tokenizer, sample, env):
    url, requests, answers = server
    answers += [" A", "Lan", " F"]
    result = Agent(apps, tokenizer, VLLMClient(url)).run(sample, env)
    assert result.tool_calls == [{"name": "contacts.search", "arguments": {"query": "Lan"}}]
    assert "\n</parameter>" in requests[1]["stop"]


def test_server_errors_are_retried_but_bad_requests_are_not(server, apps, tokenizer, sample, env):
    url, requests, answers = server
    agent = Agent(apps, tokenizer, VLLMClient(url))
    answers += [500, " F"]
    assert agent.run(sample, env).stop_reason == "done"
    answers += [400]
    assert agent.run(sample, env).stop_reason.startswith("error: HTTPError")
    assert len(requests) == 3
