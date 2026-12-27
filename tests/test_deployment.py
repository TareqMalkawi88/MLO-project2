import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from agent import agent, server

FEATURES = {name: 1.5 for name in agent.FEATURES}


def fake_llm(arguments, calls):
    def chat(**kwargs):
        calls.append(kwargs)
        call = SimpleNamespace(function=SimpleNamespace(
            name="predict_breast_cancer", arguments=arguments))
        return SimpleNamespace(
            message=SimpleNamespace(tool_calls=[call], content=None),
            prompt_eval_count=10, eval_count=5)
    return chat


@pytest.mark.parametrize("mode,arguments", [
    ("full", {name: 99 for name in agent.FEATURES}),
    ("compact", {}),
])
def test_both_modes_send_original_values(mode, arguments, monkeypatch):
    calls, sent = [], []

    def predict(features):
        sent.append(features)
        return {"class_name": "benign", "probabilities": {}}

    monkeypatch.setattr(agent, "TOOL_SCHEMA_MODE", mode)
    monkeypatch.setattr(agent.ollama, "chat", fake_llm(arguments, calls))
    monkeypatch.setattr(agent, "predict_breast_cancer", predict)

    answer = agent.run_agent(json.dumps(FEATURES))

    assert "BENIGN" in answer
    assert sent == [FEATURES]
    properties = calls[0]["tools"][0]["function"]["parameters"]["properties"]
    assert len(properties) == (10 if mode == "full" else 0)


@pytest.fixture
def base_url(monkeypatch):
    monkeypatch.setattr(server, "run_agent", lambda message: "echo " + message)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.AgentHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


def post(url, body):
    try:
        with urllib.request.urlopen(url + "/chat", data=body, timeout=5) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as exc:
        return exc.code, json.load(exc)


def test_chat_and_health(base_url):
    assert post(base_url, b'{"message": "hi"}') == (200, {"answer": "echo hi"})
    with urllib.request.urlopen(base_url + "/healthz", timeout=5) as response:
        assert json.load(response)["status"] == "ok"


@pytest.mark.parametrize("body", [b"not json", b"[]", b"{}", b'{"message": " "}'])
def test_bad_requests_are_rejected(base_url, body):
    assert post(base_url, body)[0] == 400
