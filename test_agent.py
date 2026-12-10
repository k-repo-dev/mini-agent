"""Tests for agent.py. The API client and all tool execution are mocked: no network, no shell."""

import subprocess
from types import SimpleNamespace as NS

import pytest

import agent


def text(t):
    return NS(type="text", text=t)


def tool_use(id_, name, **inp):
    return NS(type="tool_use", id=id_, name=name, input=inp)


def resp(stop_reason, *blocks):
    return NS(stop_reason=stop_reason, content=list(blocks))


class FakeClient:
    """Returns scripted responses (the last one repeats) and records every request."""

    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []
        self.messages = NS(create=self._create)

    def _create(self, **kwargs):
        self.calls.append([*kwargs["messages"]])
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


@pytest.fixture
def fake_bash(monkeypatch):
    calls = []
    monkeypatch.setitem(agent.HANDLERS, "run_bash", lambda command: calls.append(command) or "hi")
    return calls


def test_returns_text_when_no_tool_use():
    client = FakeClient(resp("end_turn", text("done")))
    assert agent.run_agent("hello", client=client) == "done"
    assert len(client.calls) == 1


def test_dispatches_tool_and_feeds_result_back(fake_bash):
    client = FakeClient(resp("tool_use", tool_use("t1", "run_bash", command="echo hi")),
                        resp("end_turn", text("ok")))
    assert agent.run_agent("go", client=client) == "ok"
    assert fake_bash == ["echo hi"]
    last = client.calls[1][-1]
    assert last["role"] == "user"
    assert last["content"] == [{"type": "tool_result", "tool_use_id": "t1",
                                "content": "hi", "is_error": False}]


def test_multiple_tool_uses_return_single_user_message(fake_bash):
    client = FakeClient(resp("tool_use", tool_use("a", "run_bash", command="x"),
                             tool_use("b", "run_bash", command="y")),
                        resp("end_turn", text("ok")))
    agent.run_agent("go", client=client)
    results = client.calls[1][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["a", "b"]


def test_max_steps_guard(fake_bash):
    client = FakeClient(resp("tool_use", tool_use("t", "run_bash", command="loop")))
    out = agent.run_agent("go", client=client)
    assert "MAX_STEPS" in out
    assert len(client.calls) == agent.MAX_STEPS == 10


def test_unknown_tool_is_error():
    out, err = agent.execute_tool("rm_rf", {})
    assert err and "Unknown tool" in out


def test_handler_exception_is_error(monkeypatch):
    def boom(path):
        raise FileNotFoundError(path)

    monkeypatch.setitem(agent.HANDLERS, "read_file", boom)
    out, err = agent.execute_tool("read_file", {"path": "nope"})
    assert err and "FileNotFoundError" in out


def test_empty_text_reports_stop_reason():
    assert agent.run_agent("x", client=FakeClient(resp("refusal"))) == "[refusal]"


def test_read_file(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("contents")
    assert agent.read_file(str(f)) == "contents"


def test_run_bash_uses_subprocess(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen.update(cmd=cmd, **kw)
        return subprocess.CompletedProcess(cmd, 1, stdout="out\n", stderr="err\n")

    monkeypatch.setattr(agent.subprocess, "run", fake_run)
    assert agent.run_bash("ls") == "out\nerr\n[exit 1]"
    assert seen["cmd"] == "ls" and seen["shell"] is True and seen["timeout"] == 30


def test_main_without_args_exits(monkeypatch):
    monkeypatch.setattr(agent.sys, "argv", ["agent.py"])
    with pytest.raises(SystemExit):
        agent.main()
