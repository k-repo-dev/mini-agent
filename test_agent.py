"""Tests for agent.py. The API client and all tool execution are mocked: no network, no shell."""

import contextlib
import subprocess
from types import SimpleNamespace as NS

import pytest

import agent
import mcp_bridge


def text(*chunks):  # chunks arrive one by one through the fake stream
    return NS(type="text", text="".join(chunks), chunks=chunks)


def tool_use(id_, name, **inp):
    return NS(type="tool_use", id=id_, name=name, input=inp)


def resp(stop_reason, *blocks):
    return NS(stop_reason=stop_reason, content=list(blocks))


class FakeStream:
    """Mimics the SDK's MessageStream context manager for one scripted response."""

    def __init__(self, message):
        self.message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @property
    def text_stream(self):
        for b in self.message.content:
            if b.type == "text":
                yield from b.chunks

    def get_final_message(self):
        return self.message


class FakeClient:
    """Streams scripted responses (the last one repeats) and records every request."""

    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []
        self.messages = NS(stream=self._stream)

    def _stream(self, **kwargs):
        self.calls.append([*kwargs["messages"]])
        r = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        return FakeStream(r)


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
    r = agent.execute_tool("rm_rf", {})
    assert r["is_error"] and "Unknown tool" in r["content"]


def test_handler_exception_is_error(monkeypatch):
    def boom(path):
        raise FileNotFoundError(path)

    monkeypatch.setitem(agent.HANDLERS, "read_file", boom)
    r = agent.execute_tool("read_file", {"path": "nope"})
    assert r["is_error"] and "FileNotFoundError" in r["content"]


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


# --- write_file: real writes, but only inside pytest's tmp_path (cwd is tmp_path/work) ---


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    return work


def test_write_file_creates_parent_dirs(workdir):
    assert agent.write_file("a/b/c.txt", "hello") == "Wrote 5 chars to a/b/c.txt"
    assert (workdir / "a/b/c.txt").read_text() == "hello"


def test_write_file_overwrites_existing(workdir):
    agent.write_file("f.txt", "old")
    agent.write_file("f.txt", "new")
    assert (workdir / "f.txt").read_text() == "new"


def test_write_file_rejects_parent_traversal(workdir):
    with pytest.raises(PermissionError):
        agent.write_file("../evil.txt", "x")
    assert not (workdir.parent / "evil.txt").exists()


def test_write_file_rejects_absolute_outside(workdir, tmp_path):
    target = tmp_path / "outside" / "x.txt"
    with pytest.raises(PermissionError):
        agent.write_file(str(target), "x")
    assert not target.parent.exists()


def test_write_file_rejects_symlink_escape(workdir, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (workdir / "link").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks not supported")
    with pytest.raises(PermissionError):
        agent.write_file("link/x.txt", "x")
    assert not (outside / "x.txt").exists()


def test_execute_tool_write_outside_is_error(workdir):
    r = agent.execute_tool("write_file", {"path": "../x.txt", "content": "x"})
    assert r["is_error"] and r["content"].startswith("PermissionError")


def test_execute_tool_missing_arg_is_error(workdir):
    r = agent.execute_tool("write_file", {"path": "x.txt"})
    assert r["is_error"] and r["content"].startswith("TypeError")


def test_loop_dispatches_write_file(monkeypatch):
    calls = []
    monkeypatch.setitem(agent.HANDLERS, "write_file",
                        lambda path, content: calls.append((path, content)) or "wrote")
    client = FakeClient(resp("tool_use", tool_use("w1", "write_file", path="n.txt", content="hi")),
                        resp("end_turn", text("ok")))
    assert agent.run_agent("go", client=client) == "ok"
    assert calls == [("n.txt", "hi")]
    assert client.calls[1][-1]["content"] == [{"type": "tool_result", "tool_use_id": "w1",
                                               "content": "wrote", "is_error": False}]


def test_write_file_tool_schema():
    tool = next(t for t in agent.TOOLS if t["name"] == "write_file")
    schema = tool["input_schema"]
    assert schema["required"] == ["path", "content"]
    assert schema["additionalProperties"] is False and tool["strict"] is True


# --- streaming to stdout and progress logs to stderr ---


def test_text_streams_to_stdout_only(capsys):
    assert agent.run_agent("x", client=FakeClient(resp("end_turn", text("hel", "lo")))) == "hello"
    out, err = capsys.readouterr()
    assert out == "hello\n"
    assert "[step" in err and "[step" not in out


def test_step_logs_go_to_stderr(capsys, fake_bash):
    client = FakeClient(resp("tool_use", tool_use("t1", "run_bash", command="ls")),
                        resp("end_turn", text("ok")))
    agent.run_agent("go", client=client)
    err = capsys.readouterr().err
    assert "[step 1/10]" in err and "[step 2/10]" in err


def test_tool_call_logged_to_stderr(capsys, fake_bash):
    client = FakeClient(resp("tool_use", text("checking"),
                             tool_use("t1", "run_bash", command="echo hi")),
                        resp("end_turn", text("done")))
    assert agent.run_agent("go", client=client) == "done"
    out, err = capsys.readouterr()
    assert "-> run_bash(command='echo hi')" in err
    assert out == "checking\ndone\n"


def test_long_tool_args_are_clipped_in_log(capsys, monkeypatch):
    monkeypatch.setitem(agent.HANDLERS, "write_file", lambda path, content: "ok")
    agent.execute_tool("write_file", {"path": "big.txt", "content": "x" * 500})
    line = capsys.readouterr().err.strip()
    assert "write_file" in line and len(line) < 150


def test_tool_error_logged_to_stderr(capsys):
    r = agent.execute_tool("rm_rf", {})
    out, err = capsys.readouterr()
    assert r["content"] == "Unknown tool: rm_rf"
    assert "!! Unknown tool: rm_rf" in err and out == ""


def test_max_steps_message_goes_to_stderr(capsys, fake_bash):
    client = FakeClient(resp("tool_use", tool_use("t", "run_bash", command="loop")))
    result = agent.run_agent("go", client=client)
    out, err = capsys.readouterr()
    assert result == "Stopped: reached MAX_STEPS (10)."
    assert result in err and result not in out


def test_main_prints_answer_once(capsys, monkeypatch):
    monkeypatch.setattr(agent.anthropic, "Anthropic",
                        lambda: FakeClient(resp("end_turn", text("ans", "wer"))))
    monkeypatch.setattr(agent.sys, "argv", ["agent.py", "hi"])
    agent.main()
    assert capsys.readouterr().out == "answer\n"


# --- MCP: namespacing, collisions, routing (fake sessions: no subprocess, no network) ---


class FakeSession:
    """Stands in for mcp_bridge.MCPSession: list_tools() and call_tool(name, args) -> str."""

    def __init__(self, *names, result="42", error=None):
        self.tools = [NS(name=n, description=f"{n} tool",
                         input_schema={"type": "object", "properties": {}}) for n in names]
        self.result, self.error, self.calls = result, error, []

    def list_tools(self):
        return self.tools

    def call_tool(self, name, args):
        self.calls.append((name, args))
        if self.error:
            raise RuntimeError(self.error)
        return self.result


def test_mcp_tools_are_namespaced():
    session, routes = FakeSession("count_words"), {}
    [schema] = agent.register_mcp_tools("local", session, routes)
    assert schema["name"] == "mcp__local__count_words"
    assert schema["description"] == "[local] count_words tool"
    assert schema["input_schema"] == {"type": "object", "properties": {}}
    assert routes == {"mcp__local__count_words": (session, "count_words")}


def test_mcp_tools_do_not_collide_with_builtins(capsys, workdir):
    before = dict(agent.HANDLERS)
    session, routes = FakeSession("read_file", "write_file", "run_bash"), {}
    names = [s["name"] for s in agent.register_mcp_tools("srv", session, routes)]
    assert names == ["mcp__srv__read_file", "mcp__srv__write_file", "mcp__srv__run_bash"]
    assert agent.HANDLERS == before
    (workdir / "f.txt").write_text("local")
    assert agent.execute_tool("read_file", {"path": "f.txt"}, routes)["content"] == "local"
    assert session.calls == []


def test_colliding_route_is_skipped(capsys):
    first, second, routes = FakeSession("ping"), FakeSession("ping"), {}
    assert len(agent.register_mcp_tools("a", first, routes)) == 1
    assert agent.register_mcp_tools("a", second, routes) == []
    assert routes["mcp__a__ping"] == (first, "ping")
    assert "skipped MCP tool mcp__a__ping" in capsys.readouterr().err


def test_route_colliding_with_handler_is_skipped(monkeypatch, capsys):
    monkeypatch.setitem(agent.HANDLERS, "mcp__x__dup", lambda: "local")
    routes = {}
    assert agent.register_mcp_tools("x", FakeSession("dup"), routes) == []
    assert routes == {} and "skipped" in capsys.readouterr().err


def test_handlers_win_over_routes(fake_bash):
    session = FakeSession("run_bash")
    r = agent.execute_tool("run_bash", {"command": "ls"}, {"run_bash": (session, "run_bash")})
    assert r == {"content": "hi", "is_error": False}
    assert fake_bash == ["ls"] and session.calls == []


def test_execute_tool_routes_with_original_name():
    session = FakeSession("count_words", result="3")
    routes = {"mcp__local__count_words": (session, "count_words")}
    r = agent.execute_tool("mcp__local__count_words", {"text": "a b c"}, routes)
    assert r == {"content": "3", "is_error": False}
    assert session.calls == [("count_words", {"text": "a b c"})]


def test_mcp_error_becomes_is_error(capsys):
    routes = {"mcp__l__t": (FakeSession("t", error="boom"), "t")}
    r = agent.execute_tool("mcp__l__t", {}, routes)
    assert r["is_error"] and r["content"] == "RuntimeError: boom"
    assert "!! RuntimeError: boom" in capsys.readouterr().err


def test_unknown_tool_with_routes():
    r = agent.execute_tool("mcp__x__y", {}, {"mcp__l__t": (FakeSession("t"), "t")})
    assert r == {"content": "Unknown tool: mcp__x__y", "is_error": True}


def test_loop_calls_mcp_tool_and_feeds_result_back():
    session, routes = FakeSession("count_words", result="4"), {}
    tools = agent.TOOLS + agent.register_mcp_tools("local", session, routes)
    client = FakeClient(resp("tool_use", tool_use("m1", "mcp__local__count_words", text="a b c d")),
                        resp("end_turn", text("four")))
    seen_tools = []
    create = client._stream
    client.messages.stream = lambda **kw: seen_tools.append(kw["tools"]) or create(**kw)
    assert agent.run_agent("go", client=client, tools=tools, routes=routes) == "four"
    assert session.calls == [("count_words", {"text": "a b c d"})]
    assert client.calls[1][-1]["content"] == [{"type": "tool_result", "tool_use_id": "m1",
                                               "content": "4", "is_error": False}]
    assert "mcp__local__count_words" in [t["name"] for t in seen_tools[0]]


def test_main_closes_mcp_on_max_steps(monkeypatch, capsys):
    events, session = [], FakeSession("loop")

    @contextlib.contextmanager
    def fake_connect():
        events.append("open")
        try:
            yield {"local": session}
        finally:
            events.append("closed")

    monkeypatch.setattr(agent.mcp_bridge, "connect_from_env", fake_connect)
    monkeypatch.setattr(agent.anthropic, "Anthropic", lambda: FakeClient(
        resp("tool_use", tool_use("t", "mcp__local__loop"))))
    monkeypatch.setattr(agent.sys, "argv", ["agent.py", "go"])
    agent.main()
    assert events == ["open", "closed"]
    assert len(session.calls) == agent.MAX_STEPS
    assert "MAX_STEPS" in capsys.readouterr().err


def test_main_closes_mcp_on_error(monkeypatch):
    events = []

    @contextlib.contextmanager
    def fake_connect():
        try:
            yield {}
        finally:
            events.append("closed")

    def broken_client():
        raise RuntimeError("no network")

    monkeypatch.setattr(agent.mcp_bridge, "connect_from_env", fake_connect)
    monkeypatch.setattr(agent.anthropic, "Anthropic", broken_client)
    monkeypatch.setattr(agent.sys, "argv", ["agent.py", "go"])
    with pytest.raises(RuntimeError):
        agent.main()
    assert events == ["closed"]


def test_connect_from_env_unset_yields_empty(monkeypatch):
    monkeypatch.delenv("AGENT_MCP", raising=False)
    with mcp_bridge.connect_from_env() as servers:
        assert servers == {}


def test_mcp_server_tools_directly():
    pytest.importorskip("mcp")
    import mcp_server

    assert mcp_server.count_words("a b  c") == 3
    assert mcp_server.utc_now().endswith("+00:00")
