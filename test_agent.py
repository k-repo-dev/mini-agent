"""Tests for agent.py. The API client and all tool execution are mocked: no network, no shell."""

import subprocess
from types import SimpleNamespace as NS

import pytest

import agent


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
