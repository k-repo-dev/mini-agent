import subprocess
import sys
from pathlib import Path

import anthropic

import mcp_bridge

MODEL = "claude-sonnet-5-5"
MAX_STEPS = 10
MAX_OUTPUT = 20_000  # chars of tool output sent back to the model
SYSTEM = "You are a concise CLI assistant. Use the tools to read, write and run shell commands."


def _tool(name, description, *props):
    schema = {"type": "object", "properties": {p: {"type": "string"} for p in props},
              "required": list(props), "additionalProperties": False}
    return {"name": name, "description": description, "strict": True, "input_schema": schema}


TOOLS = [
    _tool("read_file", "Read a UTF-8 text file and return its contents.", "path"),
    _tool("write_file", "Create or overwrite a text file in the working dir.", "path", "content"),
    _tool("run_bash", "Run a bash command; returns stdout, stderr and exit code.", "command"),
]


def read_file(path):
    return Path(path).read_text(encoding="utf-8")


def write_file(path, content):
    root, target = Path.cwd().resolve(), Path(path).resolve()
    if not target.is_relative_to(root):
        raise PermissionError(f"Refusing to write outside {root}: {path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    return f"Wrote {target.write_text(content, encoding='utf-8')} chars to {path}"


def run_bash(command):
    p = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30, check=False)
    return f"{p.stdout}{p.stderr}[exit {p.returncode}]"


HANDLERS = {"read_file": read_file, "write_file": write_file, "run_bash": run_bash}


def log(msg):  # progress goes to stderr so stdout carries only the answer; returns msg
    print(msg, file=sys.stderr, flush=True)
    return msg


def register_mcp_tools(server, session, routes):  # -> Anthropic schemas; fills routes in place
    schemas = []
    for t in session.list_tools():
        name = f"mcp__{server}__{t.name}"
        if name in HANDLERS or name in routes:  # never overwrite a built-in or earlier route
            log(f"  !! skipped MCP tool {name}: name already registered")
            continue
        routes[name] = (session, t.name)
        schemas.append({"name": name, "description": f"[{server}] {t.description or ''}",
                        "input_schema": t.input_schema})
    return schemas


def execute_tool(name, args, routes=None):  # HANDLERS first, then MCP routes
    shown = ", ".join(f"{k}={str(v)[:60]!r}" for k, v in args.items())  # clip file contents
    log(f"  -> {name}({shown})")
    session, original = (routes or {}).get(name, (None, None))
    if name not in HANDLERS and session is None:
        err = f"Unknown tool: {name}"
    else:
        try:
            out = HANDLERS[name](**args) if name in HANDLERS else session.call_tool(original, args)
            return {"content": out[:MAX_OUTPUT], "is_error": False}
        except (OSError, ValueError, TypeError, RuntimeError, subprocess.SubprocessError) as e:
            err = f"{type(e).__name__}: {e}"
    log(f"  !! {err}")
    return {"content": err, "is_error": True}


def stream_turn(client, messages, tools):  # print text live to stdout, return final Message
    with client.messages.stream(model=MODEL, max_tokens=16000, system=SYSTEM,
                                tools=tools, messages=messages) as stream:
        for chunk in stream.text_stream:
            print(chunk, end="", flush=True)
        return stream.get_final_message()


def run_agent(prompt, client=None, max_steps=MAX_STEPS, tools=TOOLS, routes=None):
    client = client or anthropic.Anthropic()
    messages = [{"role": "user", "content": prompt}]
    for step in range(1, max_steps + 1):
        log(f"[step {step}/{max_steps}]")
        resp = stream_turn(client, messages, tools)
        messages.append({"role": "assistant", "content": resp.content})
        text = "".join(b.text for b in resp.content if b.type == "text")
        if text:
            print(flush=True)  # end the streamed line on stdout
        if resp.stop_reason != "tool_use":
            return text or log(f"[{resp.stop_reason}]")
        results = [{"type": "tool_result", "tool_use_id": b.id, **execute_tool(b.name, b.input, routes)}
                   for b in resp.content if b.type == "tool_use"]
        messages.append({"role": "user", "content": results})
    return log(f"Stopped: reached MAX_STEPS ({max_steps}).")


def main():
    if len(sys.argv) < 2:
        sys.exit('usage: python3 agent.py "<prompt>"')
    with mcp_bridge.connect_from_env() as servers:  # closes MCP sessions however we exit
        routes, tools = {}, list(TOOLS)
        for server, session in servers.items():
            tools += register_mcp_tools(server, session, routes)
        run_agent(" ".join(sys.argv[1:]), tools=tools, routes=routes)  # answer streams to stdout


if __name__ == "__main__":
    main()
