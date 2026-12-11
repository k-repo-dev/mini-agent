import subprocess
import sys
from pathlib import Path

import anthropic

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


def execute_tool(name, args):  # -> tool_result fields: content, is_error
    if name not in HANDLERS:
        return {"content": f"Unknown tool: {name}", "is_error": True}
    try:
        return {"content": HANDLERS[name](**args)[:MAX_OUTPUT], "is_error": False}
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as e:
        return {"content": f"{type(e).__name__}: {e}", "is_error": True}


def run_agent(prompt, client=None, max_steps=MAX_STEPS):
    client = client or anthropic.Anthropic()
    messages = [{"role": "user", "content": prompt}]
    for _ in range(max_steps):
        resp = client.messages.create(model=MODEL, max_tokens=16000, system=SYSTEM,
                                      tools=TOOLS, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            return "".join(b.text for b in resp.content if b.type == "text") or f"[{resp.stop_reason}]"
        results = [{"type": "tool_result", "tool_use_id": b.id, **execute_tool(b.name, b.input)}
                   for b in resp.content if b.type == "tool_use"]
        messages.append({"role": "user", "content": results})
    return f"Stopped: reached MAX_STEPS ({max_steps})."


def main():
    if len(sys.argv) < 2:
        sys.exit('usage: python3 agent.py "<prompt>"')
    print(run_agent(" ".join(sys.argv[1:])))


if __name__ == "__main__":
    main()
