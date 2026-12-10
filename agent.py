"""Minimal CLI agent: a raw Anthropic tool-calling loop with read_file and run_bash."""

import subprocess
import sys

import anthropic

MODEL = "claude-sonet-5-5"
MAX_STEPS = 10
MAX_OUTPUT = 20_000  # chars of tool output sent back to the model
SYSTEM = "You are a concise CLI assistant. Use the tools to inspect files and run shell commands."


def _tool(name, description, prop):
    schema = {"type": "object", "properties": {prop: {"type": "string"}},
              "required": [prop], "additionalProperties": False}
    return {"name": name, "description": description, "strict": True, "input_schema": schema}


TOOLS = [
    _tool("read_file", "Read a UTF-8 text file and return its contents.", "path"),
    _tool("run_bash", "Run a bash command; returns stdout, stderr and exit code.", "command"),
]


def read_file(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def run_bash(command):
    p = subprocess.run(command, shell=True, capture_output=True, text=True,
                       timeout=30, check=False)
    return f"{p.stdout}{p.stderr}[exit {p.returncode}]"


HANDLERS = {"read_file": read_file, "run_bash": run_bash}


def execute_tool(name, args):  # -> (output, is_error)
    if name not in HANDLERS:
        return f"Unknown tool: {name}", True
    try:
        return HANDLERS[name](**args)[:MAX_OUTPUT], False
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as e:
        return f"{type(e).__name__}: {e}", True


def run_agent(prompt, client=None, max_steps=MAX_STEPS):
    client = client or anthropic.Anthropic()
    messages = [{"role": "user", "content": prompt}]
    for _ in range(max_steps):
        resp = client.messages.create(model=MODEL, max_tokens=16000, system=SYSTEM,
                                      tools=TOOLS, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            text = "".join(b.text for b in resp.content if b.type == "text")
            return text or f"[{resp.stop_reason}]"
        results = []
        for b in resp.content:
            if b.type == "tool_use":
                out, err = execute_tool(b.name, b.input)
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": out, "is_error": err})
        messages.append({"role": "user", "content": results})
    return f"Stopped: reached MAX_STEPS ({max_steps})."


def main():
    if len(sys.argv) < 2:
        sys.exit('usage: python3 agent.py "<prompt>"')
    print(run_agent(" ".join(sys.argv[1:])))


if __name__ == "__main__":
    main()
