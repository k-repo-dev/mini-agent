# mini-agent

A minimal, stateless, terminal-native AI agent built on the Anthropic Messages API, in about 120 lines of Python and with no agent framework.

## What & Why

`mini-agent` takes a prompt on the command line and runs a raw tool-calling loop against Claude (`claude-sonnet-5-5`). It uses three built-in tools, plus any tools discovered on an optional local MCP server. Each run starts with an empty conversation, and the loop stops after `MAX_STEPS = 10` turns.

I built it as a hands-on, test-driven exercise in the core agentic patterns, before applying the same workflows to a larger production codebase:

- **Tool-calling loop:** send tool schemas, run each `tool_use` block, and return every `tool_result` in a single user message. Tool failures go back to the model as `is_error` results instead of crashing the loop.
- **Safe file writes:** `write_file` resolves the path, following `..` and symlinks, and refuses anything outside the current working directory. It creates parent folders as needed.
- **Live streaming and stderr logging:** assistant text streams to stdout as it arrives. Step markers (`[step N/10]`), tool calls (`-> name(args)`) and errors (`!! ...`) go to stderr, so stdout carries only the answer.
- **Namespaced MCP tool discovery:** tools from an MCP server are registered as `mcp__<server>__<tool>`, with descriptions prefixed `[<server>]`. A name that would collide with a built-in tool or an earlier MCP tool is skipped, not overwritten.

Every pattern is covered by mocked unit tests: a fake streaming client, stubbed tools, and fake MCP sessions. The local check makes no network calls and spends no API credits.

## Project Structure

| File | Purpose |
|---|---|
| `agent.py` | The agent: tool schemas, the `read_file` / `write_file` / `run_bash` handlers, the streaming loop, MCP routing, and the CLI entry point. |
| `mcp_bridge.py` | A synchronous wrapper around the async MCP client, enabled by the `AGENT_MCP` environment variable. It imports `mcp` only when that variable is set. |
| `mcp_server.py` | A small local MCP server (stdio) with two read-only tools: `count_words` and `utc_now`. |
| `test_agent.py` | Pytest suite with the API client, tools and MCP sessions all mocked. |
| `CLAUDE.md` | Project rules: line budget, allowed dependencies, the `MAX_STEPS` guard, and test constraints. |
| `.claude/settings.json` | Claude Code Stop hook that runs `pytest -q && ruff check .`. |
| `.gitignore` | Ignores `.venv/` and Python, pytest and ruff caches. |

## Setup & Running

Requires Python 3.11 or newer; `mcp_server.py` uses `datetime.UTC`. Developed on Python 3.14.

### 1. Create the virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install anthropic pytest ruff
pip install "mcp>=2,<3"   # optional: only needed for MCP servers
```

### 2. Run the local checks (free, no network)

```bash
pytest -q && ruff check .
```

### 3. Run the agent live

A live run calls the Anthropic API and is billed to your account:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python3 agent.py "How many lines are in agent.py?"
```

The answer streams to stdout, and step and tool logs go to stderr. To see only the answer, discard stderr:

```bash
python3 agent.py "How many lines are in agent.py?" 2>/dev/null
```

To add the local MCP server's tools, set `AGENT_MCP` to `<name>=<command>`:

```bash
AGENT_MCP="local=python3 mcp_server.py" python3 agent.py "How many words are in 'a b c d'?"
```

The MCP tools then appear to the model as `mcp__local__count_words` and `mcp__local__utc_now`.
