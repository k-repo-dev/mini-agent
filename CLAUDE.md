# Project: Mini Agent Loop

## Goal
A minimal (~100-line) CLI AI agent in Python built from scratch using raw API tool calls (`bash` and `read_file`) without agent frameworks (no LangChain, LlamaIndex, etc.).

## Commands
- Run test: `pytest -q`
- Lint & format check: `ruff check .`
- Run agent: `python3 agent.py "<prompt>"`

## Hard Rules
- Keep `agent.py` under 100 lines of clean, readable Python.
- Use standrd library + official SDK (`anthropic` or `openai`) only.
- Enforce a `MAX_STEPS = 10` loop guard so runaway tools calls terminate safetly.
- Never execute destructive shell commands in test; mock tool execution in `test_agent.py`.