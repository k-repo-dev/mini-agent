"""Synchronous facade over an async MCP client, so agent.py can stay synchronous.

The `mcp` package is optional: it is imported only when AGENT_MCP is set.
"""

import os
import shlex
from contextlib import contextmanager

from anyio.from_thread import start_blocking_portal


class MCPSession:
    """Runs mcp.Client calls on a background event loop; call_tool returns text or raises."""

    def __init__(self, portal, client):
        self._portal, self._client = portal, client

    def list_tools(self):
        return self._portal.call(self._client.list_tools).tools

    def call_tool(self, name, args):
        from mcp import MCPError

        try:
            result = self._portal.call(self._client.call_tool, name, args)
        except MCPError as e:
            raise RuntimeError(f"MCP {name}: {e}") from e
        text = "\n".join(c.text for c in result.content if getattr(c, "type", "") == "text")
        if result.is_error:
            raise RuntimeError(text or f"MCP tool {name} failed")
        return text


@contextmanager
def connect_from_env():
    """Yield {server_name: MCPSession} from AGENT_MCP="name=command args"; {} when unset."""
    spec = os.environ.get("AGENT_MCP")
    if not spec:
        yield {}
        return
    from mcp import Client, StdioServerParameters

    name, command = spec.split("=", 1)
    cmd = shlex.split(command)
    params = StdioServerParameters(command=cmd[0], args=cmd[1:])
    # The portal owns the event loop thread; the async client is opened and closed
    # inside one task, so the server subprocess is shut down however the caller exits.
    with start_blocking_portal() as portal, \
            portal.wrap_async_context_manager(Client(params, read_timeout_seconds=30)) as client:
        yield {name: MCPSession(portal, client)}
