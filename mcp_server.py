"""Tiny local MCP server (stdio) with two read-only tools, for use with agent.py."""

from datetime import UTC, datetime

from mcp.server import MCPServer

server = MCPServer("local")


@server.tool()
def count_words(text: str) -> int:
    """Count the whitespace-separated words in a piece of text."""
    return len(text.split())


@server.tool()
def utc_now() -> str:
    """Return the current UTC time in ISO 8601 format."""
    return datetime.now(UTC).isoformat(timespec="seconds")


if __name__ == "__main__":
    server.run()  # stdio transport by default
