"""Define, validate, and replay gesture sequences as a single tool call.

A macro file declares its inputs, screen checks, and steps. The runner dispatches
steps through the supplied MCP client and reports any abort with its step log and
available screen view. The agent and CLI rehearsal share this execution path.
"""
