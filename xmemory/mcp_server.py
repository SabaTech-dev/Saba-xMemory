"""
xMemory MCP server — Model Context Protocol over stdio (JSON-RPC 2.0).

Zero external dependencies: implements the MCP handshake (``initialize``,
``notifications/initialized``), ``tools/list``, ``tools/call`` and ``ping``
over newline-delimited JSON-RPC on stdin/stdout. Only the protocol travels
on stdout; diagnostics go to stderr.

Run:  python -m xmemory.mcp_server
Env:  XMEMORY_DB_URL   PostgreSQL DSN (see .env.example)
      XMEMORY_BANK_ID  bank namespace, defaults to "default"
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Optional

from xmemory import __version__

PROTOCOL_VERSION = "2025-06-18"

TOOLS_SPEC = [
    {
        "name": "retain",
        "description": "Store a memory in the persistent semantic memory bank.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "The memory text to store"},
                "fact_type": {
                    "type": "string",
                    "enum": ["world", "experience", "observation"],
                    "description": "Memory classification (default: observation)",
                },
                "context": {
                    "type": "string",
                    "description": "Surrounding context (speaker, date...)",
                },
                "tags": {"type": "array", "items": {"type": "string"}, "description": "Tags"},
            },
            "required": ["content"],
        },
    },
    {
        "name": "recall",
        "description": "Semantic search over stored memories (hybrid vector + full-text).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to recall"},
                "top_k": {"type": "integer", "description": "Max results (default 10)"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "consolidate",
        "description": (
            "Consolidation pass: applies confidence decay (5% per 30 days without "
            "a mention) and returns post-consolidation bank stats."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "precheck",
        "description": (
            "Deterministic pre-action check (<100ms): warns when about to retry "
            "an approach that already failed on the same files."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Files the next action intends to touch",
                },
                "level": {
                    "type": "string",
                    "enum": ["warn", "block"],
                    "description": "Escalation policy (default warn; block marks 3+ failures as blocking)",
                },
            },
            "required": ["files"],
        },
    },
]


class JsonRpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _invalid_params(message: str) -> JsonRpcError:
    return JsonRpcError(-32602, message)


def _event_to_dict(event) -> dict:
    return event.to_dict()


def _warning_to_dict(w) -> dict:
    return {
        "code": w.code,
        "file": w.file,
        "level": w.level,
        "message": w.message,
        "event_refs": list(w.event_refs),
    }


class MCPStdioServer:
    """MCP stdio server; collaborators are injectable for testing.

    ``bank``/``event_store`` default to lazy construction from the environment
    (XMEMORY_BANK_ID, XMEMORY_DB_URL) on first tool call that needs them.
    """

    def __init__(self, bank: Optional[Any] = None, event_store: Optional[Any] = None):
        self._bank = bank
        self._event_store = event_store

    # ─── collaborators (lazy, env-driven) ─────────────────────────────

    def bank(self):
        if self._bank is None:
            from xmemory.bank import MemoryBank

            self._bank = MemoryBank(
                bank_id=os.environ.get("XMEMORY_BANK_ID", "default"),
                db_url=os.environ.get("XMEMORY_DB_URL", ""),
            )
            # Plug-and-play: make sure the bank row exists (idempotent upsert)
            # so the first tool call doesn't die on the banks FK.
            self._bank.ensure_bank()
        return self._bank

    def event_store(self):
        if self._event_store is None:
            from xmemory.events import EventStore

            self._event_store = EventStore(
                bank_id=os.environ.get("XMEMORY_BANK_ID", "default"),
                db_url=os.environ.get("XMEMORY_DB_URL", ""),
            )
            # Plug-and-play: ensure the events table exists (idempotent DDL).
            self._event_store.ensure_table()
        return self._event_store

    # ─── JSON-RPC plumbing ────────────────────────────────────────────

    @staticmethod
    def _response(msg_id: Any, result: dict) -> dict:
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    @staticmethod
    def _error(msg_id: Any, code: int, message: str) -> dict:
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}

    def handle_message(self, raw: str) -> Optional[dict]:
        """Handle one stdin line; returns the response dict or None for
        notifications (and uninteresting input, which must stay silent)."""
        try:
            msg = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return self._error(None, -32700, "Parse error")

        if not isinstance(msg, dict) or "method" not in msg:
            return self._error(
                msg.get("id") if isinstance(msg, dict) else None, -32600, "Invalid Request"
            )

        msg_id = msg.get("id")
        is_notification = "id" not in msg

        try:
            result = self._dispatch(msg["method"], msg.get("params") or {})
        except JsonRpcError as exc:
            if is_notification:
                return None
            return self._error(msg_id, exc.code, exc.message)
        except Exception as exc:  # backend failures surface as internal errors
            if is_notification:
                return None
            return self._error(msg_id, -32603, f"internal error: {exc}")

        if is_notification:
            return None
        return self._response(msg_id, result)

    def _dispatch(self, method: str, params: dict) -> dict:
        if method == "initialize":
            return {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "xmemory", "version": __version__},
            }
        if method.startswith("notifications/"):
            return {}
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": TOOLS_SPEC}
        if method == "tools/call":
            return self._call_tool(params)
        raise JsonRpcError(-32601, f"Method not found: {method}")

    # ─── tools ────────────────────────────────────────────────────────

    def _call_tool(self, params: dict) -> dict:
        name = params.get("name")
        args = params.get("arguments") or {}
        if not isinstance(name, str):
            raise _invalid_params("tools/call requires a tool name")

        if name == "retain":
            payload = self._tool_retain(args)
        elif name == "recall":
            payload = self._tool_recall(args)
        elif name == "consolidate":
            payload = self._tool_consolidate(args)
        elif name == "precheck":
            payload = self._tool_precheck(args)
        else:
            raise _invalid_params(f"Unknown tool: {name}")

        return {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]}

    @staticmethod
    def _require(args: dict, key: str, types: tuple):
        if key not in args or args[key] is None:
            raise _invalid_params(f"Missing required argument: {key}")
        value = args[key]
        if not isinstance(value, types):
            raise _invalid_params(f"Argument {key} has invalid type")
        return value

    def _tool_retain(self, args: dict) -> dict:
        content = self._require(args, "content", (str,))
        if not content.strip():
            raise _invalid_params("content must be a non-empty string")
        result = self.bank().retain(
            content=content,
            fact_type=args.get("fact_type") or "observation",
            context=args.get("context") or "",
            tags=args.get("tags") or [],
        )
        if hasattr(result, "model_dump"):
            return result.model_dump(mode="json")
        return dict(result)

    def _tool_recall(self, args: dict) -> dict:
        query = self._require(args, "query", (str,))
        top_k = args.get("top_k", 10)
        if not isinstance(top_k, int) or top_k < 1:
            raise _invalid_params("top_k must be a positive integer")
        result = self.bank().recall(query=query, top_k=top_k)
        if hasattr(result, "model_dump"):
            return result.model_dump(mode="json")
        return dict(result)

    def _tool_consolidate(self, args: dict) -> dict:
        result = self.bank().consolidate()
        if hasattr(result, "model_dump"):
            return result.model_dump(mode="json")
        return dict(result)

    def _tool_precheck(self, args: dict) -> dict:
        from xmemory.judgment import precheck

        files = self._require(args, "files", (list,))
        level = args.get("level", "warn")
        if level not in ("warn", "block"):
            raise _invalid_params("level must be 'warn' or 'block'")
        result = precheck(self.event_store(), files, level=level)
        return {
            "ok": result.ok,
            "warnings": [_warning_to_dict(w) for w in result.warnings],
            "checked_files": list(result.checked_files),
            "events_scanned": result.events_scanned,
            "elapsed_ms": result.elapsed_ms,
        }

    # ─── stdio loop ───────────────────────────────────────────────────

    def serve(self, stdin=None, stdout=None) -> None:
        stdin = stdin or sys.stdin
        stdout = stdout or sys.stdout
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            response = self.handle_message(line)
            if response is not None:
                stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                stdout.flush()


def main() -> None:
    MCPStdioServer().serve()


if __name__ == "__main__":
    main()
