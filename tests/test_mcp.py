"""
Tests for the xMemory MCP stdio server (xmemory/mcp_server.py).

AC (card ff245026): "MCP server stdio exponiendo tools: retain, recall,
consolidate, precheck" + smoke de arranque + 1 tool call.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from xmemory import __version__
from xmemory.events import MemoryEvent
from xmemory.judgment import PrecheckResult, PrecheckWarning
from xmemory.mcp_server import PROTOCOL_VERSION, TOOLS_SPEC, MCPStdioServer


class FakeBank:
    def __init__(self):
        self.retained = []
        self.recalls = []

    def retain(self, content, fact_type="observation", context="", tags=None, **kw):
        self.retained.append(
            {"content": content, "fact_type": fact_type, "context": context, "tags": tags or []}
        )
        return {"id": "mem-1", "text": content, "fact_type": fact_type, "confidence": 0.9}

    def recall(self, query, top_k=10, **kw):
        self.recalls.append({"query": query, "top_k": top_k})
        return {
            "query": query,
            "memories": [
                {"id": "mem-1", "text": "user prefers dark mode", "fact_type": "observation"}
            ],
            "total": 1,
            "latency_ms": 3.2,
        }

    def consolidate(self):
        return {"evolved": 4, "stats": {"total_memories": 10}}


class FakeEventStore:
    def __init__(self, events):
        self.events = events

    def recent_events(self, days=30):
        return self.events


def make_server(bank=None, events=None) -> MCPStdioServer:
    return MCPStdioServer(bank=bank or FakeBank(), event_store=events or FakeEventStore([]))


def call_tool(server, name, arguments):
    return server.handle_message(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
    )


def result_text(response) -> dict:
    assert response["id"] == 7
    payload = response["result"]
    assert payload.get("isError") is not True
    return json.loads(payload["content"][0]["text"])


class TestHandshake:
    def test_initialize_returns_protocol_capabilities_and_server_info(self):
        resp = make_server().handle_message(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": PROTOCOL_VERSION,
                        "capabilities": {},
                        "clientInfo": {},
                    },
                }
            )
        )
        result = resp["result"]
        assert result["protocolVersion"] == PROTOCOL_VERSION
        assert "tools" in result["capabilities"]
        assert result["serverInfo"]["name"] == "xmemory"
        assert result["serverInfo"]["version"] == __version__

    def test_initialized_notification_returns_no_response(self):
        assert (
            make_server().handle_message(
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
            )
            is None
        )

    def test_ping_returns_empty_object(self):
        resp = make_server().handle_message(
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        )
        assert resp["result"] == {}

    def test_invalid_json_is_parse_error(self):
        resp = make_server().handle_message("this is not json")
        assert resp["error"]["code"] == -32700

    def test_unknown_method_is_method_not_found(self):
        resp = make_server().handle_message(
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "resources/list"})
        )
        assert resp["error"]["code"] == -32601


class TestToolsList:
    def test_exposes_exactly_the_four_card_tools(self):
        resp = make_server().handle_message(
            json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/list"})
        )
        names = {t["name"] for t in resp["result"]["tools"]}
        assert names == {"retain", "recall", "consolidate", "precheck"}

    def test_every_tool_declares_description_and_json_schema(self):
        for tool in TOOLS_SPEC:
            assert tool["description"].strip()
            assert tool["inputSchema"]["type"] == "object"

    def test_precheck_takes_files_and_optional_level(self):
        precheck_tool = next(t for t in TOOLS_SPEC if t["name"] == "precheck")
        props = precheck_tool["inputSchema"]["properties"]
        assert props["files"]["type"] == "array"
        assert "level" in props
        assert "files" in precheck_tool["inputSchema"].get("required", [])


class TestToolsCall:
    def test_retain_forwards_content_to_bank(self):
        bank = FakeBank()
        out = result_text(
            call_tool(make_server(bank=bank), "retain", {"content": "user prefers dark mode"})
        )
        assert out["id"] == "mem-1"
        assert bank.retained[0]["content"] == "user prefers dark mode"

    def test_recall_returns_memories_payload(self):
        bank = FakeBank()
        out = result_text(
            call_tool(make_server(bank=bank), "recall", {"query": "dark mode", "top_k": 5})
        )
        assert out["total"] == 1
        assert out["memories"][0]["text"] == "user prefers dark mode"
        assert bank.recalls[0] == {"query": "dark mode", "top_k": 5}

    def test_consolidate_returns_evolved_and_stats(self):
        out = result_text(call_tool(make_server(), "consolidate", {}))
        assert out["evolved"] == 4
        assert out["stats"]["total_memories"] == 10

    def test_precheck_reports_failed_attempt_warning(self):
        failed = MemoryEvent(
            type="fix", summary="polling made it worse", outcome="failed", files=["src/foo.py"]
        )
        failed.id = "ev-1"
        out = result_text(
            call_tool(
                make_server(events=FakeEventStore([failed])), "precheck", {"files": ["src/foo.py"]}
            )
        )
        assert out["ok"] is True
        assert out["warnings"][0]["code"] == "failed_attempt"
        assert out["warnings"][0]["event_refs"] == ["ev-1"]

    def test_missing_required_argument_is_invalid_params(self):
        resp = call_tool(make_server(), "retain", {})
        assert resp["error"]["code"] == -32602

    def test_unknown_tool_is_invalid_params(self):
        resp = call_tool(make_server(), "teleport", {})
        assert resp["error"]["code"] == -32602

    def test_backend_failure_is_internal_error_with_context(self):
        class BrokenBank(FakeBank):
            def recall(self, query, **kw):
                raise RuntimeError("connection refused")

        resp = call_tool(make_server(bank=BrokenBank()), "recall", {"query": "x"})
        assert resp["error"]["code"] == -32603
        assert "connection refused" in resp["error"]["message"]


class TestBankConsolidate:
    def test_consolidate_applies_evolve_and_reports_stats(self, mock_db_connection):
        from xmemory.bank import MemoryBank

        cur = mock_db_connection.cursor.return_value
        cur.__enter__.return_value = cur
        cur.__exit__.return_value = False
        cur.rowcount = 6
        cur.fetchone.return_value = (10, 8, 2, 0.75)
        cur.fetchall.return_value = []

        bank = MemoryBank(bank_id="b", conn=mock_db_connection)
        out = bank.consolidate()

        assert out["evolved"] == 6
        assert out["stats"]["total_memories"] == 10
        assert out["stats"]["active_memories"] == 8


class TestServeLoop:
    def test_serve_writes_one_json_response_per_request_line(self):
        import io

        stdin = io.StringIO(
            "\n"  # blank line: ignored
            + json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"})
            + "\n"
            + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
            + "\n"
            + "not json\n"
        )
        stdout = io.StringIO()
        make_server().serve(stdin=stdin, stdout=stdout)

        lines = [json.loads(l) for l in stdout.getvalue().splitlines()]
        assert lines[0] == {"jsonrpc": "2.0", "id": 1, "result": {}}
        assert lines[1]["error"]["code"] == -32700
        assert len(lines) == 2  # notification produced no output

    def test_non_dict_message_is_invalid_request(self):
        resp = make_server().handle_message(json.dumps([1, 2, 3]))
        assert resp["error"]["code"] == -32600

    def test_message_without_method_is_invalid_request(self):
        resp = make_server().handle_message(json.dumps({"jsonrpc": "2.0", "id": 9, "params": {}}))
        assert resp["error"]["code"] == -32600


class TestStdioSmoke:
    """Full subprocess smoke: startup + initialize + tools/list + live tool calls
    against the ephemeral integration database (AC: 'smoke de arranque + 1 tool
    call')."""

    def test_stdio_server_startup_and_tool_calls(self, f3_db_url):
        repo_root = Path(__file__).resolve().parent.parent
        env = dict(
            os.environ,
            XMEMORY_DB_URL=f3_db_url,
            XMEMORY_BANK_ID="f3-mcp-smoke",
            XMEMORY_EMBEDDING_PROVIDER="none",
        )
        proc = subprocess.Popen(
            [sys.executable, "-m", "xmemory.mcp_server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=repo_root,
            env=env,
        )
        try:

            def send(obj):
                proc.stdin.write(json.dumps(obj) + "\n")
                proc.stdin.flush()

            def recv():
                line = proc.stdout.readline()
                assert line, "server closed stdout unexpectedly"
                return json.loads(line)

            # 1) startup + initialize handshake
            send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": PROTOCOL_VERSION,
                        "capabilities": {},
                        "clientInfo": {"name": "pytest"},
                    },
                }
            )
            init = recv()
            assert init["result"]["serverInfo"]["name"] == "xmemory"

            send({"jsonrpc": "2.0", "method": "notifications/initialized"})

            # 2) tools/list: the four card tools
            send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            tools = {t["name"] for t in recv()["result"]["tools"]}
            assert tools == {"retain", "recall", "consolidate", "precheck"}

            # 3) live tool call: retain writes through to Postgres
            send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "retain",
                        "arguments": {"content": "smoke: the user prefers dark mode"},
                    },
                }
            )
            retained = json.loads(recv()["result"]["content"][0]["text"])
            assert retained["id"]

            # 4) recall reads it back (full-text leg of hybrid ranking)
            send(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "recall", "arguments": {"query": "dark mode"}},
                }
            )
            recalled = json.loads(recv()["result"]["content"][0]["text"])
            assert any("dark mode" in m["text"] for m in recalled["memories"])

            # 5) precheck over the events table (empty -> clean result)
            send(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "precheck",
                        "arguments": {"files": ["xmemory/mcp_server.py"]},
                    },
                }
            )
            pre = json.loads(recv()["result"]["content"][0]["text"])
            assert pre["ok"] is True and pre["warnings"] == []

            # 6) consolidate runs the decay pass end to end
            send(
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {"name": "consolidate", "arguments": {}},
                }
            )
            cons = json.loads(recv()["result"]["content"][0]["text"])
            assert "evolved" in cons and "stats" in cons
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
            stderr = proc.stderr.read()
            assert proc.returncode in (0, None), f"server exited badly: {stderr[-500:]}"
