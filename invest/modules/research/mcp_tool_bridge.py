"""本地 Streamable HTTP MCP 工具桥（参考 Praxis `src/agent/claude-code/tool-bridge.ts`）。

让官方外部执行器（`agy.exe` / `claude.exe`）在**单个进程内**通过标准 MCP JSON-RPC 2.0 协议
原生连续调用 Ballast 的本地投研只读工具（查行情、查财报、查公告、查业务库 SQL、查配置方案与模拟盘），
无需每调一次工具就冷重启 CLI 进程，完整保留 KV Cache 热态并实时回传每步工具执行进度。
"""
from __future__ import annotations

import hmac
import http.server
import json
import secrets
import threading
from time import perf_counter
from typing import Any, Callable

BRIDGE_SERVER_NAME = "ballast"
MCP_TOOL_PREFIX = f"mcp__{BRIDGE_SERVER_NAME}__"

ToolExecutor = Callable[[str, dict[str, Any]], dict[str, Any]]
EventCallback = Callable[[dict[str, Any]], None]


def _openai_to_mcp_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in tools or []:
        fn = item.get("function") or item
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        schema = fn.get("parameters") or {"type": "object", "properties": {}}
        out.append({
            "name": name,
            "description": str(fn.get("description") or ""),
            "inputSchema": schema,
        })
    return out


class McpToolBridge:
    """临时本地回环 Streamable HTTP MCP 服务器（单次调用生命周期，随机 32 字节 Bearer Token 鉴权）。"""

    def __init__(
        self,
        tools: list[dict[str, Any]],
        executor: ToolExecutor,
        *,
        client: str = "antigravity",
        server_name: str = BRIDGE_SERVER_NAME,
        on_event: EventCallback | None = None,
        max_tool_calls: int = 16,
    ) -> None:
        self.client = client
        self.server_name = server_name
        self._mcp_tools = _openai_to_mcp_tools(tools)
        self._tool_names = {t["name"] for t in self._mcp_tools}
        self._executor = executor
        self._on_event = on_event
        self._max_tool_calls = max(1, int(max_tool_calls))

        self._token = f"Bearer {secrets.token_hex(32)}"
        self._session_id = secrets.token_hex(16)
        self._trace_lock = threading.Lock()
        self.tool_trace: list[dict[str, Any]] = []

        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def _emit(self, event: dict[str, Any]) -> None:
        if self._on_event is None:
            return
        try:
            self._on_event(event)
        except Exception:
            pass

    def _check_auth(self, header: str | None) -> bool:
        if not header:
            return False
        return hmac.compare_digest(header.encode("utf-8"), self._token.encode("utf-8"))

    def _handle_rpc(self, msg: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        method = str(msg.get("method") or "")
        mid = msg.get("id")
        if mid is None:
            # JSON-RPC notification (e.g. notifications/initialized)
            return 202, None

        if method == "initialize":
            params = msg.get("params") or {}
            proto = str(params.get("protocolVersion") or "2025-03-26")
            return 200, {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": self.server_name, "version": "1.0.0"},
                },
            }

        if method == "ping":
            return 200, {"jsonrpc": "2.0", "id": mid, "result": {}}

        if method == "tools/list":
            return 200, {"jsonrpc": "2.0", "id": mid, "result": {"tools": self._mcp_tools}}

        if method == "tools/call":
            params = msg.get("params") or {}
            name = str(params.get("name") or "")
            raw_args = params.get("arguments")
            args = dict(raw_args) if isinstance(raw_args, dict) else {}
            if name not in self._tool_names:
                return 200, {
                    "jsonrpc": "2.0",
                    "id": mid,
                    "error": {"code": -32602, "message": f"Undeclared Ballast tool: {name}"},
                }
            with self._trace_lock:
                if len(self.tool_trace) >= self._max_tool_calls:
                    return 200, {
                        "jsonrpc": "2.0",
                        "id": mid,
                        "result": {
                            "content": [{
                                "type": "text",
                                "text": "已达到单轮工具调用上限，请直接基于已获取的事实和结果给出完整回答。",
                            }],
                            "isError": True,
                        },
                    }
            self._emit({"type": "tool_start", "name": name, "arguments": args})
            t0 = perf_counter()
            try:
                outcome = self._executor(name, args)
            except Exception as exc:
                outcome = {"ok": False, "label": name, "summary": f"工具执行异常：{exc}", "data": {"error": str(exc)}}
            elapsed_ms = int((perf_counter() - t0) * 1000)
            entry = {
                "name": name,
                "label": str(outcome.get("label") or name),
                "arguments": args,
                "summary": str(outcome.get("summary") or ""),
                "ok": bool(outcome.get("ok", True)),
                "elapsed_ms": elapsed_ms,
            }
            with self._trace_lock:
                self.tool_trace.append(entry)
            self._emit({"type": "tool_end", **entry})
            payload_text = json.dumps(outcome.get("data"), ensure_ascii=False, default=str)
            return 200, {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "content": [{"type": "text", "text": payload_text}],
                    "isError": not bool(outcome.get("ok", True)),
                },
            }

        return 200, {
            "jsonrpc": "2.0",
            "id": mid,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def start(self) -> "McpToolBridge":
        bridge = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                if not bridge._check_auth(self.headers.get("Authorization")):
                    self.send_response(401)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(405)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_DELETE(self) -> None:
                if not bridge._check_auth(self.headers.get("Authorization")):
                    self.send_response(401)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                if not bridge._check_auth(self.headers.get("Authorization")):
                    self.send_response(401)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                    payload = json.loads(raw)
                except Exception as exc:
                    err = json.dumps({
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {exc}"},
                    }).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                if isinstance(payload, list):
                    responses = []
                    for item in payload:
                        if isinstance(item, dict):
                            _, res = bridge._handle_rpc(item)
                            if res is not None:
                                responses.append(res)
                    if not responses:
                        self.send_response(202)
                        self.send_header("Mcp-Session-Id", bridge._session_id)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    body = json.dumps(responses, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Mcp-Session-Id", bridge._session_id)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                status, res = bridge._handle_rpc(payload if isinstance(payload, dict) else {})
                if res is None:
                    self.send_response(status)
                    self.send_header("Mcp-Session-Id", bridge._session_id)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                body = json.dumps(res, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Mcp-Session-Id", bridge._session_id)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.daemon_threads = True
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, name="ballast-mcp-bridge", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        srv = self._server
        self._server = None
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def __enter__(self) -> "McpToolBridge":
        return self.start()

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp"

    @property
    def allowed_tools(self) -> list[str]:
        if self.client == "antigravity":
            return [f"mcp({self.server_name}/*)"]
        return [f"mcp__{self.server_name}__{t['name']}" for t in self._mcp_tools]

    def mcp_config_dict(self) -> dict[str, Any]:
        headers = {"Authorization": self._token}
        if self.client == "antigravity":
            server_entry: dict[str, Any] = {
                "serverUrl": self.url,
                "headers": headers,
                "tools": {t["name"]: {"eager": True} for t in self._mcp_tools},
            }
        else:
            server_entry = {"type": "http", "url": self.url, "headers": headers}
        return {"mcpServers": {self.server_name: server_entry}}

    def mcp_config_json(self) -> str:
        return json.dumps(self.mcp_config_dict(), ensure_ascii=False)
