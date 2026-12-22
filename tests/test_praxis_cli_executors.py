import json
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

from invest.modules.research import antigravity_cli, cli_sessions, llm
from invest.modules.research.mcp_tool_bridge import McpToolBridge


class PraxisCliExecutorTest(unittest.TestCase):
    def test_mcp_tool_bridge_auth_list_and_call(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_quote",
                    "description": "Get latest quote",
                    "parameters": {
                        "type": "object",
                        "properties": {"code": {"type": "string"}},
                        "required": ["code"],
                    },
                },
            }
        ]
        events = []

        def executor(name, args):
            return {"ok": True, "label": "查询报价", "summary": f"{args.get('code')} 6.86", "data": {"price": 6.86}}

        with McpToolBridge(tools, executor, client="antigravity", on_event=events.append) as bridge:
            cfg = bridge.mcp_config_dict()
            srv = cfg["mcpServers"]["ballast"]
            url = srv["serverUrl"]
            auth = srv["headers"]["Authorization"]
            self.assertEqual(srv["tools"], {"get_quote": {"eager": True}})

            # Unauthorized request must be rejected with 401
            req_unauth = urllib.request.Request(url, data=b'{"jsonrpc":"2.0","id":1,"method":"ping"}', method="POST")
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req_unauth, timeout=5)
            self.assertEqual(ctx.exception.code, 401)

            def rpc(payload):
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Authorization": auth, "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8")) if resp.status == 200 else None

            st, init_res = rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}})
            self.assertEqual(st, 200)
            self.assertEqual(init_res["result"]["protocolVersion"], "2025-11-25")

            st, _ = rpc({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
            self.assertEqual(st, 202)

            st, list_res = rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            self.assertEqual(st, 200)
            self.assertEqual(list_res["result"]["tools"][0]["name"], "get_quote")

            st, call_res = rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "get_quote", "arguments": {"code": "600398"}}})
            self.assertEqual(st, 200)
            self.assertFalse(call_res["result"]["isError"])
            self.assertIn("6.86", call_res["result"]["content"][0]["text"])
            self.assertEqual(len(bridge.tool_trace), 1)
            self.assertEqual(bridge.tool_trace[0]["label"], "查询报价")
            self.assertEqual([e["type"] for e in events], ["tool_start", "tool_end"])

    def test_antigravity_input_frames_chunking(self):
        short = "hello ballast"
        self.assertEqual(antigravity_cli.antigravity_input_frames(short, budget=100), [short])

        long_text = "海澜之家财报分析" * 30
        frames = antigravity_cli.antigravity_input_frames(long_text, budget=120)
        self.assertGreater(len(frames), 2)
        self.assertIn("1/", frames[0])
        self.assertIn("READY", frames[0])
        self.assertIn("All parts received", frames[-1])

    def test_cli_session_store_prefix_match(self):
        store = cli_sessions.CliSessionStore()
        m1 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q1"}]
        m1_done = m1 + [{"role": "assistant", "content": "a1"}]
        cfg = cli_sessions.hash_cli_config("gemini-4-neon-medium", "sys", [])
        store.set(cli_sessions.CliSessionEntry(
            provider="antigravity",
            key="s1",
            cli_session_id="conv-123",
            model="gemini-4-neon-medium",
            config_hash=cfg,
            message_hashes=cli_sessions.hash_conversation_messages(m1_done),
            updated_at=cli_sessions.now_ts(),
        ))
        m2 = m1_done + [{"role": "user", "content": "q2"}]
        matched = store.match("antigravity", "s1", "gemini-4-neon-medium", cfg, cli_sessions.hash_conversation_messages(m2))
        self.assertIsNotNone(matched)
        self.assertEqual(matched.cli_session_id, "conv-123")
        self.assertEqual(matched.synced_count, 2)

        # Different model or modified history must miss
        self.assertIsNone(store.match("antigravity", "s1", "gemini-4-neon-high", cfg, cli_sessions.hash_conversation_messages(m2)))
        m_changed = [{"role": "system", "content": "sys"}, {"role": "user", "content": "other"}, {"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"}]
        self.assertIsNone(store.match("antigravity", "s1", "gemini-4-neon-medium", cfg, cli_sessions.hash_conversation_messages(m_changed)))

    def test_chat_with_tools_single_dispatch_for_mcp_cli(self):
        fake_provider = {
            "id": "antigravity",
            "name": "Antigravity",
            "base_url": "cli://antigravity",
            "enabled": True,
            "default_timeout": 120,
            "models": ["gemini-4-neon"],
            "model_opts": {"gemini-4-neon": {"tools_enabled": True}},
        }
        fake_reply = {
            "content": "海澜之家当前 6.86 元。",
            "tool_calls": [],
            "tool_trace": [{"name": "get_stock_profile", "label": "查询证券行情与财报", "summary": "600398", "ok": True}],
            "rounds": 2,
            "input_tokens": 1800,
            "output_tokens": 200,
            "reasoning_tokens": None,
            "actual_model": "antigravity/gemini-4-neon-medium",
            "finish_reason": "stop",
            "elapsed_seconds": 8.5,
            "fallback_used": False,
            "fallback_reason": None,
        }
        with patch.object(llm, "raw_chat", return_value=fake_reply) as mock_raw:
            out = llm.chat_with_tools(
                [{"role": "user", "content": "查一下 600398"}],
                "ai_debate",
                [{"type": "function", "function": {"name": "get_stock_profile", "description": "", "parameters": {}}}],
                lambda n, a: {"ok": True, "data": {}},
                provider_model=(fake_provider, "gemini-4-neon"),
                session_key="unit-test",
            )
        mock_raw.assert_called_once()
        self.assertEqual(out["content"], "海澜之家当前 6.86 元。")
        self.assertEqual(len(out["tool_trace"]), 1)
        self.assertEqual(mock_raw.call_args.kwargs["session_key"], "unit-test")

    def test_normalize_json_schema_response_dedup_repeated_lines(self):
        one = '{"rating":"值得买","confidence":"中","reasons":["盈利强"],"risk":"估值波动","holding_days":15,"stop":"跌破均线","refs":[]}'
        repeated = "\n".join([one, one, one, one])
        norm = antigravity_cli._normalize_json_schema_response(repeated)
        self.assertEqual(json.loads(norm)["rating"], "值得买")
        fenced = f"```json\n{one}\n```\n{one}"
        self.assertEqual(json.loads(antigravity_cli._normalize_json_schema_response(fenced))["holding_days"], 15)


if __name__ == "__main__":
    unittest.main()
