# -*- coding: utf-8 -*-
"""回归测试：
1. `fetch_market_snapshots(..., as_of=day)` 与 `hk_paper._default_ah30_plan` 跨日补跑不撞次日行情；
2. `antigravity_cli._run_agy_once` 遇到 stdin BrokenPipeError 时封装为可重试/可降级的 AntigravityCliError。
"""
from __future__ import annotations

import io
import unittest
from datetime import date
from unittest.mock import patch

from invest.modules.portfolio.rebalance_diff import fetch_market_snapshots
from invest.modules.research import antigravity_cli, claude_code_cli, llm
from invest.modules.simulation.hk_paper import _default_ah30_plan


class TestHkCatchupAndAgyBrokenPipe(unittest.TestCase):
    def test_fetch_market_snapshots_as_of_respects_historical_day(self) -> None:
        target = date(2026, 12, 24)
        snaps, market_day = fetch_market_snapshots(["513500", "513100", "510300"], as_of=target)
        self.assertEqual(market_day, "2026-12-24")
        for code in ("513500", "513100", "510300"):
            self.assertIn(code, snaps)
            self.assertEqual(snaps[code]["price_date"], "2026-12-24")
            if snaps[code].get("nav_date"):
                self.assertLessEqual(snaps[code]["nav_date"], "2026-12-24")
            if snaps[code].get("iopv_date"):
                self.assertLessEqual(snaps[code]["iopv_date"], "2026-12-24")

    def test_default_ah30_plan_catchup_day_succeeds(self) -> None:
        plan = _default_ah30_plan(date(2026, 12, 24), 1_000_000.0)
        self.assertTrue(plan["date"])
        self.assertIsInstance(plan["funds"], dict)
        self.assertIsInstance(plan["stocks"], dict)

    def test_antigravity_cli_broken_pipe_wraps_as_retryable_error(self) -> None:
        class _BrokenStdin:
            closed = False

            def write(self, _data: str) -> int:
                raise BrokenPipeError(32, "Broken pipe")

            def flush(self) -> None:
                raise BrokenPipeError(32, "Broken pipe")

            def close(self) -> None:
                self.closed = True

        class _FakeProc:
            returncode = 1
            pid = 0

            def __init__(self) -> None:
                self.stdin = _BrokenStdin()
                self.stdout = io.StringIO("")
                self.stderr = io.StringIO("simulated early exit on stderr\n")

            def poll(self) -> int:
                return 1

            def wait(self, timeout: float | None = None) -> int:
                return 1

        with patch("invest.modules.research.antigravity_cli.subprocess.Popen", return_value=_FakeProc()):
            with self.assertRaises(antigravity_cli.AntigravityCliError) as ctx:
                antigravity_cli._run_agy_once(
                    binary="agy.exe",
                    model_arg="gemini-4-neon",
                    prompt="hello",
                    timeout=30,
                    json_schema=None,
                    tools=None,
                    executor=None,
                    images_dir=None,
                    has_images=False,
                    resume_session_id=None,
                    on_event=None,
                )

        err = ctx.exception
        self.assertEqual(err.code, "broken_pipe")
        self.assertTrue(err.retryable)
        self.assertIn("simulated early exit on stderr", str(err))
        self.assertIsNotNone(llm._fallback_reason(err))

    def test_claude_code_cli_broken_pipe_wraps_as_retryable_error(self) -> None:
        class _BrokenStdin:
            closed = False

            def write(self, _data: str) -> int:
                raise BrokenPipeError(32, "Broken pipe")

            def flush(self) -> None:
                raise BrokenPipeError(32, "Broken pipe")

            def close(self) -> None:
                self.closed = True

        class _FakeProc:
            returncode = 1
            pid = 0

            def __init__(self) -> None:
                self.stdin = _BrokenStdin()
                self.stdout = io.StringIO("")
                self.stderr = io.StringIO("claude stderr early exit\n")

            def poll(self) -> int:
                return 1

            def wait(self, timeout: float | None = None) -> int:
                return 1

        with patch("invest.modules.research.claude_code_cli.resolve_binary", return_value="claude.exe"):
            with patch("invest.modules.research.claude_code_cli.subprocess.Popen", return_value=_FakeProc()):
                with self.assertRaises(claude_code_cli.ClaudeCodeCliError) as ctx:
                    claude_code_cli.post_chat(
                        {"id": "claude_code", "name": "Claude Code", "cli_binary": "claude.exe"},
                        "claude-sonnet-4-6",
                        [{"role": "user", "content": "hello"}],
                        opts={"timeout": 30},
                    )

        err = ctx.exception
        self.assertEqual(err.code, "broken_pipe")
        self.assertTrue(err.retryable)
        self.assertIn("claude stderr early exit", str(err))
        self.assertIsNotNone(llm._fallback_reason(err))


if __name__ == "__main__":
    unittest.main()
