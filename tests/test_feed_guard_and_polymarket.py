"""Unit tests for feed_guard (freshness propagation, cooldowns, US DST session states) and polymarket_macro."""
from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import patch

from invest.modules.data import feed_guard as fg
from invest.modules.data import polymarket_macro as pm


class TestFeedGuardAndPolymarket(unittest.TestCase):
    def test_recursive_freshness_propagates_partial_staleness(self):
        now = datetime(2026, 12, 25, 16, 0, tzinfo=timezone.utc)
        payload = {
            "components": {
                "fresh_source": {"updated_at": "2026-12-25T15:30:00Z", "max_age_seconds": 3600},
                "stale_source": {"updated_at": "2026-12-20T15:30:00Z", "max_age_seconds": 3600},
            }
        }
        out = fg.decorate_payload_freshness(payload, now=now)
        self.assertTrue(out["stale"])
        self.assertTrue(out["available"])
        self.assertEqual(out["stale_components"], ["stale_source"])
        self.assertFalse(out["components"]["fresh_source"]["stale"])
        self.assertTrue(out["components"]["stale_source"]["stale"])
        self.assertFalse(out["components"]["stale_source"]["available"])

    def test_provider_and_symbol_cooldown_guard(self):
        guard = fg.FeedCooldownGuard(
            rate_limit_cooldown_s=60.0,
            error_cooldown_s=20.0,
            symbol_base_cooldown_s=100.0,
            symbol_max_cooldown_s=500.0,
        )
        t0 = 1000.0
        guard.trip_provider("sina", 60.0, "HTTP 429", now=t0)
        self.assertAlmostEqual(guard.provider_cooldown_remaining("sina", now=t0 + 10.0), 50.0)
        self.assertEqual(guard.provider_cooldown_remaining("sina", now=t0 + 61.0), 0.0)

        c1 = guard.record_symbol_failure("tencent", "us.BAD", now=t0)
        self.assertEqual(c1, 1)
        self.assertAlmostEqual(guard.symbol_cooldown_remaining("tencent", "us.BAD", now=t0), 100.0)
        c2 = guard.record_symbol_failure("tencent", "us.BAD", now=t0)
        self.assertEqual(c2, 2)
        self.assertAlmostEqual(guard.symbol_cooldown_remaining("tencent", "us.BAD", now=t0), 200.0)
        guard.clear_symbol_failure("tencent", "us.BAD")
        self.assertEqual(guard.symbol_cooldown_remaining("tencent", "us.BAD", now=t0), 0.0)

    def test_us_eastern_dst_three_state_freshness(self):
        # Summer EDT (UTC-4): 2026-07-15 15:00 UTC == 11:00 EDT (US market OPEN)
        summer_open = datetime(2026, 7, 15, 15, 0, tzinfo=timezone.utc)
        self.assertTrue(fg.is_us_market_open(summer_open))
        st_live = fg.classify_us_quote_freshness(datetime(2026, 7, 15, 14, 55, tzinfo=timezone.utc), now_utc=summer_open)
        self.assertEqual(st_live["state"], "intraday")
        self.assertFalse(st_live["stale"])

        st_frozen = fg.classify_us_quote_freshness(datetime(2026, 7, 15, 14, 0, tzinfo=timezone.utc), now_utc=summer_open)
        self.assertEqual(st_frozen["state"], "stale")
        self.assertTrue(st_frozen["stale"])

        # Winter EST (UTC-5): 2026-12-23 21:30 UTC == 16:30 EST (after 16:00 close!)
        winter_after = datetime(2026, 12, 23, 21, 30, tzinfo=timezone.utc)
        self.assertFalse(fg.is_us_market_open(winter_after))
        self.assertEqual(fg.last_closed_us_session_date(winter_after), date(2026, 12, 23))
        st_close = fg.classify_us_quote_freshness(date(2026, 12, 23), now_utc=winter_after)
        self.assertEqual(st_close["state"], "session_close")
        self.assertFalse(st_close["stale"])

        st_old = fg.classify_us_quote_freshness(date(2026, 12, 10), now_utc=winter_after)
        self.assertEqual(st_old["state"], "stale")
        self.assertTrue(st_old["stale"])

    def test_polymarket_validation_expected_cuts_and_evergreen_selection(self):
        self.assertTrue(pm.is_valid_probability(0.0))
        self.assertTrue(pm.is_valid_probability("0.885"))
        self.assertFalse(pm.is_valid_probability(1.5e73))
        self.assertFalse(pm.is_valid_probability(-0.01))
        self.assertFalse(pm.is_valid_probability(True))

        buckets = [
            {"label": "0", "prob": 0.50},
            {"label": "1", "prob": 0.30},
            {"label": "2", "prob": 0.20},
        ]
        self.assertAlmostEqual(pm._expected_cuts_from_buckets(buckets), 0.70, places=2)

        today = date(2026, 12, 25)
        evs = [
            {"slug": "cuts-2026", "title": "How many Fed rate cuts in 2026?", "endDate": "2027-01-01", "liquidity": 3_000_000, "volume24hr": 3000},
            {"slug": "cuts-2027", "title": "How many Fed rate cuts in 2027?", "endDate": "2028-01-01", "liquidity": 1_000_000, "volume24hr": 17000},
        ]
        picked = pm._pick_best_event(evs, lambda e: "how many fed rate cuts" in e["title"].lower(), today, min_days_ahead=14)
        self.assertEqual(picked["slug"], "cuts-2027")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "latest.json"
            p.write_text(json.dumps({"available": True, "fetched_at_utc": "2026-12-20T00:00:00Z", "regime_label": "ok"}), encoding="utf-8")
            with patch.object(pm, "POLY_LATEST_JSON", p):
                loaded = pm.load_polymarket_macro_radar(now_utc=datetime(2026, 12, 25, 16, 0, tzinfo=timezone.utc))
                self.assertTrue(loaded["stale"])
                self.assertEqual(loaded["level"], "warn")


if __name__ == "__main__":
    unittest.main()
