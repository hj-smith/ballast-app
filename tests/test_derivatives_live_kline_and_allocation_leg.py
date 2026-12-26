"""衍生品实时行情、交互 K 线、前向逐日模拟账本与跨资产配置衍生品腿一致性测试。"""
from __future__ import annotations

from datetime import date
from unittest.mock import patch

from fastapi.testclient import TestClient

from invest.app.server import app
from invest.modules.allocation import cta_futures_roll as cfr
from invest.modules.data import derivatives_live as dl
from invest.modules.simulation import derivatives_paper as dp


def test_sina_code_mapping_and_parsing() -> None:
    assert dl.to_sina_code("IC2706") == "CFF_RE_IC2706"
    assert dl.to_sina_code("T2703") == "CFF_RE_T2703"
    assert dl.to_sina_code("TL2703") == "CFF_RE_TL2703"
    assert dl.to_sina_code("TA2705") == "nf_TA2705"
    assert dl.to_sina_code("MA2705") == "nf_MA2705"
    assert dl.to_sina_code("sh000300") == "sh000300"

    cffex_parts = [""] * 50
    cffex_parts[0], cffex_parts[1], cffex_parts[2], cffex_parts[3] = "6250", "6330", "6160", "6180"
    cffex_parts[4], cffex_parts[6] = "76902", "150389"
    cffex_parts[13], cffex_parts[14] = "6200", "6240"
    cffex_parts[36], cffex_parts[37], cffex_parts[49] = "2026-12-25", "15:00:00", "中证500期指"
    rec = dl._parse_sina_record("CFF_RE_IC2703", ",".join(cffex_parts), "IC2703")
    assert rec is not None
    assert rec["last"] == 6180.0
    assert rec["open"] == 6250.0
    assert rec["quote_date"] == "2026-12-25"
    assert rec["change_abs"] == -60.0

    nf_parts = [""] * 20
    nf_parts[0], nf_parts[1] = "甲醇2705", "150000"
    nf_parts[2], nf_parts[3], nf_parts[4], nf_parts[5] = "2970", "3005", "2955", "2968"
    nf_parts[8], nf_parts[9], nf_parts[10] = "2982", "2980", "2968"
    nf_parts[13], nf_parts[14], nf_parts[15], nf_parts[17] = "520000", "380000", "CZCE", "2026-12-25"
    rec2 = dl._parse_sina_record("nf_MA2705", ",".join(nf_parts), "MA2705")
    assert rec2 is not None
    assert rec2["last"] == 2982.0
    assert rec2["quote_time"] == "15:00:00"
    assert rec2["quote_date"] == "2026-12-25"


def test_kline_loader_for_cffex_treasury_commodity() -> None:
    for sym in ("IC", "T", "RB"):
        res = dl.load_derivatives_kline(sym, limit=60, include_live=False)
        assert res["bar_count"] > 20
        last_bar = res["bars"][-1]
        assert last_bar["open"] > 0 and last_bar["high"] >= last_bar["low"]
        assert "ma20" in last_bar and "ma60" in last_bar


def test_futures_paper_ledger_and_combined_nav() -> None:
    step = dp.step_derivatives_paper_ledger()
    assert step["ok"] is True
    assert step["account_count"] == 4
    summary = dp.get_futures_paper_summary(
        "fund_bg_apex_t_cta1x",
        include_live=False,
        spot_ending_nav=3_050_000.0,
        spot_opening_cash=3_000_000.0,
    )
    assert summary is not None
    assert summary["live_safety_mult"] > 1.0
    assert len(summary["position_rows"]) >= 1
    assert summary["combined_with_spot"]["combined_nav"] is not None
    assert isinstance(summary["roll_alerts"], list)
    for pos in summary["position_rows"]:
        assert pos["roll_status"] in ("safe", "roll_soon", "urgent")
        assert isinstance(pos["days_to_roll"], int)


def test_contract_roll_status_and_daily_mtm_schedule() -> None:
    # 1. 商品 4 位合约：RU2701 交割月 2027-01，红线 2026-12-15
    u1 = cfr.contract_roll_status("RU2701", date(2026, 12, 10), kind="commodity")
    assert u1["roll_deadline"] == "2026-12-15"
    assert u1["status"] == "urgent" and u1["need_roll"] is True and u1["days_to_roll"] == 5

    # 2. 商品 3 位郑商所写法：MA705 -> 2027-05，红线 2027-04-15
    u2 = cfr.contract_roll_status("MA705", date(2027, 3, 25), kind="commodity")
    assert u2["delivery_ym"] == "2027-05"
    assert u2["roll_deadline"] == "2027-04-15"
    assert u2["status"] == "roll_soon" and u2["need_roll"] is False

    # 3. 中金所国债 T2703：红线 2027-02-20
    u3 = cfr.contract_roll_status("T2703", date(2026, 12, 26), kind="treasury")
    assert u3["roll_deadline"] == "2027-02-20"
    assert u3["status"] == "safe" and u3["days_to_roll"] == 56

    # 4. 周一（非周四/五）：每日行情与模拟盘逐日盯市照跑，周频 CTA 保持不乱换仓
    mon = date(2026, 12, 28)
    with patch.object(cfr, "refresh_cffex_treasury_futures", return_value={"updated": True}) as m_t, \
         patch.object(cfr, "refresh_commodity_contracts", return_value={"updated": True}) as m_c, \
         patch.object(cfr, "generate_cta_live_signals", return_value={"as_of": "2026-12-28"}) as m_g, \
         patch.object(dp, "step_derivatives_paper_ledger", return_value={"ok": True, "account_count": 4}) as m_p:
        res = cfr.refresh_derivatives_and_cta_signals(mon)
        assert m_t.called and m_c.called and m_p.called
        assert res["derivatives_paper"]["ok"] is True
        if cfr.CTA_LIVE_JSON.is_file():
            # 12-25 到 12-28 相差 3 天 (<4) 且当前合约均距交割月充裕，CTA 信号不应在周一误重算
            assert not m_g.called
            assert res["cta_signals"].get("skipped") is True

    # 5. 持仓触发临近交割换月红线时，即使在周一也主动重建 CTA 信号
    assert cfr._has_urgent_roll_in_live_doc(
        {"treasury_t_live": {"symbol": "T2701"}, "signals": []},
        date(2026, 12, 15),
    ) is True


def test_derivatives_and_allocation_and_paper_endpoints() -> None:
    client = TestClient(app)

    r_deriv = client.get("/derivatives")
    assert r_deriv.status_code == 200
    assert "deriv-kline-canvas" in r_deriv.text
    assert "futures-paper-box" in r_deriv.text
    assert "deriv-refresh-btn" in r_deriv.text

    r_kl = client.get("/api/derivatives/kline?symbol=IC&limit=60")
    assert r_kl.status_code == 200
    kl_json = r_kl.json()
    assert kl_json["status"] == "OK"
    assert len(kl_json["bars"]) > 20

    r_pl = client.get("/api/derivatives/paper-ledger?scheme=fund_bg_apex_t_cta1x")
    assert r_pl.status_code == 200
    assert r_pl.json()["account"]["scheme_id"] == "fund_bg_apex_t_cta1x"

    r_alloc = client.get("/allocation?scheme=fund_bg_apex_t_cta1x&capital=3000000")
    assert r_alloc.status_code == 200
    assert "allocation-derivatives-leg" in r_alloc.text
    assert "期货账户实划保证金现金（非闲置）" in r_alloc.text
    assert "allocation-derivatives" in r_alloc.text

    r_csv = client.get("/allocation/export.csv?scheme=fund_bg_apex_t_cta1x&capital=3000000")
    assert r_csv.status_code == 200
    assert "衍生品期货" in r_csv.text

    r_paper = client.get("/paper?port=PORT:fund_bg_apex_t_cta1x")
    assert r_paper.status_code == 200
    assert "futures-paper-detail" in r_paper.text
    assert "现货 + 期货全口径联合净值" in r_paper.text
    assert "换月守卫" in r_paper.text
    assert "盘前风控硬闸机" in r_paper.text

    r_cal = client.get("/calendar")
    assert r_cal.status_code == 200
    assert "全球宏观概率、宽基机构资金与 AI 观点验真" in r_cal.text
    assert "AI 观点到期验真台账" in r_cal.text

    r_dl = client.get("/api/system/data-lake-status")
    assert r_dl.status_code == 200
    dl_j = r_dl.json()
    assert "venvoo_v2_colab" in dl_j and "baostock_5m" in dl_j and "backup_115" in dl_j

    r_ov = client.post("/api/derivatives/option-overlay", json={
        "underlying_code": "510300", "position_value": 500000, "otm_call_pct": 0.05, "otm_put_pct": 0.08, "days": 30,
    })
    assert r_ov.status_code == 200
    assert r_ov.json()["recommended_contracts"] >= 1
    assert client.post("/api/m/derivatives/option-overlay", json={}).status_code == 401


def test_data_lake_monitor_stall_and_unexpected_stop_alerts() -> None:
    from invest.modules.jobs import data_lake_monitor as dlm

    with patch.object(dlm, "_scheduled_task_states", return_value={
        "BallastVenvooV2Colab": "Running",
        "BallastBaostock5mBackfill": "Ready",
        "BallastBackup115Sync": "Ready",
        "BallastDataLakeDaily": "Ready",
    }), patch.object(dlm, "_file_age_minutes", return_value=45.0):
        res = dlm.inspect_data_lake_workers(update_auto_heal=False)
        assert res["ok"] is False
        assert res["venvoo_v2_colab"]["status"] == "stalled"
        assert res["baostock_5m"]["status"] == "stopped_unexpected"
        assert any("BallastVenvooV2Colab" in a for a in res["alerts"])
        assert any("BallastBaostock5mBackfill" in a for a in res["alerts"])
