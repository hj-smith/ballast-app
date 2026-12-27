"""手机 App 高级模式（连接电脑）：设备配对与只读 JSON 接口。

- 配对码只在台式机本机生成（`手机配对.py`），写进 `数据/手机配对.json`；手机扫码后用码换设备令牌。
- 电脑只存令牌的 SHA-256；手机每个请求带 `Authorization: Bearer <令牌>`。
- `/api/m/*` 全部要求设备令牌：公网入口 `https://47.100.48.178/invest/` 不做登录拦截，鉴权在这里。
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import secrets
import socket
import time
import uuid
from datetime import date, datetime
from decimal import Decimal

import numpy as np
from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel

from invest.app import kit
from invest.platform.runtime.paths import DATA_ROOT

router = APIRouter()
PAIR_FILE = DATA_ROOT / "手机配对.json"
CODE_TTL_SECONDS = 10 * 60
FAILURE_WINDOW_SECONDS = 60
MAX_FAILURES = 10
_failures: list[float] = []


# ---------- 配对状态（一个 JSON 文件：设备列表 + 未用的配对码） ----------

def _read() -> dict:
    if not PAIR_FILE.exists():
        return {"devices": [], "codes": {}}
    state = json.loads(PAIR_FILE.read_text(encoding="utf-8"))
    state.setdefault("devices", [])
    state.setdefault("codes", {})
    return state


def _write(state: dict) -> None:
    PAIR_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = PAIR_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(PAIR_FILE)


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_code() -> dict:
    """生成 6 位一次性配对码（10 分钟有效）；台式机本机脚本调用。"""
    state = _read()
    now = time.time()
    state["codes"] = {c: exp for c, exp in state["codes"].items() if exp > now}
    code = f"{secrets.randbelow(1_000_000):06d}"
    state["codes"][code] = now + CODE_TTL_SECONDS
    _write(state)
    return {"code": code, "expires_at": datetime.fromtimestamp(now + CODE_TTL_SECONDS, kit.BJ).isoformat()}


def server_name() -> str:
    return socket.gethostname()


class ExchangeBody(BaseModel):
    code: str
    deviceName: str = "手机"
    platform: str = ""


@router.post("/api/device-pair/exchange")
def exchange(body: ExchangeBody):
    now = time.time()
    _failures[:] = [t for t in _failures if t > now - FAILURE_WINDOW_SECONDS]
    if len(_failures) >= MAX_FAILURES:
        raise HTTPException(429, "配对尝试过于频繁，请 1 分钟后再试")
    state = _read()
    expires = state["codes"].get(body.code.strip())
    if not expires or expires <= now:
        _failures.append(now)
        raise HTTPException(401, "配对码无效或已过期，请在电脑上重新生成")
    token = secrets.token_urlsafe(32)
    device = {"id": str(uuid.uuid4()), "name": body.deviceName.strip() or "手机", "platform": body.platform,
              "token_hash": _hash(token), "created_at": datetime.now(kit.BJ).isoformat(timespec="seconds")}
    state["devices"].append(device)
    del state["codes"][body.code.strip()]
    _write(state)
    return {"deviceId": device["id"], "token": token, "serverName": server_name(), "protocolVersion": "1"}


_last_used: dict[str, str] = {}


def device_from_request(request: Request) -> dict:
    header = request.headers.get("authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else ""
    if not token:
        raise HTTPException(401, "这台手机还没有配对，请在 App 里扫码配对")
    digest = _hash(token)
    for device in _read()["devices"]:
        if not device.get("revoked_at") and hmac.compare_digest(device["token_hash"], digest):
            _last_used[device["id"]] = datetime.now(kit.BJ).isoformat(timespec="seconds")
            return device
    raise HTTPException(401, "配对已失效（可能已在电脑上撤销），请重新扫码配对")


def _public(device: dict) -> dict:
    out = {k: v for k, v in device.items() if k != "token_hash"}
    out["last_used_at"] = _last_used.get(device["id"], device.get("last_used_at"))
    return out


@router.get("/api/device-pair/ping")
def ping(device: dict = Depends(device_from_request)):
    return {"ok": True, "serverName": server_name(), "device": _public(device),
            "time": datetime.now(kit.BJ).isoformat(timespec="seconds")}


@router.get("/api/m/devices")
def devices(device: dict = Depends(device_from_request)):
    return {"self": device["id"], "devices": [_public(d) for d in _read()["devices"]]}


@router.post("/api/m/devices/{device_id}/revoke")
def revoke(device_id: str, device: dict = Depends(device_from_request)):
    state = _read()
    for d in state["devices"]:
        if d["id"] == device_id and not d.get("revoked_at"):
            d["revoked_at"] = datetime.now(kit.BJ).isoformat(timespec="seconds")
    _write(state)
    return {"ok": True}


@router.post("/api/m/pair-code")
def pair_code(device: dict = Depends(device_from_request)):
    """已配对的设备可以给另一台设备生成配对码（比如换手机）。"""
    return create_code()


# ---------- 电脑版 / 网页里的「手机连接」页：生成配对二维码、看已连手机、断开 ----------

PUBLIC_URL = "https://47.100.48.178/invest"
NAV = [dict(group='设置', title='手机连接', path='/phone', section='phone', order=85,
            icon='<rect x="4.5" y="1.5" width="7" height="13" rx="1.5"/><path d="M7 12.5h2"/>')]


def _qr_svg(code: str) -> str:
    """二维码装一个网址：App 里扫直接配对；系统相机 / 微信扫会打开 /pair 落地页，再一键跳进 App。"""
    import segno
    return segno.make(f"{PUBLIC_URL}/pair?code={code}", error="m").svg_inline(scale=8, dark="#17212b", light="#ffffff")


@router.get("/pair", response_class=HTMLResponse)
def pair_landing(code: str = ""):
    """手机系统相机扫码后打开的页面（公网可达、不需登录）：自动唤起 App，唤不起就显示配对码手动填。"""
    import html as _html
    from urllib.parse import quote as _quote

    clean_code = "".join(ch for ch in (code or "").strip() if ch.isalnum() or ch in "-_")
    safe_code = _html.escape(clean_code)
    deep = f"ballast://pair?code={_quote(clean_code)}&url={_quote(PUBLIC_URL, safe=':/')}"
    safe_deep = _html.escape(deep, quote=True)
    js_deep = json.dumps(deep)
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>连接 Ballast</title>
<style>body{{margin:0;font:16px/1.6 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;background:#f5f6f8;color:#1e2228}}
.w{{max-width:420px;margin:0 auto;padding:40px 20px}}h1{{font-size:22px;margin:0 0 6px}}p{{color:#4d535c;margin:6px 0}}
.code{{font:600 40px/1.2 ui-monospace,Menlo,monospace;letter-spacing:8px;background:#fff;border:1px solid #d9dde3;border-radius:12px;padding:16px;text-align:center;margin:20px 0}}
a.b{{display:block;text-align:center;background:#1f5f8b;color:#fff;text-decoration:none;border-radius:12px;padding:14px;font-weight:600;margin:16px 0}}
.n{{font-size:14px;color:#858b95}}</style></head><body><div class="w">
<h1>连接电脑上的 Ballast</h1><p>点下面的按钮打开 Ballast App，会自动完成配对。</p>
<a class="b" href="{safe_deep}">在 Ballast App 里打开</a>
<p>打不开时（比如在微信里扫的），打开 Ballast → 右上角齿轮（旧版是「更多」）→「扫码连接电脑」，在下面手动填这个配对码：</p>
<div class="code">{safe_code}</div>
<p class="n">电脑地址：{_html.escape(PUBLIC_URL)}　·　配对码 10 分钟内有效，用一次作废。</p>
</div><script>setTimeout(function(){{location.href={js_deep}}},300)</script></body></html>"""


@router.get("/phone", response_class=HTMLResponse)
def phone_page(request: Request, account: str = "", new: int = 0):
    state = _read()
    pair = None
    if new:
        code = create_code()
        pair = {"code": code["code"], "expires": code["expires_at"][11:16], "svg": _qr_svg(code["code"])}
    devices = [_public(d) for d in reversed(state["devices"])]
    return kit.page(request, "phone.html", account, pair=pair, devices=devices, public_url=PUBLIC_URL,
                    server=server_name())


@router.post("/phone/revoke/{device_id}")
def phone_revoke(device_id: str, account: str = Form("")):
    state = _read()
    for d in state["devices"]:
        if d["id"] == device_id and not d.get("revoked_at"):
            d["revoked_at"] = datetime.now(kit.BJ).isoformat(timespec="seconds")
    _write(state)
    return RedirectResponse(kit.page_url("/phone", account=account), status_code=303)


# ---------- 只读数据 ----------

def _plain(obj):
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    return obj


@router.get("/api/m/today")
def today(device: dict = Depends(device_from_request)):
    from invest.app import server
    from invest.modules.simulation import hk_paper, portfolio_paper as pp

    status = server._data_status()
    research = status.get("research") or {}
    ports = pp.list_portfolios()
    hk_ports = hk_paper.list_hk_portfolios()
    anchor = next((p for p in ports if p.get("is_default")), ports[0] if ports else None)
    return _plain({
        "server_time": datetime.now(kit.BJ).isoformat(timespec="seconds"),
        "market": server._market(),
        "data": {
            "expected_day": status.get("expected_day"),
            "bars_last": status.get("bars_last"),
            "scan_last": status.get("scan_last"),
            "job_date": status.get("job_date"),
            "job_status_label": status.get("job_status_label"),
            "alerts": status.get("health_alerts") or [],
            "lagging": [w for w in status.get("watermarks") or [] if w.get("alert")],
        },
        "research": {
            "day": research.get("day"),
            "finished_at": research.get("finished_at"),
            "steps": status.get("research_steps") or [],
        },
        "paper": {
            "summary": server._paper_summary(),
            "coverage": pp.allocation_coverage(ports),
            "anchor": anchor,
            "hk_portfolios": hk_ports,
            "portfolios": [{k: p.get(k) for k in ("account_id", "name", "category", "unit_nav", "total_return",
                                                    "rebalance_rule", "pending_count", "next_exec_day", "waiting_signal", "waiting_codes", "status",
                                                    "ending_nav", "current_day", "position_count", "position_ratio", "is_default",
                                                    "valuation_day", "previous_day", "observation_start", "observation_days",
                                                    "daily_return", "daily_pnl", "observation_return", "observation_pnl",
                                                    "is_live_quote", "live_quote_time",
                                                    "max_drawdown", "current_drawdown", "ret_5d", "ret_20d",
                                                    "win_rate", "annual_vol", "sharpe", "return_over_dd", "excess_return",
                                                    "replay_count", "total_pnl", "total_fees",
                                                    "intraday_day", "unsettled_count", "unsettled_fees")}
                           for p in ports],
        },
        "metrics": server._home_metrics(),
        "accounts": server._accounts(),
    })


@router.get("/api/m/candidates")
def candidates(device: dict = Depends(device_from_request)):
    from invest.app import server

    day, groups, _ = server._scan_candidates()
    keep = ("code", "name", "close", "chg", "amount", "rank", "score", "industry", "rating")
    return _plain({
        "day": day,
        "groups": [{"rule": g["rule"], "label": g["label"], "tier": g["group_tier"], "source": g.get("source"),
                    "evidence": g.get("evidence"), "risk": g.get("risk"), "hit_count": g.get("hit_count"),
                    "rows": [{k: r.get(k) for k in keep} | {"review": (r.get("review") or {}).get("summary")}
                             for r in g.get("rows") or []]}
                   for g in groups],
    })


@router.get("/api/m/paper/{account_id}")
def paper_detail(account_id: str, device: dict = Depends(device_from_request), separate_reviews: bool = False):
    from invest.modules.allocation import engine as alloc
    from invest.modules.screening import alpha_rules
    from invest.modules.simulation import portfolio_paper as pp

    detail = pp.portfolio_detail(account_id)
    if detail is None:
        raise HTTPException(404, f"没有这套模拟盘：{account_id}")
    acct = detail.get("account") or {}
    kind = acct.get("strategy_kind")
    ref = acct.get("strategy_ref")
    strategy_info = None
    if kind == "allocation" and ref in alloc.SCHEMES:
        sc = alloc.SCHEMES[ref]
        strategy_info = {
            "name": sc.get("name"),
            "category": sc.get("category"),
            "style": sc.get("style"),
            "desc": sc.get("desc"),
            "forward_expect": sc.get("forward_expect"),
            "raw_note": sc.get("raw_note"),
        }
    elif kind == "alpha_rule" and ref in alpha_rules.ALPHA_RULES:
        rl = alpha_rules.ALPHA_RULES[ref]
        strategy_info = {
            "name": rl.get("name"),
            "category": "实证选股单规则",
            "style": rl.get("style") or "基本面选股",
            "desc": rl.get("desc") or rl.get("logic") or rl.get("evidence"),
            "forward_expect": rl.get("evidence"),
            "raw_note": rl.get("risk"),
        }
    elif kind == "five_core":
        strategy_info = {
            "name": "五项基本面等权纯股组合",
            "category": "核心合成",
            "style": "五条冻结基本面规则等权合成",
            "desc": "将中大盘低波、低换手现金红利、持续红利低波、毛利质量低应计与 F 分深度价值五条 11 年全周期正收益规则按规则权重穿透合并，作为跨资产配置中的 A 股进攻核心纯股对照。",
            "forward_expect": None,
            "raw_note": None,
        }
    elif kind == "nn_shadow":
        strategy_info = {
            "name": "三小神经网络 12 个月前向影子盘",
            "category": "影子盘观察",
            "style": "机器学习前向影子观察",
            "desc": "3 组神经网络共同评分，按纯排名选 25 只。持仓回测按月使用该规则，固定 100 万元起投。多年度研究的留任版给上月目标加分，不能和模拟盘拼接。",
            "forward_expect": None,
            "raw_note": None,
        }
    elif kind == "ai_stock_shadow":
        _AI_SHADOW_DESC = {
            "ai_deep_v2_stock": ("三小神经 v2 去微盘中大盘纯股（30股前向）", "去除微盘壳股后的 3 组神经网络等权 Top 30 纯股前向对照，每 20 个交易日轮换。"),
            "ai_v4_km_stock": ("四代Kronos双核+牛市Beta纯股（30股前向）", "52 特征 Kronos 嵌入 + 完整 MASTER + TabICLv2 + 四支柱融合等权 Top 30 纯股前向对照，每 20 个交易日轮换。"),
            "alpha_max_valboom_stock": ("ValBoom_Eq3 景气估值共振纯股（20股前向）", "AI6 + TabICL + 四支柱 + 行业景气估值共振等权 Top 20 纯股前向对照（单行业≤4），每 20 个交易日轮换。"),
            "jepa_pa_v2_nn_stock": ("纯自研三架构 JEPA 世界模型纯股（12股前向）", "100% 纯自研三架构 JEPA 神经世界模型（ResGate/WaveNet/TabM + 20 日价格行为 K 线张量 + 防坍塌几何约束，零树/零老模/零外部大模型）等权 Top 12 纯股前向对照，每 20 个交易日轮换。"),
            "jepa_pa_v2_tree_stock": ("纯自研 70F 价格行为+现金回收树纯股（12股前向）", "100% 纯自研 70 维价格行为+企业现金回收非线性树双头（零老模/零外部大模型）等权 Top 12 纯股前向对照，每 20 个交易日轮换。"),
        }
        nm, ds = _AI_SHADOW_DESC.get(ref, (acct.get("name") or ref, "纯 A 股选股前向模拟盘对照。"))
        strategy_info = {
            "name": nm,
            "category": "纯股前向对照",
            "style": "纯 A 股 100% 满仓轮动",
            "desc": ds,
            "forward_expect": None,
            "raw_note": None,
        }
    payload = {k: detail.get(k) for k in ("account", "ending_nav", "cash", "market_value", "total_return",
                                          "position_ratio", "holdings", "pending_orders", "pending_estimates", "recent_fills",
                                          "nav_series", "receivable_cash", "dividends", "dividend_income", "pnl_by_security",
                                          "intraday_day", "unsettled_count", "unsettled_fees", "valuation_day", "previous_day",
                                          "daily_return", "daily_pnl", "total_pnl", "total_fees", "replay_count",
                                          "is_live_quote", "live_quote_time",
                                          "observation_return", "observation_pnl", "observation_days", "observation_start",
                                          "observation_series", "observation_benchmark_return", "benchmark_start",
                                          "floating_pnl", "other_pnl", "min5_pnl", "backtest_cost_pnl", "nn_stale_warning",
                                          "nn_meta", "small_cap_return", "small_cap_start")}
    auction = detail.get("nn_auction_warning") or ""
    review = detail.get("premium_review") or ""
    if separate_reviews:
        payload.update(nn_auction_warning=auction, premium_review=review)
    else:
        notice = " ".join(filter(None, (payload["nn_stale_warning"], auction)))
        payload["nn_stale_warning"] = "\n".join(filter(None, (notice, review)))
    payload["strategy_info"] = strategy_info
    payload["rebalance_rule"] = pp.rebalance_label(acct) if "rebalance_days" in acct else pp.scheme_rule(ref)
    if kind == "allocation" and (
        ref in alloc.fund_portfolios.APEX_CTA_SPECS
        or ref == alloc.fund_portfolios.VANGUARD_FUT15
    ):
        from invest.modules.simulation import derivatives_paper as dp

        payload["futures_paper"] = dp.get_futures_paper_summary(
            ref,
            spot_ending_nav=detail.get("ending_nav"),
            spot_opening_cash=acct.get("opening_cash"),
        )
    return _plain(payload)


@router.get("/api/m/search")
def search(q: str = "", device: dict = Depends(device_from_request)):
    return _plain(kit.search_securities(q) if q.strip() else [])


@router.get("/api/m/stock/{code}")
def stock(code: str, days: int = 250, device: dict = Depends(device_from_request)):
    sec = kit.find_security(code)
    if sec is None:
        raise HTTPException(404, f"未找到证券 {code}")
    adjust = "none" if sec["instrument_type"] in kit.LISTED_FUND_DAILY else "qfq"
    bars = kit.cached(("bars", sec["security_id"], adjust), 300,
                      lambda: kit.daily_bars(sec["security_id"], adjust=adjust)).tail(days)
    cols = [c for c in ("trading_date", "open", "high", "low", "close", "volume", "amount") if c in bars.columns]
    return _plain({
        "security": {k: sec.get(k) for k in ("security_id", "code", "name", "instrument_type", "exchange")},
        "bars": bars[cols].to_dict("records"),
    })
