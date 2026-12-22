"""多模态视觉模型持仓截图识别（替代脆弱的规则 OCR）。

直接把券商 / 场外基金 / 支付宝 / 银行积存金的持仓截图发给桌面端配置的支持图片的模型
（默认走官方 Antigravity CLI 的 gemini-helium 低思考档，失败时可自动降级至全局备用通道），
返回结构化 JSON 后再对照电脑证券主数据匹配代码、品种与最新价格。
"""
from __future__ import annotations

import base64
import io
import json
import re
from datetime import datetime
from decimal import Decimal, InvalidOperation
from time import perf_counter

from PIL import Image

from invest.app import kit
from invest.modules.data import (
    ensure_convertible_bond, ensure_gold_accum, get_security, lookup_convertible_bond, search_otc_fund,
)
from invest.modules.research import llm
from .staging import BJ, GOLD_WORDS, _snapshot_security, match_security

MAX_IMAGE_WIDTH = 1600

VISION_PROMPT = """你是专业的中国证券与基金持仓截图识别助手。用户发来 1 张或多张来自券商 App（如招商证券、华泰涨乐、东方财富、同花顺、中信证券、雪球、平安证券等）、支付宝/天天基金或银行积存金页面的持仓截图。

请仔细读取截图中的每一条持仓记录，严格只输出一个 JSON 对象，不要有任何额外文字或解释：
{
  "account_hint": "截图顶部或水印看到的券商/平台名（如 招商证券、支付宝），看不到填空字符串",
  "cash": null或数字（可用资金/现金余额，看不到填null）,
  "holdings": [
    {
      "name": "证券或基金完整名称",
      "code": "6位数字代码（如 000651、510300、110011），港美股写原代码，看不到填空字符串",
      "asset_type": "STOCK | ETF | LOF | REIT | FUND | GOLD | OTHER",
      "qty": null或数字（持有数量：A股/ETF按股或份，场外基金按份，积存金按克）,
      "sellable_qty": null或数字（可用数量，看不到填null）,
      "cost_price": null或数字（成本价/持仓成本价/摊薄成本价，看不到填null）,
      "price": null或数字（现价/最新净值/克价，看不到填null）,
      "market_value": null或数字（市值/持有金额，看不到填null）,
      "unrealized_pnl": null或数字（浮动盈亏/持有收益，亏损带负号，看不到填null）
    }
  ]
}

关键规则：
1. 绝对不要把总资产、总市值、总盈亏、合计行、表头行当成一条持仓。
2. 绝对不要把 6 位股票代码误当成持仓数量或价格！券商 App 经常在股票名下方或左侧显示 6 位代码（如 600036），右侧两行分别是「市值/盈亏」「持仓/可用」「现价/成本」，请按列头和逻辑关系（市值 ≈ 持仓 × 现价，盈亏 ≈ (现价 - 成本) × 持仓）交叉确认每一列！
3. 如果发来多张滚动截图，有重复出现的同一只证券请自动合并去重，不要重复输出。
4. 所有数字必须是纯数字（不带逗号、¥、元、股、份、克、% 等符号），亏损用负数。
5. 支付宝/天天基金常见只显示「持有金额」和「持有收益」而不显示份额与成本价：把持有金额填进 market_value，持有收益填进 unrealized_pnl，qty 和 cost_price 填 null 即可。
6. 银行积存金/账户金/黄金积存：asset_type 填 "GOLD"，克数填 qty，金额填 market_value。"""

VISION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["account_hint", "cash", "holdings"],
    "properties": {
        "account_hint": {"type": "string"},
        "cash": {"type": ["number", "null"]},
        "holdings": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "code", "asset_type", "qty", "sellable_qty",
                             "cost_price", "price", "market_value", "unrealized_pnl"],
                "properties": {
                    "name": {"type": "string"},
                    "code": {"type": "string"},
                    "asset_type": {"type": "string", "enum": ["STOCK", "ETF", "LOF", "REIT", "FUND", "GOLD", "OTHER"]},
                    "qty": {"type": ["number", "null"]},
                    "sellable_qty": {"type": ["number", "null"]},
                    "cost_price": {"type": ["number", "null"]},
                    "price": {"type": ["number", "null"]},
                    "market_value": {"type": ["number", "null"]},
                    "unrealized_pnl": {"type": ["number", "null"]},
                },
            },
        },
    },
}


def _prepare_jpeg_data_url(raw_bytes: bytes) -> str:
    """统一转成清晰的 JPEG data URL，限制宽度避免超大原图拖慢请求。"""
    img = Image.open(io.BytesIO(raw_bytes))
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    elif img.mode == "L":
        img = img.convert("RGB")
    if img.width > MAX_IMAGE_WIDTH:
        ratio = MAX_IMAGE_WIDTH / float(img.width)
        img = img.resize((MAX_IMAGE_WIDTH, max(1, int(img.height * ratio))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _to_float(val) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        return float(val) if val == val else None
    text = re.sub(r"[\s,，¥￥元股份克%]", "", str(val).replace("−", "-"))
    if not text:
        return None
    try:
        return float(Decimal(text))
    except InvalidOperation:
        return None


def _extract_json(text: str) -> dict:
    s = (text or "").strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s)
    if m:
        s = m.group(1).strip()
    decoder = json.JSONDecoder()
    pos = 0
    last_obj: dict | None = None
    while True:
        start = s.find("{", pos)
        if start < 0:
            break
        try:
            obj, end = decoder.raw_decode(s, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        if isinstance(obj, dict):
            if "holdings" in obj:
                return obj
            last_obj = obj
        pos = end
    if last_obj is not None:
        return last_obj
    return json.loads(s)


def _pick_vision_target():
    """选支持视觉的模型通道：优先用 vision_import 配置；若配成了纯文本 DeepSeek 则优先挑同服务商的 GPT/Claude/Gemini/Qwen-VL。"""
    p, model = llm.task_target("vision_import")
    lower = model.lower()
    if "deepseek" in lower:
        for candidate in p.get("models") or []:
            cl = candidate.lower()
            if any(k in cl for k in ("gpt-6", "gpt-5", "gpt-4", "claude", "gemini", "vl", "vision", "grok")):
                return p, candidate
    return p, model


def _lookup_security_by_id(sid: str, today) -> dict | None:
    try:
        return _snapshot_security(sid, today, today)
    except LookupError:
        try:
            return get_security(sid, today)
        except LookupError:
            return None


def _match_exchange_by_name_and_price(name: str, asset_type: str, price: float | None, today) -> dict | None:
    """当名称带空格或对应多只同类场内 ETF/股票（如「标普 ETF」）时，结合名称词元与截图现价精确消歧。"""
    clean = re.sub(r"\s+", "", name or "").upper()
    if not clean:
        return None
    tokens = [t for t in re.findall(r"[\u4e00-\u9fff]+|[A-Z0-9]+", (name or "").upper()) if t]
    want_etf = asset_type in ("ETF", "LOF", "REIT") or "ETF" in clean or "LOF" in clean

    import pandas as pd
    from invest.platform.runtime.paths import STD_ROOT
    sec_path = STD_ROOT / "securities" / "securities.parquet"
    if not sec_path.exists():
        return None
    df = pd.read_parquet(sec_path)
    df = df.sort_values("valid_from").drop_duplicates("security_id", keep="last")
    sub = df[df["exchange"].isin(["SSE", "SZSE", "BSE"])].copy()
    if want_etf:
        etf_sub = sub[sub["instrument_type"].isin(["ETF", "LOF", "REIT"])]
        if not etf_sub.empty:
            sub = etf_sub

    names_norm = sub["name"].fillna("").str.replace(r"\s+", "", regex=True).str.upper()
    exact = sub[names_norm == clean]
    if len(exact) == 1:
        return exact.iloc[0].to_dict()

    cands = sub[names_norm.apply(lambda s: all(tok in s for tok in tokens))] if tokens else sub.iloc[0:0]
    if cands.empty and len(clean) >= 2:
        cands = sub[names_norm.str.contains(re.escape(clean), na=False)]
    if cands.empty:
        return None
    if len(cands) == 1:
        return cands.iloc[0].to_dict()

    # 多只候选（如多只标普500ETF）且截图提供了现价：按最近收盘价与截图现价相对误差最小精确消歧
    if price and price > 0:
        import duckdb
        from invest.platform.runtime.paths import STD_ROOT
        sids = cands["security_id"].tolist()
        bar_files = sorted(str(p) for p in (STD_ROOT / "daily_bars").glob("year=*/*.parquet"))[-2:]
        if bar_files:
            with duckdb.connect(config={"threads": 2}) as con:
                px_df = con.execute(
                    """SELECT security_id, close
                       FROM read_parquet(?, union_by_name=true)
                       WHERE security_id IN (SELECT UNNEST(?)) AND close > 0
                       QUALIFY row_number() OVER (PARTITION BY security_id ORDER BY trading_date DESC) = 1""",
                    [bar_files, sids],
                ).df()
            px_map = dict(zip(px_df["security_id"], px_df["close"]))
            best_row = None
            best_err = 999.0
            for _, r in cands.iterrows():
                cl = px_map.get(r["security_id"])
                if cl and cl > 0:
                    err = abs(float(cl) - float(price)) / float(cl)
                    if err < best_err:
                        best_err = err
                        best_row = r.to_dict()
            if best_row is not None and best_err <= 0.12:
                return best_row
    return None


def _match_row(item: dict, today) -> dict:
    """对照电脑证券主数据匹配代码、标准名、资产类型与最新收盘/净值。"""
    name = str(item.get("name") or "").strip()
    raw_code = str(item.get("code") or "").strip()
    code_digits = re.sub(r"\D", "", raw_code)
    code = code_digits.zfill(6) if 1 <= len(code_digits) <= 6 else raw_code
    asset_type = str(item.get("asset_type") or "STOCK").upper()
    if GOLD_WORDS.search(name) or GOLD_WORDS.search(raw_code):
        asset_type = "GOLD"

    qty = _to_float(item.get("qty"))
    sellable_qty = _to_float(item.get("sellable_qty"))
    cost_price = _to_float(item.get("cost_price"))
    price = _to_float(item.get("price"))
    market_value = _to_float(item.get("market_value"))
    unrealized_pnl = _to_float(item.get("unrealized_pnl"))

    # 交叉补算缺省字段（例如只给了市值+现价，或只给了市值+盈亏+数量）
    if qty is None and market_value is not None and price and price > 0:
        est = market_value / price
        qty = round(est) if asset_type in ("STOCK", "ETF", "LOF", "REIT") and abs(est - round(est)) < 0.05 else round(est, 2)
    if market_value is None and qty is not None and price is not None:
        market_value = round(qty * price, 2)
    if cost_price is None and qty and qty > 0 and market_value is not None and unrealized_pnl is not None:
        cost_total = market_value - unrealized_pnl
        if cost_total >= 0:
            cost_price = round(cost_total / qty, 4)

    sec = None
    match_note = None
    if asset_type == "GOLD":
        sec = ensure_gold_accum(fetch_nav=False)
    else:
        is_fund = asset_type == "FUND"
        if not is_fund:
            cb_hit = lookup_convertible_bond(code=code, name=name or "")
            if cb_hit is not None:
                sec = ensure_convertible_bond(cb_hit["code"], cb_hit["name"])
        if sec is None and code and len(code) == 6 and code.isdigit():
            sec = kit.find_security(code, "OTC_FUND" if is_fund else None)
        if sec is None and (code or name):
            sid, reason = match_security(code, name, today, fund=is_fund, off_exchange=is_fund)
            if sid:
                sec = _lookup_security_by_id(sid, today) or {"security_id": sid, "code": code, "name": name,
                                                             "instrument_type": "OTC_FUND" if is_fund else asset_type,
                                                             "exchange": "OTC" if is_fund else ""}
            else:
                match_note = reason
        if sec is None and name and asset_type != "FUND":
            sec = _match_exchange_by_name_and_price(name, asset_type, price, today)
            if sec is not None:
                match_note = None
        if sec is None and name:
            hits = kit.search_securities(re.sub(r"\s+", "", name))
            if len(hits) == 1:
                sec = hits[0]
                match_note = None
            elif not hits:
                otc = search_otc_fund(re.sub(r"\s+", "", name), limit=3)
                if otc:
                    hit = otc[0]
                    # 防止把场内 ETF/LOF 误标为场外基金：若代码已在场内主数据里，优先采用场内记录
                    exch_sec = kit.find_security(hit["code"])
                    sec = exch_sec or {"security_id": None, "code": hit["code"], "name": hit["name"],
                                       "instrument_type": "OTC_FUND", "exchange": "OTC"}
                    match_note = None

    final_code = (sec.get("code") if sec else None) or code
    final_name = (sec.get("name") if sec else None) or name
    inst_type = (sec.get("instrument_type") if sec else None) or (
        "GOLD_ACCUM" if asset_type == "GOLD" else "OTC_FUND" if asset_type == "FUND" else asset_type
    )
    exchange = (sec.get("exchange") if sec else None) or ""
    matched = bool(sec)
    kind = "gold" if inst_type == "GOLD_ACCUM" else "fund" if inst_type == "OTC_FUND" else (
        "cb" if inst_type == "CB" else ("stock" if inst_type in ("STOCK", "ETF", "LOF", "REIT") else "other")
    )
    return {
        "name": final_name,
        "raw_name": name,
        "code": final_code,
        "security_id": sec.get("security_id") if sec else None,
        "instrument_type": inst_type,
        "exchange": exchange,
        "kind": kind,
        "matched": matched,
        "match_note": None if matched else (match_note or "未在主数据匹配到，可手填 6 位代码"),
        "qty": qty,
        "sellable_qty": sellable_qty,
        "cost_price": cost_price,
        "price": price,
        "market_value": market_value,
        "unrealized_pnl": unrealized_pnl,
    }


def parse_holdings_images(images: list[tuple[str, bytes]]) -> dict:
    """把 1..N 张持仓截图直接发给桌面端多模态视觉模型，返回结构化持仓列表与账户提示。"""
    if not images:
        raise ValueError("请至少上传一张持仓截图")
    started = perf_counter()
    parts: list[dict] = [{"type": "text", "text": VISION_PROMPT}]
    for _name, raw in images:
        parts.append({"type": "image_url", "image_url": {"url": _prepare_jpeg_data_url(raw)}})

    p, model = _pick_vision_target()
    opts = dict(llm.model_opts(p, model))
    # 截图结构化抽取不需要深度推理，低思考档 6-9 秒即可高精度完成。
    if opts.get("levels") and "low" in opts["levels"]:
        opts["reasoning"] = "low"
    opts["tools_enabled"] = False
    opts["timeout"] = max(int(opts.get("timeout") or 120), 120)

    reply = llm.raw_chat(
        p, model, [{"role": "user", "content": parts}],
        json_schema=VISION_SCHEMA, max_tokens=4000, opts=opts,
        task="vision_import", allow_fallback=True,
    )
    parsed = _extract_json(reply["content"])
    today = datetime.now(BJ).date()

    rows = []
    seen_keys = set()
    for item in parsed.get("holdings") or []:
        if not isinstance(item, dict):
            continue
        row = _match_row(item, today)
        if not row["name"] and not row["code"]:
            continue
        dedup_key = (row["code"] or row["name"], row["qty"], row["market_value"])
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        rows.append(row)

    return {
        "engine": "vision",
        "model": reply.get("actual_model") or model,
        "provider": p.get("name") or p.get("id"),
        "elapsed_seconds": round(perf_counter() - started, 2),
        "account_hint": str(parsed.get("account_hint") or "").strip(),
        "cash": _to_float(parsed.get("cash")),
        "rows": rows,
    }
