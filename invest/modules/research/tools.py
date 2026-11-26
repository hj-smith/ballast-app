"""工作台 AI 本地投研工具：查业务库、查个股/同行、查公告、全市场筛选、财务与估值计算。

所有数据库读取均以 SQLite 原生只读连接执行，不改动用户数据，也不涉及任何真实下单路径。
"""
from __future__ import annotations

import ast
import math
import operator
import sqlite3
import statistics
from contextlib import closing
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from invest.app import kit
from invest.modules.data.bars import load_daily
from invest.modules.data.disclosures import DISCLOSURES_ROOT, load_disclosures
from invest.platform.runtime.paths import BUSINESS_DB

TOOL_LABELS = {
    "list_db_tables": "查看本地库表结构",
    "query_local_db": "查询本地业务库",
    "get_stock_profile": "查询证券行情与财报",
    "search_announcements": "检索本地公告",
    "screen_market": "全市场条件筛选",
    "calculate_metrics": "财务与估值计算",
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_db_tables",
            "description": "列出本地投资业务库（业务.sqlite）中的表名与字段，可按关键词过滤。",
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {"type": "string", "description": "可选的表名关键词，留空返回全部表"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_local_db",
            "description": "对本地业务库执行只读 SQL 查询（SELECT / WITH / PRAGMA），用于查持仓、规则扫描、模拟账户净值、估值快照、候选评级等记录。",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "只读 SQL 查询语句"},
                    "limit": {"type": "integer", "description": "最多返回行数，默认 50，上限 200"},
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_profile",
            "description": "按证券代码或简称查询任意 A 股/ETF 的本地行情、近期日线、TTM 财报、估值、股息率与风险状态，适合查可比同行或交叉核对。",
            "parameters": {
                "type": "object",
                "properties": {
                    "code_or_name": {"type": "string", "description": "6 位代码或简称，如 601166 或 兴业银行"},
                    "recent_bars": {"type": "integer", "description": "附带最近 N 个交易日收盘与成交额，默认 10，上限 60"},
                },
                "required": ["code_or_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_announcements",
            "description": "检索本地已采集的上市公司定期报告与公告清单，可按证券代码/简称、标题关键词和天数筛选。",
            "parameters": {
                "type": "object",
                "properties": {
                    "code_or_name": {"type": "string", "description": "可选证券代码或简称，留空则跨全市场检索"},
                    "keyword": {"type": "string", "description": "可选公告标题关键词，如 分红、回购、业绩预告、减持"},
                    "days": {"type": "integer", "description": "回看自然天数，默认 180，上限 730"},
                    "limit": {"type": "integer", "description": "最多返回条数，默认 20，上限 50"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "screen_market",
            "description": "按给定数值条件筛选全市场 A 股（支持 pe、dividend_yield、close、return_5d、return_20d、return_60d、amount_ratio、amount_ma20、breakout_20d_days、is_st）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "conditions": {
                        "type": "array",
                        "description": "筛选条件列表，全部同时满足",
                        "items": {
                            "type": "object",
                            "properties": {
                                "field": {"type": "string"},
                                "op": {"type": "string", "enum": ["<", "<=", ">", ">=", "==", "!="]},
                                "value": {"type": "number"},
                            },
                            "required": ["field", "op", "value"],
                        },
                    },
                    "sort_by": {"type": "string", "description": "可选排序字段（如 dividend_yield、pe、return_20d、amount_ma20）"},
                    "descending": {"type": "boolean", "description": "是否降序排列，默认 true"},
                    "limit": {"type": "integer", "description": "最多返回只数，默认 30，上限 100"},
                },
                "required": ["conditions"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_metrics",
            "description": "执行精确的财务、估值、复利、仓位或对比公式计算。支持四则运算、幂运算及 abs/round/min/max/sum/len/sqrt/log/exp/mean/median/cagr/pv/npv。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "数学表达式，如 cagr(100, 145, 3) 或 (pe_a - pe_b) / pe_b"},
                    "variables": {
                        "type": "object",
                        "description": "可选命名变量字典，键为变量名，值为数字或数字列表",
                    },
                },
                "required": ["expression"],
            },
        },
    },
]


def _ro_conn(db_path: Path | None = None) -> sqlite3.Connection:
    path = Path(db_path or BUSINESS_DB)
    uri = "file:" + path.as_posix() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


def _plain(value):
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def list_db_tables(keyword: str = "", db_path: Path | None = None) -> dict:
    kw = (keyword or "").strip().lower()
    with closing(_ro_conn(db_path)) as conn:
        names = [row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )]
        tables = []
        for name in names:
            if kw and kw not in name.lower():
                continue
            cols = [row[1] for row in conn.execute(f'PRAGMA table_info("{name}")')]
            cnt = conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
            tables.append({"table": name, "rows": cnt, "columns": cols})
    return {"table_count": len(tables), "tables": tables}


def query_local_db(sql: str, limit: int = 50, db_path: Path | None = None) -> dict:
    query = (sql or "").strip()
    if not query:
        raise ValueError("SQL 语句不能为空。")
    limit = max(1, min(int(limit or 50), 200))
    with closing(_ro_conn(db_path)) as conn:
        cursor = conn.execute(query)
        columns = [desc[0] for desc in (cursor.description or [])]
        fetched = cursor.fetchmany(limit + 1)
        truncated = len(fetched) > limit
        rows = [dict(zip(columns, row)) for row in fetched[:limit]]
    return {"columns": columns, "row_count": len(rows), "truncated": truncated, "rows": rows}


def get_stock_profile(code_or_name: str, recent_bars: int = 10) -> dict:
    from . import multi_agent

    security = kit.find_security((code_or_name or "").strip())
    if security is None:
        raise ValueError(f"本地证券库未找到「{code_or_name}」。")
    day = kit.today()
    facts = multi_agent.build_fact_pack(security, day=day)
    n_bars = max(0, min(int(recent_bars if recent_bars is not None else 10), 60))
    bars_tail = []
    if n_bars > 0:
        raw = load_daily(security["security_id"], day - timedelta(days=max(n_bars * 3, 40)), day)
        if not raw.empty:
            for row in raw.tail(n_bars).itertuples():
                bars_tail.append({
                    "date": str(row.trading_date),
                    "open": float(row.open), "high": float(row.high),
                    "low": float(row.low), "close": float(row.close),
                    "volume": float(row.volume) if row.volume is not None else None,
                    "amount": float(row.amount) if row.amount is not None else None,
                })
    return _plain({
        "security": facts["security"],
        "as_of": facts["as_of"],
        "market": facts["market"],
        "valuation": facts["valuation"],
        "dividend_yield": facts["dividend_yield"],
        "financials": {k: ({key: v[key] for key in ("value", "unit", "date", "basis")} if v else None)
                       for k, v in facts["financials"].items()},
        "risk": facts["risk"],
        "recent_signals": facts["signals"]["items"][:10],
        "recent_announcements": facts["announcements"]["items"][:10],
        "recent_bars": bars_tail,
    })


def search_announcements(code_or_name: str = "", keyword: str = "", days: int = 180, limit: int = 20) -> dict:
    day = kit.today()
    days = max(1, min(int(days or 180), 730))
    limit = max(1, min(int(limit or 20), 50))
    start = day - timedelta(days=days - 1)
    kw = (keyword or "").strip().lower()

    target_sid = None
    target_label = None
    if (code_or_name or "").strip():
        security = kit.find_security(code_or_name.strip())
        if security is None:
            raise ValueError(f"未找到证券「{code_or_name}」。")
        target_sid = security["security_id"]
        target_label = f"{security['code']} {security['name']}"

    sec_map = None
    items = []
    seen = set()
    covered_days = 0
    for folder in sorted(DISCLOSURES_ROOT.glob("day=*"), reverse=True):
        published = date.fromisoformat(folder.name[4:])
        if not (start <= published <= day):
            continue
        covered_days += 1
        frame = load_disclosures(published)
        if frame.empty:
            continue
        if target_sid is not None:
            frame = frame[frame.security_id.eq(target_sid)]
        if kw:
            frame = frame[frame.title.astype(str).str.lower().str.contains(kw, regex=False, na=False)]
        if frame.empty:
            continue
        if sec_map is None and target_sid is None:
            stocks = kit.securities()
            sec_map = dict(zip(stocks.security_id, zip(stocks.code, stocks["name"])))
        for row in frame.to_dict("records"):
            key = (row["security_id"], str(row["published_at"])[:10], row["title"])
            if key in seen:
                continue
            seen.add(key)
            code, name = (target_label.split(" ", 1) if target_label else sec_map.get(row["security_id"], (row["security_id"], "")))
            items.append({
                "code": code, "name": name,
                "published_at": str(row["published_at"]),
                "title": row["title"],
                "source": row.get("source"),
                "url": row.get("url") if row.get("url") == row.get("url") else None,
            })
            if len(items) >= limit:
                break
        if len(items) >= limit:
            break
    return {
        "start": str(start), "end": str(day), "covered_days": covered_days,
        "count": len(items), "items": items,
    }


def screen_market(conditions: list[dict], sort_by: str = "", descending: bool = True, limit: int = 30) -> dict:
    from . import multi_agent

    parsed = multi_agent.parse_conditions(conditions)
    limit = max(1, min(int(limit or 30), 100))
    day = kit.today()
    needed = set(row["field"] for row in parsed)
    if sort_by and sort_by in multi_agent.SCREEN_FIELDS:
        needed.add(sort_by)
    fields = tuple(sorted(needed))
    snapshot, quote_day = kit.cached(('ai-screen', day, fields), 300, lambda: multi_agent._screen_snapshot(fields, day))
    coverage = {key: sum(row.get(key) is not None for row in snapshot.values()) for key in fields}
    matches = []
    for row in snapshot.values():
        if all(row.get(rule["field"]) is not None and multi_agent.OPS[rule["op"]](
                Decimal(str(row[rule["field"]])), Decimal(str(rule["value"]))) for rule in parsed):
            matches.append({key: row.get(key) for key in ("code", "name", *fields)})
    if sort_by and sort_by in fields:
        matches.sort(key=lambda item: (item.get(sort_by) is None,
                                       -(float(item[sort_by]) if item.get(sort_by) is not None else 0.0)
                                       if descending else
                                       (float(item[sort_by]) if item.get(sort_by) is not None else 0.0)))
    return _plain({
        "quote_day": quote_day, "universe": len(snapshot),
        "total_matches": len(matches), "returned": min(len(matches), limit),
        "coverage": coverage, "matches": matches[:limit],
    })


def _cagr(start_val: float, end_val: float, years: float) -> float:
    if start_val <= 0 or end_val <= 0 or years <= 0:
        raise ValueError("cagr 需要 start_val > 0, end_val > 0, years > 0。")
    return (end_val / start_val) ** (1.0 / years) - 1.0


def _pv(rate: float, nper: float, cf: float) -> float:
    return cf / ((1.0 + rate) ** nper)


def _npv(rate: float, cashflows: list[float]) -> float:
    return sum(cf / ((1.0 + rate) ** (idx + 1)) for idx, cf in enumerate(cashflows))


_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "abs": abs, "round": round, "min": min, "max": max, "sum": sum, "len": len, "pow": pow,
    "sqrt": math.sqrt, "log": math.log, "log10": math.log10, "exp": math.exp,
    "mean": statistics.mean, "median": statistics.median,
    "cagr": _cagr, "pv": _pv, "npv": _npv,
}


def _eval_node(node, env: dict):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"不支持常量类型：{type(node.value).__name__}")
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise ValueError(f"未定义变量：{node.id}")
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_node(el, env) for el in node.elts]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand, env))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left, env)
        right = _eval_node(node.right, env)
        if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > 1000:
            raise ValueError("幂指数超出合理计算范围。")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        args = [_eval_node(a, env) for a in node.args]
        return _FUNCS[node.func.id](*args)
    raise ValueError(f"不支持的表达式节点：{type(node).__name__}")


def calculate_metrics(expression: str, variables: dict | None = None) -> dict:
    expr = (expression or "").strip()
    if not expr:
        raise ValueError("计算表达式不能为空。")
    env = {"pi": math.pi, "e": math.e}
    for k, v in (variables or {}).items():
        if isinstance(v, (int, float)):
            env[str(k)] = v
        elif isinstance(v, list) and all(isinstance(x, (int, float)) for x in v):
            env[str(k)] = v
        else:
            raise ValueError(f"变量 {k} 须为数字或数字列表。")
    tree = ast.parse(expr, mode="eval")
    result = _eval_node(tree, env)
    return {"expression": expr, "variables": variables or {}, "result": result}


def execute_tool(name: str, arguments: dict | None = None) -> dict:
    """统一工具分发器，返回 {ok, label, summary, data}。"""
    args = arguments or {}
    label = TOOL_LABELS.get(name, name)
    try:
        if name == "list_db_tables":
            data = list_db_tables(keyword=args.get("keyword", ""))
            summary = f"返回 {data['table_count']} 张本地表"
        elif name == "query_local_db":
            data = query_local_db(sql=args.get("sql", ""), limit=args.get("limit", 50))
            summary = f"查得 {data['row_count']} 行" + ("（已截断）" if data["truncated"] else "")
        elif name == "get_stock_profile":
            data = get_stock_profile(code_or_name=args.get("code_or_name", ""),
                                     recent_bars=args.get("recent_bars", 10))
            sec = data["security"]
            summary = f"{sec['code']} {sec['name']}（截至 {data['as_of']}）"
        elif name == "search_announcements":
            data = search_announcements(
                code_or_name=args.get("code_or_name", ""),
                keyword=args.get("keyword", ""),
                days=args.get("days", 180),
                limit=args.get("limit", 20),
            )
            summary = f"检索到 {data['count']} 条公告（覆盖 {data['covered_days']} 天）"
        elif name == "screen_market":
            data = screen_market(
                conditions=args.get("conditions") or [],
                sort_by=args.get("sort_by", ""),
                descending=bool(args.get("descending", True)),
                limit=args.get("limit", 30),
            )
            summary = f"全市场命中 {data['total_matches']} 只（返回前 {data['returned']} 只）"
        elif name == "calculate_metrics":
            data = calculate_metrics(expression=args.get("expression", ""),
                                     variables=args.get("variables"))
            summary = f"{data['expression']} = {data['result']}"
        else:
            return {"ok": False, "label": label, "summary": f"未知工具：{name}",
                    "data": {"error": f"未知工具：{name}"}}
        return {"ok": True, "label": label, "summary": summary, "data": data}
    except Exception as exc:
        return {"ok": False, "label": label, "summary": f"执行失败：{exc}",
                "data": {"error": str(exc)}}
