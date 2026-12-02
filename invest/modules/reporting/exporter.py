"""导出中心：干净 CSV / Excel 与脱离服务器也能打开的 HTML 研报。

- CSV 带 UTF-8 BOM，Excel 双击不乱码；以 `=` 开头的文本加一个前导单引号，避免被当公式执行。
- Excel 用 openpyxl（.venv 已装）多工作表导出；金额与比例保留原始精度写数值格，显示格式交给 Excel。
- HTML 研报是单文件：样式内联、走势图是内联 SVG，双击即可离线打开。
"""
from __future__ import annotations

from contextlib import closing
import json
import sqlite3
from datetime import date, datetime
from decimal import Decimal
from html import escape
from io import BytesIO
from urllib.parse import quote

from fastapi.responses import Response

from invest.modules.data.securities import universe
from invest.modules.research.store import load_candidate_reviews
from invest.modules.screening.alpha_rules import ALPHA_RULES
from invest.platform.runtime.paths import BUSINESS_DB

XLSX_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
CSS = """
:root { --rail:#1f2124; --page:#faf7f0; --card:#f3efe4; --paper:#fffdf8; --head:#ece6d8;
  --line:#dcd5c5; --ink:#22201d; --ink-2:#57524a; --ink-3:#8a8478; --clay:#b55432; --clay-deep:#8c3b22; }
* { box-sizing: border-box; }
body { margin: 0; padding: 34px 26px 60px; background: var(--page); color: var(--ink);
  font-family: "PingFang SC", "Microsoft YaHei", "Source Han Sans SC", sans-serif; font-size: 14px; line-height: 1.7; }
main { max-width: 1080px; margin: 0 auto; }
h1 { font-size: 24px; margin: 0 0 4px; }
h2 { font-size: 17px; margin: 30px 0 12px; display: flex; align-items: center; gap: 9px; }
h2::before { content: ""; width: 4px; height: 15px; background: var(--clay); border-radius: 1px; }
.sub { color: var(--ink-2); font-size: 13px; }
.muted { color: var(--ink-3); font-size: 12.5px; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 11px; }
.kpi { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 11px 13px; }
.kpi .k { font-size: 12.5px; color: var(--ink-2); }
.kpi .v { font-size: 20px; font-weight: 600; margin-top: 2px; font-variant-numeric: tabular-nums; }
table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 6px; }
th, td { padding: 8px 10px; text-align: right; border-bottom: 1px solid var(--line); }
th { background: var(--head); color: var(--ink-2); font-size: 12.5px; font-weight: 600; }
th.l, td.l { text-align: left; }
td.wrap { white-space: normal; text-align: left; }
tbody tr:hover td { background: #fbf6ea; }
.panel { background: var(--paper); border: 1px solid var(--line); border-radius: 8px; padding: 14px 16px; }
.note { background: #f7ece4; border-left: 3px solid var(--clay); border-radius: 0 6px 6px 0; padding: 9px 14px; font-size: 12.5px; }
.note div + div { margin-top: 4px; }
.chart { width: 100%; height: auto; display: block; margin-top: 8px; }
footer { margin-top: 40px; border-top: 1px solid var(--line); padding-top: 12px; color: var(--ink-3); font-size: 12px; }
"""


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    text = str(value)
    return "'" + text if text.startswith("=") else text


def csv_bytes(header: list[str], rows: list[list]) -> bytes:
    """题目行 + 数据行的 CSV 字节串（带 BOM）。单元格里的引号与换行按 RFC 4180 加引号。"""
    def line(values):
        cells = []
        for value in values:
            text = _text(value)
            cells.append('"' + text.replace('"', '""') + '"' if any(c in text for c in ',"\n') else text)
        return ",".join(cells)
    body = "\n".join([line(header)] + [line(row) for row in rows])
    return ("\ufeff" + body + "\n").encode("utf-8")


def csv_response(header: list[str], rows: list[list], filename: str) -> Response:
    return Response(csv_bytes(header, rows), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}"})


def _excel_cell(value):
    if value is None:
        return ""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, date):
        return value.isoformat()
    return value


def xlsx_response(sheets: list[dict], filename: str) -> Response:
    """多工作表 Excel：sheets 每项 dict(title, header, rows)。"""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill

    workbook = Workbook()
    workbook.remove(workbook.active)
    for sheet_data in sheets:
        sheet = workbook.create_sheet(str(sheet_data["title"])[:31])
        sheet.append(list(sheet_data["header"]))
        for cell in sheet[1]:
            cell.font = Font(bold=True)
            cell.fill = PatternFill("solid", fgColor="ECE6D8")
        for row in sheet_data["rows"]:
            sheet.append([_excel_cell(value) for value in row])
        sheet.freeze_panes = "A2"
    buffer = BytesIO()
    workbook.save(buffer)
    return Response(buffer.getvalue(), media_type=XLSX_TYPE,
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}"})


def svg_line(series: list[tuple[date, float]], label: str = "收盘价") -> str:
    """内联 SVG 走势图：首尾各标日期，最高最低标价格；没有数据就不画。"""
    points = [(day, float(close)) for day, close in series if close is not None]
    if len(points) < 2:
        return ""
    width, height, pad_l, pad_r, pad_t, pad_b = 860, 220, 52, 16, 12, 24
    values = [close for _, close in points]
    low, high = min(values), max(values)
    span = (high - low) or (abs(high) * 0.01 or 1.0)
    step = (width - pad_l - pad_r) / (len(points) - 1)
    x = lambda index: pad_l + index * step
    y = lambda value: pad_t + (high - value) / span * (height - pad_t - pad_b)
    path = " ".join(f"{x(index):.1f},{y(close):.1f}" for index, (_, close) in enumerate(points))
    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(label)}走势">',
             f'<polyline points="{path}" fill="none" stroke="#b55432" stroke-width="2"/>',
             f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{height - pad_b}" y2="{height - pad_b}" stroke="#dcd5c5"/>',
             f'<text x="{pad_l - 6}" y="{y(high) + 4:.1f}" text-anchor="end" font-size="11" fill="#8a8478">{high:.2f}</text>',
             f'<text x="{pad_l - 6}" y="{y(low) + 4:.1f}" text-anchor="end" font-size="11" fill="#8a8478">{low:.2f}</text>',
             f'<text x="{pad_l}" y="{height - 6}" font-size="11" fill="#8a8478">{points[0][0].isoformat()}</text>',
             f'<text x="{width - pad_r}" y="{height - 6}" font-size="11" text-anchor="end" fill="#8a8478">{points[-1][0].isoformat()}</text>',
             "</svg>"]
    return "".join(parts)


def _table(head: list[str], rows: list[list], left_columns: int = 1, wrap_columns: tuple = ()) -> str:
    head_cells = "".join(f'<th class="{"l" if index < left_columns else ""}">{escape(str(label))}</th>'
                         for index, label in enumerate(head))
    body = []
    for row in rows:
        cells = []
        for index, value in enumerate(row):
            classes = ("l" if index < left_columns else "") + (" wrap" if index in wrap_columns else "")
            cells.append(f'<td class="{classes}">{escape(_text(value))}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<table><thead><tr>{head_cells}</tr></thead><tbody>'
            + "".join(body) + "</tbody></table>")


def report_html(title: str, subtitle: str, sections: list[dict], notes: list[str],
                stamp: datetime) -> str:
    """单文件 HTML 研报：sections 每项 dict(title, intro, kpis, chart, table)。

    table 为 dict(head, rows, left, wrap)，kpis 为 [(标签, 值)]，chart 为 svg_line 的返回值。
    """
    blocks = []
    for section in sections:
        pieces = [f"<h2>{escape(section['title'])}</h2>"]
        if section.get("intro"):
            pieces.append(f'<p class="sub">{escape(section["intro"])}</p>')
        if section.get("kpis"):
            cells = "".join(f'<div class="kpi"><div class="k">{escape(str(key))}</div>'
                            f'<div class="v">{escape(_text(value))}</div></div>'
                            for key, value in section["kpis"])
            pieces.append(f'<div class="kpis">{cells}</div>')
        if section.get("chart"):
            pieces.append(section["chart"])
        if section.get("table") and section["table"]["rows"]:
            table = section["table"]
            pieces.append(_table(table["head"], table["rows"], table.get("left", 1),
                                 tuple(table.get("wrap", ()))))
        elif section.get("empty") and not section.get("kpis") and not section.get("chart"):
            pieces.append(f'<p class="muted">{escape(section["empty"])}</p>')
        blocks.append("".join(pieces))
    note_html = "".join(f"<div>{escape(item)}</div>" for item in notes)
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title><style>{CSS}</style></head>
<body><main>
<h1>{escape(title)}</h1>
<p class="sub">{escape(subtitle)}</p>
<p class="muted">生成时间 {stamp.strftime('%Y-%m-%d %H:%M')}（北京时间）· Ballast 本地离线单文件</p>
{''.join(blocks)}
<h2>口径与免责</h2>
<div class="note">{note_html}</div>
<footer>本文件由 Ballast 本地工作台导出，数字全部来自本机入库的数据；行情为最近收盘价，估值是研究口径的假设推演，不是买卖建议，也不构成对外披露材料。</footer>
</main></body></html>
"""


# ---------------------------------------------------------------- 候选与规则名

ALPHA_RULE_ORDER = (
    "lowturn_fcf_dividend@1", "gross_quality_accrual@1", "fscore_deep_value@1",
    "lowvol_cash_large@1", "lowvol_cash_sectorcap@1", "dividend_lowvol_smooth@1",
    "dividend_lowvol_hold@1", "pv_lowvol_steady@1", "vcp_breadth_breakout@1",
)
CLASSIC_RULE_LABELS = {
    "trend_breakout@1": "趋势突破", "support_pullback@1": "缩量回踩", "turtle_breakout@1": "海龟通道",
    "main_wave@1": "主升浪", "bottom_first_limit@1": "底部首板", "dragon_pullback@1": "龙回头",
    "oversold_reversal@1": "超跌反转", "value_dip@1": "价值低吸",
}
CANONICAL_RULE_ORDER = [*ALPHA_RULE_ORDER, *CLASSIC_RULE_LABELS]
RATING_ORDER = {"值得买": 0, "观望": 1, "剔除": 2, "评级失败": 3, "未评": 4}


def rule_labels() -> dict[str, str]:
    """统一映射全部 17 条规则（9 实证 + 8 经典）中文名，与 /candidates 一致。"""
    labels = {}
    with closing(sqlite3.connect(BUSINESS_DB)) as conn:
        rows = conn.execute("SELECT rule_id, description FROM rule_def").fetchall()
    for rule_id, description in rows:
        labels[rule_id] = description.split("｜")[0].split("：")[0].split(":")[0]
    for rule_id in ALPHA_RULE_ORDER:
        if rule_id in ALPHA_RULES:
            labels[rule_id] = ALPHA_RULES[rule_id]["name"]
    labels.update(CLASSIC_RULE_LABELS)
    return labels


def latest_scan_day() -> date | None:
    """最近一次有命中的扫描交易日。"""
    with closing(sqlite3.connect(BUSINESS_DB)) as conn:
        day = conn.execute("SELECT MAX(trading_date) FROM scan_run WHERE status IN ('成功', '零命中') "
                           "AND hit_count > 0").fetchone()[0]
    return None if day is None else date.fromisoformat(day)


def _same_batch_review(review: dict | None, run_id: str, run_started_at: str) -> dict | None:
    if review is None or review.get("scan_run_id") != run_id:
        return None
    if review.get("created_at") and run_started_at:
        if datetime.fromisoformat(review["created_at"]) < datetime.fromisoformat(run_started_at):
            return None
    return review


def candidate_groups(day: date | None = None) -> dict:
    """最近一次（或指定日期）扫描的候选，按 17 组（9 实证 + 8 经典）顺序与同批次评级对齐 /candidates。"""
    labels = rule_labels()
    with closing(sqlite3.connect(BUSINESS_DB)) as conn:
        day = day or latest_scan_day()
        if day is None:
            return {"day": None, "groups": []}
        runs = conn.execute(
            "SELECT run_id, rule_ids, started_at FROM scan_run WHERE trading_date=? AND "
            "status IN ('成功', '零命中') ORDER BY CASE WHEN mode='ALPHA' THEN 0 ELSE 1 END, finished_at DESC",
            (str(day),),
        ).fetchall()
        chosen: dict[str, tuple[str, str]] = {}
        for run_id, rule_ids, started_at in runs:
            for rule_id in json.loads(rule_ids):
                chosen.setdefault(rule_id, (run_id, started_at))
        if not chosen:
            return {"day": day, "groups": []}
        reviews = {row["candidate_id"]: row for row in load_candidate_reviews(str(day))}
        names = universe(day, ("STOCK",)).set_index("security_id")[["code", "name"]].to_dict("index")
        groups = []
        ordered = sorted(
            chosen.items(),
            key=lambda kv: (
                0 if kv[0] in ALPHA_RULES else 1,
                CANONICAL_RULE_ORDER.index(kv[0]) if kv[0] in CANONICAL_RULE_ORDER else 99,
                kv[0],
            ),
        )
        for rule_id, (run_id, started_at) in ordered:
            tier = "alpha" if rule_id in ALPHA_RULES else "classic"
            rows = []
            for security_id, hit, snapshot in conn.execute(
                    "SELECT security_id, hit_reason, feature_snapshot FROM scan_candidate "
                    "WHERE run_id=? AND rule_id=?", (run_id, rule_id)):
                features = json.loads(snapshot)["features"]
                entry = names.get(security_id, {"code": security_id, "name": security_id})
                review = _same_batch_review(reviews.get(f"{run_id}-{security_id}-{rule_id}"), run_id, started_at)
                if review is None:
                    rating = "未评"
                elif review["output"].get("status") == "FAILED":
                    rating = "评级失败"
                else:
                    rating = review["output"].get("rating") or "未评"
                raw_hits = json.loads(hit)
                hits = [f"{item['condition']} {item['actual']}".strip() if isinstance(item, dict) else str(item)
                        for item in raw_hits]
                rows.append({
                    "security_id": security_id,
                    "code": entry["code"],
                    "name": entry["name"],
                    "close": features["close"]["value"],
                    "chg": features.get("chg1", {}).get("value"),
                    "amount": features.get("amount", {}).get("value"),
                    "rank": features.get("rank", {}).get("value"),
                    "score": features.get("score", {}).get("value"),
                    "industry": features.get("industry", {}).get("value"),
                    "hits": hits,
                    "rating": rating,
                })
            if tier == "alpha":
                rows.sort(key=lambda row: (
                    RATING_ORDER.get(row["rating"], 4),
                    row["rank"] if row["rank"] is not None else 9999,
                    -(row["amount"] or 0),
                ))
            else:
                rows.sort(key=lambda row: (RATING_ORDER.get(row["rating"], 4), -(row["amount"] or 0)))
            groups.append({"rule": rule_id, "label": labels.get(rule_id, rule_id),
                           "group_tier": tier, "run_id": run_id, "rows": rows})
    return {"day": day, "groups": groups}


def html_response(text: str, filename: str | None = None) -> Response:
    headers = {"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}"} if filename else {}
    return Response(text, media_type="text/html; charset=utf-8", headers=headers)
