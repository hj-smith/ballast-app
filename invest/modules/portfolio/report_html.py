"""持仓体检单文件 HTML：样式内嵌、不加载外部资源、不用 localStorage。"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

BOARD_LABELS = {"MAIN": "主板", "STAR": "科创板", "CHINEXT": "创业板",
                "BSE": "北交所", "ETF": "ETF", "LOF": "场内基金", "REIT": "场内基金",
                "OTC_FUND": "场外基金", "GOLD_ACCUM": "黄金"}
INSTRUMENT_LABELS = {"STOCK": "股票", "ETF": "ETF", "LOF": "LOF", "REIT": "公募 REIT",
                     "OTC_FUND": "场外基金", "GOLD_ACCUM": "积存金"}

STYLE = """
    :root {
      --sidebar-bg: #1f2124;
      --sidebar-text: #d8d3c8;
      --sidebar-muted: #8e8a80;
      --sidebar-active: #c86a45;
      --page-bg: #faf7f0;
      --card-bg: #f3efe4;
      --table-header-bg: #ece6d8;
      --border-color: #dcd5c5;
      --text-main: #22201d;
      --text-secondary: #57524a;
      --accent: #b55432;
      --accent-soft: #efe2da;
      --warn: #8c3b22;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; background: var(--page-bg); color: var(--text-main);
      font-family: "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei",
                   "Source Han Sans SC", "Noto Sans CJK SC", sans-serif;
      font-size: 15px; line-height: 1.7; display: flex; min-height: 100vh;
    }
    aside.sidebar {
      width: 232px; flex-shrink: 0; background: var(--sidebar-bg); color: var(--sidebar-text);
      padding: 28px 18px; position: sticky; top: 0; height: 100vh;
    }
    .brand { font-size: 12px; letter-spacing: 0.08em; color: var(--sidebar-muted); margin-bottom: 8px; }
    .sidebar-title {
      font-size: 15px; font-weight: 600; color: #f4f0e8; margin: 0 0 18px 0;
      padding-bottom: 14px; border-bottom: 1px solid #32353a; line-height: 1.5;
    }
    .toc { list-style: none; margin: 0; padding: 0; }
    .toc li { margin-bottom: 4px; }
    .toc a {
      display: block; padding: 6px 10px; color: var(--sidebar-text); text-decoration: none;
      font-size: 13.5px; border-left: 2px solid transparent; border-radius: 0 4px 4px 0;
    }
    .toc a:hover, .toc a:focus { background: #2b2e33; border-left-color: var(--sidebar-active); color: #fff; }
    main { flex: 1; max-width: 1000px; padding: 38px 46px 64px 46px; margin: 0 auto; }
    h1 { font-size: 25px; margin: 0 0 6px 0; letter-spacing: 0.01em; }
    .sub { color: var(--text-secondary); font-size: 14px; margin-bottom: 28px; }
    h2 {
      font-size: 18px; margin: 38px 0 14px 0; padding-bottom: 8px;
      border-bottom: 1px solid var(--border-color);
    }
    h2::before { content: ""; display: inline-block; width: 4px; height: 16px;
      background: var(--accent); margin-right: 9px; vertical-align: -2px; }
    .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }
    .card { background: var(--card-bg); border: 1px solid var(--border-color); border-radius: 6px; padding: 14px 16px; }
    .card .k { font-size: 12.5px; color: var(--text-secondary); }
    .card .v { font-size: 21px; font-weight: 600; margin: 4px 0 2px 0; font-variant-numeric: tabular-nums; }
    .card .n { font-size: 12px; color: var(--text-secondary); line-height: 1.5; }
    .card.bad .v { color: var(--warn); font-size: 17px; }
    table { width: 100%; border-collapse: collapse; font-size: 13.5px; background: #fffdf8; }
    th, td { border: 1px solid var(--border-color); padding: 8px 10px; text-align: right; vertical-align: top; }
    th { background: var(--table-header-bg); font-weight: 600; text-align: right; }
    th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
    td.num { font-variant-numeric: tabular-nums; }
    .bad { color: var(--warn); text-align: left; }
    .reason { display: block; font-size: 11.5px; color: var(--text-secondary); }
    .note { background: var(--accent-soft); border-left: 3px solid var(--accent);
      padding: 10px 14px; font-size: 13px; border-radius: 0 4px 4px 0; margin: 12px 0; }
    .muted { color: var(--text-secondary); font-size: 13px; }
    svg { width: 100%; height: auto; display: block; }
    footer { margin-top: 44px; padding-top: 14px; border-top: 1px solid var(--border-color);
      color: var(--text-secondary); font-size: 12.5px; }
"""


def _money(value: Decimal | None) -> str:
    return "不可用" if value is None else f"{value:,.2f}"


def _price_text(value: Decimal | None) -> str:
    if value is None:
        return "不可用"
    text = f"{value:.3f}"
    return text[:-1] if text.endswith("0") else text


def _percent(value: Decimal | None) -> str:
    if value is None:
        return "不可用"
    return f"{(value * 100).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}%"


def _ratio(value: Decimal | None) -> str:
    return "不可用" if value is None else f"{value:.5f}"


def _share_text(value: Decimal | None) -> str:
    """每股金额或比例，最多 4 位小数，末尾零去掉。"""
    if value is None:
        return "不可用"
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _bar_svg(items: list[dict], empty_text: str) -> str:
    """简单横条图：items 每项 label、value（0–1 比例，None 表示不可用）、text、note。"""
    if not items:
        return f'<p class="muted">{empty_text}</p>'
    label_w, value_w, gap, pad = 150, 250, 8, 6
    row_h = 40 if any(item.get("note") for item in items) else 26
    width = 940
    bar_w = width - label_w - value_w
    scale = max((item["value"] for item in items if item["value"] is not None), default=None)
    height = len(items) * (row_h + gap) + pad * 2
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="横条图">']
    for index, item in enumerate(items):
        y = pad + index * (row_h + gap)
        parts.append(
            f'<text x="0" y="{y + 17}" font-size="13" fill="#57524a">{item["label"]}</text>')
        parts.append(
            f'<rect x="{label_w}" y="{y + 5}" width="{bar_w}" height="16" '
            f'fill="#ece6d8" rx="2"></rect>')
        if item["value"] is not None and scale:
            length = max(2.0, float(item["value"]) / float(scale) * bar_w)
            parts.append(f'<rect x="{label_w}" y="{y + 5}" width="{length:.1f}" height="16" '
                         f'fill="#b55432" rx="2"></rect>')
        parts.append(
            f'<text x="{width}" y="{y + 17}" font-size="13" text-anchor="end" '
            f'fill="#22201d">{item["text"]}</text>')
        if item.get("note"):
            parts.append(
                f'<text x="{label_w}" y="{y + 34}" font-size="11.5" fill="#8c3b22">{item["note"]}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _holding_row(holding) -> str:
    cost = (_money(holding.cost_total) if holding.cost_total is not None
            else f'待确认<span class="reason">{holding.cost_reason}</span>')
    sellable = (f"{holding.sellable_qty:,}" if holding.sellable_qty is not None
                else f'待确认<span class="reason">{holding.sellable_reason}</span>')
    price = _price_text(holding.price)
    if holding.price is None:
        price = f'不可用<span class="reason">{holding.price_reason}</span>'
    else:
        price += f'<span class="reason">{holding.price_date.isoformat()} 收盘</span>'
    value = (_money(holding.market_value) if holding.market_value is not None
             else '不可用<span class="reason">价格不可用，不给市值</span>')
    pnl = "不可用"
    if holding.pnl is None:
        pnl = f'不可用<span class="reason">{holding.pnl_reason}</span>'
    else:
        pnl = (f'{_money(holding.pnl)}<span class="reason">收益率 {_percent(holding.pnl_pct)}</span>')
    weight = ("不可用<span class=\"reason\">有价格不可用的持仓，权重与 HHI 一并不可用</span>"
              if holding.weight is None else _percent(holding.weight))
    return (
        f'<tr><td>{holding.name}</td><td>{holding.code}</td>'
        f'<td>{BOARD_LABELS.get(holding.board, holding.board)}</td>'
        f'<td>{INSTRUMENT_LABELS.get(holding.instrument_type, holding.instrument_type)}</td>'
        f'<td class="num">{holding.qty:,}</td><td class="num">{sellable}</td>'
        f'<td class="num">{cost}</td><td class="num">{price}</td>'
        f'<td class="num">{value}</td><td class="num">{pnl}</td>'
        f'<td class="num">{weight}</td></tr>'
    )


def _unpriced_text(codes: list[str], count: int) -> str:
    if count == 1:
        return f'{codes[0]} 价格不可用'
    return f'{"、".join(codes)} 共 {count} 只价格不可用'


def _totals_cards(result) -> str:
    totals = result["totals"]
    concentration = result["concentration"]
    unpriced_note = ("没有不可用价格" if totals["unpriced_count"] == 0 else
                     _unpriced_text(totals["unpriced_codes"], totals["unpriced_count"]))
    value_card = (
        f'<div class="card"><div class="k">总市值</div><div class="v">{_money(totals["market_value"])}</div>'
        f'<div class="n">全部持仓按最近收盘价</div></div>'
    )
    if totals["market_value"] is None:
        value_card = (
            f'<div class="card bad"><div class="k">总市值</div><div class="v">不可用</div>'
            f'<div class="n">{unpriced_note}，完整市值未知，只给已估值部分</div></div>'
        )
    top1 = _percent(concentration["top1"])
    if concentration["top1"] is None:
        top1 = '不可用<span class="reason">见集中度一节的原因</span>'
    hhi = _ratio(concentration["hhi"])
    if concentration["hhi"] is None:
        hhi = '不可用<span class="reason">见集中度一节的原因</span>'
    return (
        '<div class="cards">'
        f'{value_card}'
        f'<div class="card"><div class="k">已估值部分</div>'
        f'<div class="v">{_money(totals["valued_market_value"])}</div>'
        f'<div class="n">有价格的 {totals["position_count"] - totals["unpriced_count"]} 只合计</div></div>'
        f'<div class="card"><div class="k">未估值证券</div>'
        f'<div class="v">{totals["unpriced_count"]} 只</div>'
        f'<div class="n">{unpriced_note}</div></div>'
        f'<div class="card"><div class="k">现金（账本）</div><div class="v">{_money(totals["cash"])}</div>'
        f'<div class="n">不含未到账分红（应收见股息一节）</div></div>'
        f'<div class="card"><div class="k">前 1 大集中度</div><div class="v">{top1}</div>'
        f'<div class="n">第一只占总证券市值的比例</div></div>'
        f'<div class="card"><div class="k">HHI</div><div class="v">{hhi}</div>'
        f'<div class="n">Σ权重²，比例口径 0–1</div></div>'
        '</div>'
    )


def _concentration_section(result) -> str:
    concentration = result["concentration"]
    if concentration["status"] == "UNAVAILABLE":
        return (f'<div class="note"><strong>集中度与 HHI 不可用：</strong>'
                f'{concentration["reason"]}。缺价的证券不当 0 计入权重。</div>')
    if concentration["status"] == "NOT_APPLICABLE":
        return f'<p class="muted">{concentration["reason"]}</p>'
    items = [
        {"label": "前 1 大", "value": concentration["top1"],
         "text": f'{_percent(concentration["top1"])}'},
        {"label": "前 3 大", "value": concentration["top3"],
         "text": f'{_percent(concentration["top3"])}'},
        {"label": "前 5 大", "value": concentration["top5"],
         "text": f'{_percent(concentration["top5"])}'},
        {"label": "HHI（0–1）", "value": concentration["hhi"],
         "text": f'{_ratio(concentration["hhi"])}（比例口径）'},
    ]
    return _bar_svg(items, "没有持仓")


def _distribution_section(result, attribute: str) -> str:
    groups = result[attribute]
    labels = BOARD_LABELS if attribute == "by_board" else INSTRUMENT_LABELS
    items = []
    for group in groups:
        note = None
        if group["unpriced_count"]:
            note = f'{group["unpriced_count"]} 只价格不可用，未计入占比'
        items.append({
            "label": labels.get(group["name"], group["name"]),
            "value": group["share"],
            "text": f'{_money(group["market_value"])}　{_percent(group["share"])}　{group["count"]} 只',
            "note": note,
        })
    return _bar_svg(items, "没有持仓")


def _dividend_section(result) -> str:
    dividend = result["dividend"]
    rows = "".join(_dividend_row(row) for row in dividend["holdings"])
    if not rows:
        rows = '<tr><td colspan="9" class="muted">账户没有持仓</td></tr>'
    return (
        f'{_dividend_cards(dividend)}'
        '<table>'
        '<thead><tr><th>名称</th><th>代码</th><th>持股</th>'
        '<th>近 12 个月每股分红（元）</th><th>股息率</th><th>估算年度股息（元）</th>'
        '<th>已到账（元）</th><th>应收未到账（元）</th><th>已公布未除权</th></tr></thead>'
        f'<tbody>{rows}</tbody>'
        '</table>'
        f'<p class="muted">统计窗口 {dividend["window"][0].isoformat()} 之后至 '
        f'{dividend["window"][1].isoformat()}（含）的除息派息；税前口径，不扣红利税。'
        '估算年度股息 = 近 12 个月每股分红 × 现持股，是假设持股与分红水平不变的估算，不是预测。</p>'
    )


def _dividend_cards(dividend) -> str:
    totals = dividend["totals"]
    annual_note = "按现持股 × 近 12 个月每股分红（税前）"
    if not totals["annual_dividend_complete"]:
        annual_note = f'{"、".join(totals["missing_ttm_codes"])} 没有分红记录，未计入'
    if totals["dividend_yield"] is None:
        yield_card = (
            '<div class="card bad"><div class="k">组合股息率</div><div class="v">不可用</div>'
            f'<div class="n">{totals["yield_reason"]}</div></div>')
    else:
        yield_card = (
            '<div class="card"><div class="k">组合股息率</div>'
            f'<div class="v">{_percent(totals["dividend_yield"])}</div>'
            '<div class="n">估算年度股息 ÷ 证券市值</div></div>')
    return (
        '<div class="cards">'
        '<div class="card"><div class="k">估算年度股息</div>'
        f'<div class="v">{_money(totals["annual_dividend"])}</div>'
        f'<div class="n">{annual_note}</div></div>'
        f'{yield_card}'
        '<div class="card"><div class="k">已到账股息</div>'
        f'<div class="v">{_money(totals["received_cash"])}</div>'
        '<div class="n">账本现金流水里的派息到账</div></div>'
        '<div class="card"><div class="k">应收未到账</div>'
        f'<div class="v">{_money(totals["receivable"])}</div>'
        '<div class="n">已过除息日、派息日未到</div></div>'
        '<div class="card"><div class="k">已公布未除权</div>'
        f'<div class="v">{totals["pending_count"]} 笔</div>'
        '<div class="n">预案 / 股东大会 / 董事会通过的派息</div></div>'
        '</div>'
    )


def _dividend_row(row) -> str:
    ttm = _share_text(row["ttm_cash_per_share"])
    if row["ttm_cash_per_share"] is None:
        ttm = f'未知<span class="reason">{row["ttm_reason"]}</span>'
    if row["dividend_yield"] is None:
        reason = row["price_reason"] or row["ttm_reason"] or "没有分红记录"
        dividend_yield = f'不可用<span class="reason">{reason}</span>'
    else:
        dividend_yield = _percent(row["dividend_yield"])
    annual = (_money(row["annual_dividend"]) if row["annual_dividend"] is not None
              else '不可用<span class="reason">没有分红记录，不补零</span>')
    pending = '<td class="num">—</td>'
    if row["pending"]:
        pending = '<td class="bad">' + "<br>".join(
            f'{item["plan_status"]}　每股 {_share_text(item["cash_per_share"])} 元'
            f'<span class="reason">公告 {item["announce_date"].isoformat()}'
            f'，{("除权日 " + item["ex_date"].isoformat()) if item["ex_date"] else "除权日未定"}'
            '</span>'
            for item in row["pending"]) + '</td>'
    return (
        f'<tr><td>{row["name"]}</td><td>{row["code"]}</td>'
        f'<td class="num">{row["qty"]:,}</td><td class="num">{ttm}</td>'
        f'<td class="num">{dividend_yield}</td><td class="num">{annual}</td>'
        f'<td class="num">{_money(row["received_cash"])}</td>'
        f'<td class="num">{_money(row["receivable"])}</td>'
        f'{pending}</tr>'
    )


def _page(result) -> str:
    account = result["account_id"]
    on_date = result["on_date"].isoformat()
    rows = "".join(_holding_row(holding) for holding in result["holdings"])
    if not rows:
        rows = '<tr><td colspan="11" class="muted">账户没有持仓</td></tr>'
    totals = result["totals"]
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>持仓体检 · {account} · {on_date} · Ballast</title>
<style>{STYLE}</style>
</head>
<body>
<aside class="sidebar">
  <div class="brand">Ballast · 持仓体检</div>
  <div class="sidebar-title">账户 {account}<br>估值日 {on_date}</div>
  <ul class="toc">
    <li><a href="#totals">合计</a></li>
    <li><a href="#holdings">持仓明细</a></li>
    <li><a href="#concentration">集中度</a></li>
    <li><a href="#board">板块分布</a></li>
    <li><a href="#instrument">品种分布</a></li>
    <li><a href="#dividend">股息</a></li>
    <li><a href="#notes">口径与来源</a></li>
  </ul>
</aside>
<main>
  <h1>持仓体检</h1>
  <div class="sub">账户 {account}　·　估值日 {on_date}　·　
    价格取估值日当日或之前最近交易日收盘价</div>

  <section id="totals">
    <h2>合计</h2>
    {_totals_cards(result)}
  </section>

  <section id="holdings">
    <h2>持仓明细</h2>
    <table>
      <thead>
        <tr>
          <th>名称</th><th>代码</th><th>板块</th><th>品种</th><th>总数量</th><th>可卖</th>
          <th>成本（元）</th><th>最近收盘价（元）</th><th>市值（元）</th>
          <th>浮动盈亏（元）</th><th>权重</th>
        </tr>
      </thead>
      <tbody>{rows}</tbody>
    </table>
    <p class="muted">共 {totals["position_count"]} 只持仓，其中 {totals["unpriced_count"]} 只价格不可用。
      成本待确认的持仓不给浮动盈亏；可卖数量待确认的持仓不给数字。</p>
  </section>

  <section id="concentration">
    <h2>集中度</h2>
    {_concentration_section(result)}
    <p class="muted">权重 = 该证券市值 / 全部证券市值（不含现金）。前 N 大与 HHI 都由权重算出，
      比例保留 5 位。</p>
  </section>

  <section id="board">
    <h2>板块分布</h2>
    {_distribution_section(result, "by_board")}
  </section>

  <section id="instrument">
    <h2>品种分布</h2>
    {_distribution_section(result, "by_instrument_type")}
  </section>

  <section id="dividend">
    <h2>股息</h2>
    {_dividend_section(result)}
  </section>

  <section id="notes">
    <h2>口径与来源</h2>
    <div class="note">
      股息为<b>税前</b>口径：近 12 个月每股分红取除息日在统计窗口内的“实施”派息，同一行动多源只算一次
      （每股金额取新浪，派息日靠巨潮补，两个源都没有时按除息日）；已到账取账本现金流水，
      应收未到账取账本分红应收；已公布未除权列预案 / 股东大会通过 / 董事会通过的原文进度与每股金额。
      ETF 分红与拆分/合份优先取场内基金权威公司行动表（`etf_actions`），其余未覆盖标的按基金分红口径处理。
    </div>
    <p class="muted">
      价格取估值日当日或之前最近一个交易日的收盘价，超过 10 个交易日没有价格即标"不可用"，
      不拿 0 或旧价顶上。任一持仓价格不可用时，完整市值、前 N 大集中度与 HHI 一律标"不可用"并写明原因，
      只显示已估值部分。成本未知时浮动盈亏不可用；可卖数量按批次的可卖日期计算，批次没有可卖日期时为"待确认"。
      板块分布与品种分布的占比以已估值部分为分母，未估值证券单独计数。
    </p>
  </section>

  <footer>
    数据日期：{on_date}　·　价格来源：新浪日线（原价，不复权）　·　
    市值与集中度按当日收盘价计算，不含交易费用
  </footer>
</main>
</body>
</html>
"""


def render_checkup_html(result, path) -> Path:
    """把体检结果写成单文件 HTML（样式内嵌、无外部资源、无 localStorage）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_page(result), encoding="utf-8")
    return path
