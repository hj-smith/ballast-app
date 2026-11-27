"""公告事件驱动与「负面排雷否决层」研究及实时引擎（任务卡 EV-1/2）。

核心能力：
1. 本地事件与财报数据源盘点（严格区分 2015–2026 全周期历史源与 2026 近期公告流）；
2. 全周期负面排雷否决层（严格 PIT：V1 风险警示预警与摘帽冷却、V2 资不抵债/连续亏损/现金流崩塌、
   V3 高应计操纵与应收膨胀、V4 高杠杆短债与利息覆盖危机、V5 单季业绩断崖式恶化、
   V6 非经营利润依赖/存贷双高财务异常）+ 近期公告流排雷（V7 减持预案/高质押冻结/立案问询/预亏更正/非标）；
3. 正向事件阿尔法：2015–2026 全周期 PIT 单季盈余漂移（PEAD 20D/40D/60D）独立回测，
   以及实时正向事件池扫描（PEAD 活池、注销式回购/回购方案、重要股东增持、业绩预增）；
4. 复用 `multi_year.py` 干净面板与撮合引擎，对五项基本面核心规则及其组合做 11 年叠加前后严格对比
   （1× 与 2× 费率、夏普统一 rf=2.0%、含单票暴雷率与年化双边换手率），落盘 JSON 供全站与研究复核。
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import duckdb
import numpy as np
import pandas as pd

from invest.modules.backtest import multi_year as my
from invest.modules.data.financials import STANDARD_PRIORITY
from invest.platform.runtime.paths import BUSINESS_DB, DATA_ROOT, RAW_ROOT, STD_ROOT

BJ = timezone(timedelta(hours=8))
RF_ANNUAL = my.RF_ANNUAL
MODEL_JSON_PATH = DATA_ROOT / "模型" / "phase1_a1_event_veto.json"

CORE_FIVE_WEIGHTS_OFFICIAL: dict[str, float] = {
    "lowvol_cash_large@1": 0.25,
    "lowturn_fcf_dividend@1": 0.25,
    "dividend_lowvol_hold@1": 0.15,
    "gross_quality_accrual@1": 0.20,
    "fscore_deep_value@1": 0.15,
}
CORE_FIVE_WEIGHTS_EQUAL: dict[str, float] = {k: 0.20 for k in CORE_FIVE_WEIGHTS_OFFICIAL}

CORE_RULE_NAMES: dict[str, str] = {
    "lowvol_cash_large@1": "中大盘低波现金流",
    "lowturn_fcf_dividend@1": "低换手现金流红利",
    "dividend_lowvol_hold@1": "持续红利低波·低换手",
    "gross_quality_accrual@1": "毛利质量与低应计",
    "fscore_deep_value@1": "财务健康 F 分深度价值",
    "lowvol_cash_sectorcap@1": "行业分散低波现金流",
    "dividend_lowvol_smooth@1": "纯现金红利低波·平滑风控",
    "five_core_combo": "五项基本面组合（官方权重）",
    "five_core_equal": "五项基本面组合（等权）",
}

VETO_RULE_META: dict[str, dict[str, str]] = {
    "V1_RISK_ALERT_COOLDOWN": {
        "name": "风险警示预警与摘帽冷却",
        "scope": "FULL_2015_2026",
        "severity": "CRITICAL",
        "desc": "巨潮实施退市/其他风险警示公告后 20 交易日拦截 + ST/*ST 摘帽后 252 交易日观察冷却。",
    },
    "V2_LOSS_CASH_COLLAPSE": {
        "name": "资不抵债/连续亏损/现金流崩塌",
        "scope": "FULL_2015_2026",
        "severity": "CRITICAL",
        "desc": "非金融股：净资产≤0，或连续两年 TTM 亏损，或盈利与经营现金流双负，或连续两年 OCF 为负且 OCF/总资产<-5%。",
    },
    "V3_HIGH_ACCRUAL_AR": {
        "name": "高应计盈利操纵/应收异常膨胀",
        "scope": "FULL_2015_2026",
        "severity": "HIGH",
        "desc": "非金融股：应计项(NI-OCF)/TA>12% 且 OCF<0，或应收/营收>60% 且同比扩张>15pct 且收现比<0.5。",
    },
    "V4_DEBT_LIQUIDITY_CRISIS": {
        "name": "高杠杆短债与利息覆盖危机",
        "scope": "FULL_2015_2026",
        "severity": "CRITICAL",
        "desc": "非金融股：负债率>80% 且货币资金/短债<0.5，或负债率>65% 且息前营业利润利息覆盖<1.2 且 OCF<1.5×利息。",
    },
    "V5_EARNINGS_CLIFF": {
        "name": "单季业绩断崖式恶化",
        "scope": "FULL_2015_2026",
        "severity": "HIGH",
        "desc": "全市场：单季净利同比<-60% 且转亏，或单季营收同比<-35% 且净利同比<-50%，或 TTM 净利同比<-60% 且最新单季亏损。",
    },
    "V6_FINANCIAL_ANOMALY": {
        "name": "非经营利润依赖/存贷双高/持续失血",
        "scope": "FULL_2015_2026",
        "severity": "HIGH",
        "desc": "非金融股：投资收益+公允变动>85%净利且 OCF≤0，或存贷双高(现金>25%TA、有息债>30%TA、债息>4%、OCF<0)，或 FCF/TA<-15%且负债率>70%。",
    },
    "V7_LIVE_ANNOUNCEMENT_RISK": {
        "name": "公告流负面事件拦截",
        "scope": "LIVE_2026_ONLY",
        "severity": "CRITICAL",
        "desc": "覆盖本地公告流：大额减持预案/计划、补充质押/司法冻结/拍卖、立案调查/处罚/监管问询、业绩预亏/会计差错更正、审计非标/重整退市风险。",
    },
}

EXT_FIN_ITEMS = (
    "revenue", "operating_income", "net_income_parent", "operating_cash_flow",
    "capital_expenditure", "total_assets", "total_liabilities", "equity_parent",
    "monetary_funds", "accounts_receivable", "inventory",
    "short_term_borrowings", "current_portion_noncurrent_liabilities",
    "long_term_borrowings", "bonds_payable", "finance_expense", "interest_expense",
    "investment_income", "fair_value_change_income",
)

# 公告流负面排雷精准正则（含排除规则，避免“承诺不减持”“转债转股价下修”“解除质押”误报）
LIVE_NEG_PATTERNS: list[tuple[str, str, str, re.Pattern[str], re.Pattern[str] | None]] = [
    (
        "ANN_REDUCE_PLAN",
        "大额减持预案/计划",
        "HIGH",
        re.compile(r"减持.*(?:计划|预案|提示性公告)|预披露.*减持"),
        re.compile(r"不减持|终止减持|提前终止|未减持|完成|结果|进展|届满"),
    ),
    (
        "ANN_PLEDGE_FREEZE",
        "高质押/补充质押/司法冻结拍卖",
        "CRITICAL",
        re.compile(r"补充质押|司法冻结|轮候冻结|银行账户.*冻结|司法拍卖|违约处置|被动减持|平仓风险|高比例质押|股份被冻结"),
        re.compile(r"解除冻结|解除轮候冻结|解除质押(?!.*补充质押)"),
    ),
    (
        "ANN_REGULATORY_PROBE",
        "立案调查/行政处罚/监管问询",
        "CRITICAL",
        re.compile(r"立案调查|立案告知书|行政处罚|市场禁入|公开谴责|通报批评|警示函|责令改正|监管函|信息披露监管问询函|(?:年报|半年报|三季报|季报).*问询函|关注函"),
        re.compile(r"发行人及中介机构|首次公开发行|审核问询函|并购重组委|向特定对象发行.*审核问询"),
    ),
    (
        "ANN_EARNINGS_LOSS_RESTATE",
        "业绩预亏/下修/会计差错更正",
        "HIGH",
        re.compile(r"业绩预告.*(?:预亏|首亏|续亏|预减|大幅下降)|业绩(?:预告|快报).*修正|前期会计差错更正|定期报告.*更正|使用公积金弥补亏损"),
        re.compile(r"转股价格.*修正|可转债.*修正|回售|预增|扭亏"),
    ),
    (
        "ANN_AUDIT_DELIST_RISK",
        "审计非标/退市重整风险",
        "CRITICAL",
        re.compile(r"非标准审计|保留意见|无法表示意见|否定意见|持续经营.*重大不确定性|退市风险警示|终止上市|破产重整|重整投资协议|股票交易可能被实施"),
        re.compile(r"撤销退市风险警示|撤销其他风险警示"),
    ),
]

# 公告流正向事件正则
LIVE_POS_PATTERNS: list[tuple[str, str, re.Pattern[str], re.Pattern[str] | None]] = [
    (
        "CANCEL_BUYBACK",
        "注销式回购",
        re.compile(r"回购.*(?:注销|减少注册资本)|(?:注销|减少注册资本).*回购"),
        re.compile(r"股权激励|限制性股票.*回购注销|业绩承诺补偿|离职"),
    ),
    (
        "BUYBACK_PLAN_OR_FIRST",
        "集中竞价回购方案/首次回购",
        re.compile(r"回购(?:公司)?股份(?:方案|报告书|预案)|首次回购(?:公司)?股份"),
        re.compile(r"限制性股票|股权激励|前十名股东|前十大股东"),
    ),
    (
        "INSIDER_INCREASE",
        "重要股东/高管增持",
        re.compile(r"(?:控股股东|实际控制人|董事长|总经理|董事|高级管理人员|高管|持股5%以上|一致行动人).*增持.*(?:计划|方案|进展|实施|完成|结果)"),
        re.compile(r"不增持|终止增持|未实施|减持"),
    ),
    (
        "EARNINGS_PRE_UP",
        "业绩预增/扭亏",
        re.compile(r"业绩(?:预告|快报).*(?:预增|扭亏|大幅上升|同比增长)"),
        re.compile(r"预亏|预减|下降|亏损"),
    ),
]


def _clean_float(val: float | None, digits: int = 6) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _bj_now_iso() -> str:
    return datetime.now(BJ).strftime("%Y-%m-%dT%H:%M:%S+08:00")


# ---------------------------------------------------------------------------
# 1. 本地事件与排雷数据源盘点
# ---------------------------------------------------------------------------

def inventory_event_sources() -> dict:
    """盘点本地 std 与 raw 目录下全部事件、公告、财报、风险警示与公司行动数据源。"""
    con = duckdb.connect()
    sources: list[dict] = []

    def add_parquet_table(name: str, rel_path: str, files: list[str], date_col: str | None,
                          coverage_class: str, note: str) -> None:
        if not files:
            sources.append({
                "name": name, "path": rel_path, "file_count": 0, "row_count": 0,
                "date_col": date_col, "min_date": None, "max_date": None,
                "columns": [], "coverage_class": coverage_class, "note": note,
            })
            return
        schema = con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [files]).fetchall()
        cnt = int(con.execute("SELECT count(*) FROM read_parquet(?)", [files]).fetchone()[0])
        min_d, max_d = None, None
        if date_col and any(c[0] == date_col for c in schema):
            mn, mx = con.execute(f"SELECT min({date_col}), max({date_col}) FROM read_parquet(?)", [files]).fetchone()
            min_d = str(mn)[:19] if mn is not None else None
            max_d = str(mx)[:19] if mx is not None else None
        sources.append({
            "name": name,
            "path": rel_path,
            "file_count": len(files),
            "row_count": cnt,
            "date_col": date_col,
            "min_date": min_d,
            "max_date": max_d,
            "columns": [c[0] for c in schema],
            "coverage_class": coverage_class,
            "note": note,
        })

    # STD tables
    add_parquet_table(
        "std/financials",
        str(STD_ROOT / "financials"),
        sorted(glob.glob(str(STD_ROOT / "financials" / "year=*" / "*.parquet"))),
        "report_date",
        "FULL_HISTORY_2015_2026",
        "12年合并报表(2015Q1–2026Q3)，含74个标准科目与100%非空 available_at(2015-04-07..2026-11-01)；无审计意见字段。",
    )
    add_parquet_table(
        "std/name_history/name_history",
        str(STD_ROOT / "name_history" / "name_history.parquet"),
        [str(STD_ROOT / "name_history" / "name_history.parquet")],
        "valid_from",
        "FULL_HISTORY_2015_2026",
        "1990–2026全历史简称与风险状态(NORMAL 14038 / *ST 1199 / ST 846)及退市整理期标记。",
    )
    add_parquet_table(
        "std/name_history/cninfo_announcement_index",
        str(STD_ROOT / "name_history" / "cninfo_announcement_index.parquet"),
        [str(STD_ROOT / "name_history" / "cninfo_announcement_index.parquet")],
        "announce_date",
        "FULL_HISTORY_2015_2026",
        "2003–2026巨潮历史风险警示/更名公告索引(实施退市风险警示1950、其他风险警示1073、更名877、撤销ST 875)。",
    )
    add_parquet_table(
        "std/name_history/cninfo_transitions",
        str(STD_ROOT / "name_history" / "cninfo_transitions.parquet"),
        [str(STD_ROOT / "name_history" / "cninfo_transitions.parquet")],
        "effective_date",
        "FULL_HISTORY_2015_2026",
        "2003–2026巨潮解析生效日与更名前后对照。",
    )
    add_parquet_table(
        "std/corporate_actions",
        str(STD_ROOT / "corporate_actions" / "corporate_actions.parquet"),
        [str(STD_ROOT / "corporate_actions" / "corporate_actions.parquet")],
        "ex_date",
        "FULL_HISTORY_2015_2026",
        "1991–2026全历史分红送转配股，严格 available_at。",
    )
    add_parquet_table(
        "std/disclosures",
        str(STD_ROOT / "disclosures"),
        sorted(glob.glob(str(STD_ROOT / "disclosures" / "**" / "*.parquet"), recursive=True)),
        "published_at",
        "RECENT_LIVE_2026",
        "仅覆盖2026-10-30及2026-11-16..11-26共12日定期报告与更正公告(2502条，含19条定期报告更正)，无2015–2025历史。",
    )
    add_parquet_table(
        "std/announcements",
        str(STD_ROOT / "announcements"),
        sorted(glob.glob(str(STD_ROOT / "announcements" / "*.parquet"))),
        "trading_date",
        "RECENT_LIVE_2026",
        "当前仅落盘 day=2026-11-26.parquet(1644条/745股，含回购159、质押冻结32、增持16、监管问询5)，用于实时流排雷与正向事件扫描。",
    )

    # RAW directories summary
    raw_dirs: list[dict] = []
    for label, sub_path, note in [
        ("raw/announcements/market_announcement", RAW_ROOT / "announcements" / "market_announcement", "东财全市场公告当日落盘(2026-11-26)"),
        ("raw/eastmoney/np_anotice", RAW_ROOT / "eastmoney" / "np_anotice", "个股公告查询缓存(2026-10-30..2026-11-26)"),
        ("raw/cninfo/announcement_query", RAW_ROOT / "cninfo" / "announcement_query", "巨潮历史ST/风险警示查询原始响应(已标准化至std/name_history)"),
        ("raw/cninfo/announcement_pdf", RAW_ROOT / "cninfo" / "announcement_pdf", "巨潮历史ST/更名公告PDF原件"),
        ("raw/sse/queryCompanyBulletinNew", RAW_ROOT / "sse" / "queryCompanyBulletinNew", "上交所近期定期报告/更正公告接口缓存(2026-11-17..11-26)"),
        ("raw/szse/annList", RAW_ROOT / "szse" / "annList", "深交所近期定期报告/更正公告接口缓存(2026-11-17..11-26)"),
    ]:
        if sub_path.exists():
            all_f = [p for p in sub_path.rglob("*") if p.is_file() and not p.name.endswith(".meta.json")]
            dts = sorted({p.parent.name for p in all_f if p.parent.name.startswith("dt=")})
            raw_dirs.append({
                "name": label,
                "path": str(sub_path),
                "data_file_count": len(all_f),
                "dt_partitions": dts,
                "note": note,
            })

    # Read-only check of business sqlite market_announcement table
    sqlite_ann_rows = 0
    if BUSINESS_DB.exists():
        with closing(sqlite3.connect(f"file:{BUSINESS_DB.as_posix()}?mode=ro", uri=True)) as sconn:
            row = sconn.execute(
                "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='market_announcement'"
            ).fetchone()
            if row and row[0]:
                sqlite_ann_rows = int(sconn.execute("SELECT count(*) FROM market_announcement").fetchone()[0])

    con.close()
    return {
        "inspected_at": _bj_now_iso(),
        "std_tables": sources,
        "raw_directories": raw_dirs,
        "sqlite_market_announcement_rows": sqlite_ann_rows,
        "summary": {
            "full_history_2015_2026": [
                "std/financials (74科目, 2015Q1–2026Q3, available_at 100%非空)",
                "std/name_history (ST/*ST/退市整理 + 2003–2026巨潮风险警示公告索引)",
                "std/corporate_actions (1991–2026分红送转配股)",
                "std/daily_bars & std/securities (含338只退市股, 2015–2026退市256只)",
            ],
            "recent_live_only_2026": [
                "std/announcements (2026-11-26, 1644条全市场公告)",
                "std/disclosures (2026-10-30 & 2026-11-16..11-26, 2502条定期报告与更正)",
                "raw/eastmoney/np_anotice (2026-10-30..2026-11-26, 个股公告流)",
                "raw/sse & raw/szse 公告接口缓存 (2026-11-17..2026-11-26)",
            ],
            "missing_for_11y_backtest": [
                "2015–2025全市场减持预案、股权质押比例、监管问询/立案处罚、审计意见类型、注销式回购/重要股东增持历史表均未落盘，严格禁止在11年回测中伪造，仅用于实时排雷层与实时正向事件池。",
            ],
        },
    }


# ---------------------------------------------------------------------------
# 2. 全周期严格 PIT 扩展财务、排雷矩阵与单季 SUE 面板构建
# ---------------------------------------------------------------------------

def _load_extended_pit_filings(ids: pd.Index, end_day: str) -> pd.DataFrame:
    """严格 PIT 加载扩展财务科目并计算全部排雷特征与单季盈余惊喜 SUE。"""
    with closing(duckdb.connect(config={"threads": 8})) as db:
        df_ext = db.execute(
            f"""SELECT security_id, report_date, available_at, version_seen_at, pit_evidence,
                       accounting_standard, source, std_item, value::DOUBLE AS val
                FROM read_parquet(?)
                WHERE scope = '合并' AND value IS NOT NULL
                  AND available_at IS NOT NULL
                  AND std_item IN {EXT_FIN_ITEMS}
                QUALIFY row_number() OVER (
                    PARTITION BY security_id, report_date, std_item, available_at
                    ORDER BY CASE COALESCE(accounting_standard, 'CAS')
                                 WHEN 'CAS' THEN 0 WHEN 'CAS_SOURCE_DIFF' THEN 1
                                 WHEN 'CAS_RESTATED' THEN 2 WHEN 'UNKNOWN' THEN 3
                                 WHEN 'IFRS' THEN 4 ELSE 3 END ASC,
                             CASE WHEN source = 'sina' THEN 0 ELSE 1 END ASC,
                             version_seen_at DESC
                ) = 1""",
            [my._parquets("financials", "2012")],
        ).df()

    df_ext = df_ext[df_ext["security_id"].isin(ids)].copy()
    df_ext["report_date"] = pd.to_datetime(df_ext["report_date"]).dt.normalize()
    avail_ts = pd.to_datetime(df_ext["available_at"], utc=True).dt.tz_convert(BJ)
    seen_ts = pd.to_datetime(df_ext["version_seen_at"], utc=True, errors="coerce").dt.tz_convert(BJ)
    keep_pit = df_ext["pit_evidence"].eq("CURRENT_TABLE") | seen_ts.isna() | (seen_ts <= avail_ts + pd.Timedelta(hours=15))
    df_ext = df_ext.loc[keep_pit].copy()
    df_ext["avail_day"] = avail_ts.loc[keep_pit].dt.tz_localize(None).dt.normalize()
    cutoff_day = pd.Timestamp(end_day).normalize()
    df_ext = df_ext[df_ext["avail_day"].notna() & (df_ext["avail_day"] <= cutoff_day)].copy()

    df_ext["_std_rank"] = df_ext["accounting_standard"].fillna("CAS").map(lambda s: STANDARD_PRIORITY.get(str(s), 3))
    df_ext["_src_rank"] = (df_ext["source"] != "sina").astype(int)
    df_ext = (
        df_ext.sort_values(
            ["security_id", "report_date", "std_item", "avail_day", "_std_rank", "_src_rank", "version_seen_at"],
            ascending=[True, True, True, True, True, True, False],
        )
        .drop_duplicates(["security_id", "report_date", "std_item", "avail_day"], keep="last")
    )

    piv = df_ext.pivot_table(
        index=["security_id", "report_date", "avail_day"],
        columns="std_item",
        values="val",
        aggfunc="last",
    )
    piv = piv.reindex(columns=list(EXT_FIN_ITEMS)).sort_index()
    piv = piv.groupby(level=[0, 1], sort=False).ffill()
    piv_df = piv.reset_index()

    sec_to_num = {s: i for i, s in enumerate(ids)}
    piv_df["_sec_num"] = piv_df["security_id"].map(sec_to_num).astype(np.int64)
    piv_df["_rep_ns"] = piv_df["report_date"].to_numpy(dtype="datetime64[ns]").view(np.int64)
    piv_df["_av_ns"] = piv_df["avail_day"].to_numpy(dtype="datetime64[ns]").view(np.int64)

    flows = [
        "revenue", "operating_income", "net_income_parent", "operating_cash_flow",
        "capital_expenditure", "finance_expense", "interest_expense",
        "investment_income", "fair_value_change_income",
    ]
    lookup_cols = flows + ["total_assets", "equity_parent", "accounts_receivable"]
    right_df = (
        piv_df[["_sec_num", "_rep_ns", "_av_ns"] + lookup_cols]
        .sort_values("_av_ns", kind="mergesort")
        .reset_index(drop=True)
    )

    def _asof_lookup(target_rep: pd.DatetimeIndex, cols: list[str]) -> np.ndarray:
        t_ns = pd.DatetimeIndex(target_rep).to_numpy(dtype="datetime64[ns]").view(np.int64)
        left = pd.DataFrame({
            "_orig": np.arange(len(piv_df), dtype=np.int64),
            "_sec_num": piv_df["_sec_num"].to_numpy(),
            "_rep_ns": t_ns,
            "_av_ns": piv_df["_av_ns"].to_numpy(),
        }).sort_values("_av_ns", kind="mergesort")
        merged = pd.merge_asof(
            left,
            right_df[["_sec_num", "_rep_ns", "_av_ns"] + cols],
            on="_av_ns",
            by=["_sec_num", "_rep_ns"],
            direction="backward",
        ).sort_values("_orig")
        return merged[cols].to_numpy(dtype=np.float64)

    rep_idx = pd.DatetimeIndex(piv_df["report_date"])
    prior_rep = rep_idx - pd.DateOffset(years=1)
    annual_rep = pd.to_datetime((rep_idx.year - 1).astype(str) + "-12-31")
    prior2_rep = rep_idx - pd.DateOffset(years=2)
    annual2_rep = pd.to_datetime((rep_idx.year - 2).astype(str) + "-12-31")
    prev_q_in_year = (rep_idx - pd.DateOffset(months=3)) + pd.offsets.MonthEnd(0)
    prev_q_prior_yr = (prior_rep - pd.DateOffset(months=3)) + pd.offsets.MonthEnd(0)
    is_q1 = np.asarray(rep_idx.month == 3)
    is_q4 = np.asarray(rep_idx.month == 12)

    cur_fl = piv_df[flows].to_numpy(dtype=np.float64)
    prior_fl = _asof_lookup(prior_rep, flows)
    ann_fl = _asof_lookup(annual_rep, flows)
    ttm_fl = np.where(is_q4[:, None], cur_fl, cur_fl + ann_fl - prior_fl)
    for k, col in enumerate(flows):
        piv_df[col + "_ttm"] = ttm_fl[:, k]

    prior2_fl = _asof_lookup(prior2_rep, ["net_income_parent", "operating_cash_flow", "revenue"])
    ann2_fl = _asof_lookup(annual2_rep, ["net_income_parent", "operating_cash_flow", "revenue"])
    ni_prev_ttm = np.where(is_q4, prior_fl[:, 2], prior_fl[:, 2] + ann2_fl[:, 0] - prior2_fl[:, 0])
    ocf_prev_ttm = np.where(is_q4, prior_fl[:, 3], prior_fl[:, 3] + ann2_fl[:, 1] - prior2_fl[:, 1])
    rev_prev_ttm = np.where(is_q4, prior_fl[:, 0], prior_fl[:, 0] + ann2_fl[:, 2] - prior2_fl[:, 2])

    prev_q_fl = _asof_lookup(prev_q_in_year, ["revenue", "operating_income", "net_income_parent"])
    pq_prior_fl = _asof_lookup(prev_q_prior_yr, ["revenue", "operating_income", "net_income_parent"])

    q_rev = np.where(is_q1, cur_fl[:, 0], cur_fl[:, 0] - prev_q_fl[:, 0])
    q_op = np.where(is_q1, cur_fl[:, 1], cur_fl[:, 1] - prev_q_fl[:, 1])
    q_ni = np.where(is_q1, cur_fl[:, 2], cur_fl[:, 2] - prev_q_fl[:, 2])
    q_rev_py = np.where(is_q1, prior_fl[:, 0], prior_fl[:, 0] - pq_prior_fl[:, 0])
    q_op_py = np.where(is_q1, prior_fl[:, 1], prior_fl[:, 1] - pq_prior_fl[:, 1])
    q_ni_py = np.where(is_q1, prior_fl[:, 2], prior_fl[:, 2] - pq_prior_fl[:, 2])

    prior_bs = _asof_lookup(prior_rep, ["total_assets", "accounts_receivable"])
    ta_py = prior_bs[:, 0]
    ar_py = prior_bs[:, 1]

    ta = piv_df["total_assets"].to_numpy(dtype=np.float64)
    tl = piv_df["total_liabilities"].to_numpy(dtype=np.float64)
    eq = piv_df["equity_parent"].to_numpy(dtype=np.float64)
    cash = piv_df["monetary_funds"].to_numpy(dtype=np.float64)
    ar = piv_df["accounts_receivable"].to_numpy(dtype=np.float64)
    st_valid = piv_df["short_term_borrowings"].notna().to_numpy() | piv_df["current_portion_noncurrent_liabilities"].notna().to_numpy()
    st_debt = np.where(
        st_valid,
        np.nan_to_num(piv_df["short_term_borrowings"].to_numpy(dtype=np.float64), nan=0.0)
        + np.nan_to_num(piv_df["current_portion_noncurrent_liabilities"].to_numpy(dtype=np.float64), nan=0.0),
        np.nan,
    )
    lt_debt = (
        np.nan_to_num(piv_df["long_term_borrowings"].to_numpy(dtype=np.float64), nan=0.0)
        + np.nan_to_num(piv_df["bonds_payable"].to_numpy(dtype=np.float64), nan=0.0)
    )
    ib_debt = np.where(st_valid, st_debt + lt_debt, np.nan)

    ni_ttm = piv_df["net_income_parent_ttm"].to_numpy(dtype=np.float64)
    ocf_ttm = piv_df["operating_cash_flow_ttm"].to_numpy(dtype=np.float64)
    capex_ttm = np.abs(piv_df["capital_expenditure_ttm"].to_numpy(dtype=np.float64))
    rev_ttm = piv_df["revenue_ttm"].to_numpy(dtype=np.float64)
    opinc_ttm = piv_df["operating_income_ttm"].to_numpy(dtype=np.float64)
    fin_exp_ttm = piv_df["finance_expense_ttm"].to_numpy(dtype=np.float64)
    int_exp_ttm = piv_df["interest_expense_ttm"].to_numpy(dtype=np.float64)
    inv_inc_ttm = np.nan_to_num(piv_df["investment_income_ttm"].to_numpy(dtype=np.float64), nan=0.0)
    fv_inc_ttm = np.nan_to_num(piv_df["fair_value_change_income_ttm"].to_numpy(dtype=np.float64), nan=0.0)
    fcf_ttm = ocf_ttm - capex_ttm

    with np.errstate(divide="ignore", invalid="ignore"):
        lev = np.where(ta > 0, tl / ta, np.nan)
        accr = np.where(ta > 0, (ni_ttm - ocf_ttm) / ta, np.nan)
        cash_st_cov = np.where(st_debt > 1e6, cash / st_debt, np.nan)
        eff_int = np.where(
            np.isfinite(int_exp_ttm) & (int_exp_ttm > 1e6),
            int_exp_ttm,
            np.where(np.isfinite(fin_exp_ttm) & (fin_exp_ttm > 1e6), fin_exp_ttm, np.nan),
        )
        int_cov = np.where(np.isfinite(eff_int), (opinc_ttm + eff_int) / eff_int, np.nan)
        ar_rev = np.where(rev_ttm > 1e7, ar / rev_ttm, np.nan)
        ar_rev_py = np.where(rev_prev_ttm > 1e7, ar_py / rev_prev_ttm, np.nan)
        ar_rev_chg = ar_rev - ar_rev_py
        q_ni_yoy = np.where(q_ni_py > 1e6, (q_ni - q_ni_py) / q_ni_py, np.nan)
        q_rev_yoy = np.where(q_rev_py > 1e7, (q_rev - q_rev_py) / q_rev_py, np.nan)
        ni_ttm_yoy = np.where(ni_prev_ttm > 1e6, (ni_ttm - ni_prev_ttm) / ni_prev_ttm, np.nan)
        sue_ni_roa = np.where(ta_py > 1e7, (q_ni - q_ni_py) / ta_py, np.nan)
        sue_op_roa = np.where(ta_py > 1e7, (q_op - q_op_py) / ta_py, np.nan)
        non_op_ratio = np.where(ni_ttm > 1e6, (inv_inc_ttm + fv_inc_ttm) / ni_ttm, np.nan)
        cash_ta = np.where(ta > 0, cash / ta, np.nan)
        ib_debt_ta = np.where(ta > 0, ib_debt / ta, np.nan)
        debt_cost = np.where(ib_debt > 1e7, eff_int / ib_debt, np.nan)
        fcf_ta = np.where(ta > 0, fcf_ttm / ta, np.nan)
        ocf_ta = np.where(ta > 0, ocf_ttm / ta, np.nan)

    piv_df["lev"] = lev
    piv_df["accr"] = accr
    piv_df["cash_st_cov"] = cash_st_cov
    piv_df["int_cov"] = int_cov
    piv_df["ar_rev"] = ar_rev
    piv_df["ar_rev_chg"] = ar_rev_chg
    piv_df["q_ni"] = q_ni
    piv_df["q_ni_yoy"] = q_ni_yoy
    piv_df["q_rev_yoy"] = q_rev_yoy
    piv_df["ni_ttm_yoy"] = ni_ttm_yoy
    piv_df["ni_prev_ttm"] = ni_prev_ttm
    piv_df["ocf_prev_ttm"] = ocf_prev_ttm
    piv_df["non_op_ratio"] = non_op_ratio
    piv_df["fcf_ta"] = fcf_ta
    piv_df["ocf_ta"] = ocf_ta
    piv_df["sue_ni_roa"] = sue_ni_roa
    piv_df["sue_op_roa"] = sue_op_roa
    piv_df["ue_op"] = q_op - q_op_py

    piv_df["v_v2_loss_cash"] = (
        (eq <= 0)
        | ((ni_ttm < 0) & (ni_prev_ttm < 0))
        | ((ni_ttm < 0) & (ocf_ttm < 0))
        | ((ocf_ttm < 0) & (ocf_prev_ttm < 0) & (ocf_ta < -0.05))
    ).astype(np.float64)
    piv_df["v_v2_neg_eq"] = (eq <= 0).astype(np.float64)
    piv_df["v_v3_accrual"] = (
        ((accr > 0.12) & (ocf_ttm < 0))
        | ((ar_rev > 0.60) & (ar_rev_chg > 0.15) & (ocf_ttm < ni_ttm * 0.5))
    ).astype(np.float64)
    piv_df["v_v4_debt"] = (
        ((lev > 0.80) & (cash_st_cov < 0.50))
        | ((lev > 0.65) & (int_cov < 1.2) & (ocf_ttm < eff_int * 1.5))
    ).astype(np.float64)
    piv_df["v_v5_cliff"] = (
        ((q_ni_yoy < -0.60) & (q_ni < 0))
        | ((q_rev_yoy < -0.35) & (q_ni_yoy < -0.50))
        | ((ni_ttm_yoy < -0.60) & (q_ni < 0))
    ).astype(np.float64)
    piv_df["v_v6_anom"] = (
        ((non_op_ratio > 0.85) & (ocf_ttm <= 0))
        | ((cash_ta > 0.25) & (ib_debt_ta > 0.30) & (debt_cost > 0.04) & (ocf_ttm < 0))
        | ((fcf_ta < -0.15) & (lev > 0.70))
    ).astype(np.float64)

    return piv_df


def _build_pit_veto_and_sue_matrices(
    panel: dict,
    fin: dict,
    piv_df: pd.DataFrame,
) -> dict:
    """把严格 PIT 财报特征、巨潮风险警示公告与单季 SUE 映射到日频矩阵。"""
    days = panel["days"]
    ids = panel["ids"]
    codes = panel["codes"]
    n_days, n_sec = len(days), len(ids)

    piv_flat = piv_df.sort_values(["security_id", "avail_day", "report_date"], kind="mergesort")
    piv_flat = piv_flat[piv_flat["report_date"] >= piv_flat.groupby("security_id", sort=False)["report_date"].cummax()].copy()
    piv_flat = piv_flat.drop_duplicates(["security_id", "avail_day"], keep="last")
    day_pos = days.searchsorted(piv_flat["avail_day"])
    valid_pos = day_pos < n_days
    piv_flat = piv_flat.loc[valid_pos].copy()
    piv_flat["day_idx"] = day_pos[valid_pos]
    piv_flat = (
        piv_flat.sort_values(["security_id", "day_idx", "report_date"], kind="mergesort")
        .drop_duplicates(["security_id", "day_idx"], keep="last")
        .reset_index(drop=True)
    )

    rr = piv_flat["day_idx"].to_numpy()
    cc = ids.get_indexer(piv_flat["security_id"])
    mat_id = np.full((n_days, n_sec), np.nan, dtype=np.float64)
    mat_id[rr, cc] = np.arange(1, len(piv_flat) + 1, dtype=np.float64)
    active_id_f = pd.DataFrame(mat_id).ffill().to_numpy(copy=True)
    active_id = np.where(np.isfinite(active_id_f), active_id_f, 0.0).astype(np.int64)

    def to_daily(col: str) -> np.ndarray:
        arr = np.concatenate([[np.nan], piv_flat[col].to_numpy(dtype=np.float64)])
        return arr[active_id]

    is_fin = fin["is_financial"]
    non_fin_row = (~is_fin)[None, :]

    V2 = (to_daily("v_v2_loss_cash") == 1.0) & non_fin_row
    V2_neg_eq = (to_daily("v_v2_neg_eq") == 1.0) & non_fin_row
    V3 = (to_daily("v_v3_accrual") == 1.0) & non_fin_row
    V4 = (to_daily("v_v4_debt") == 1.0) & non_fin_row
    V5 = (to_daily("v_v5_cliff") == 1.0)
    V6 = (to_daily("v_v6_anom") == 1.0) & non_fin_row

    # V1: 巨潮风险警示公告(20交易日拦截) + ST/*ST 摘帽后 252 交易日冷却
    code_to_col = {str(c): j for j, c in enumerate(codes)}
    cn_ann = pd.read_parquet(STD_ROOT / "name_history" / "cninfo_announcement_index.parquet")
    cn_ann["announce_date"] = pd.to_datetime(cn_ann["announce_date"]).dt.normalize()
    V1 = np.zeros((n_days, n_sec), dtype=bool)
    warn_kw = cn_ann["keyword"].isin(["实施退市风险警示", "实施其他风险警示"])
    for rec in cn_ann.loc[warn_kw, ["code", "announce_date"]].itertuples(index=False):
        j = code_to_col.get(str(rec.code).zfill(6))
        if j is None:
            continue
        s_i = int(days.searchsorted(rec.announce_date))
        if s_i < n_days:
            V1[s_i : min(n_days, s_i + 20), j] = True

    nh = pd.read_parquet(STD_ROOT / "name_history" / "name_history.parquet").dropna(subset=["valid_from"])
    nh = nh[nh["security_id"].isin(ids)].sort_values("valid_from")
    future_bad60 = np.zeros((n_days, n_sec), dtype=bool)
    for rec in nh.itertuples(index=False):
        bad = (
            rec.risk_status != "NORMAL"
            or bool(rec.delisting_period)
            or "退市" in str(rec.name)
            or str(rec.name).upper().startswith(("ST", "*ST", "SST", "S*ST"))
        )
        if not bad:
            continue
        j = ids.get_loc(rec.security_id)
        s_i = int(days.searchsorted(pd.Timestamp(rec.valid_from)))
        if 0 < s_i <= n_days:
            future_bad60[max(0, s_i - 60) : min(n_days, s_i), j] = True
        if pd.notna(rec.valid_to):
            e_i = int(days.searchsorted(pd.Timestamp(rec.valid_to)))
            if 0 <= e_i < n_days:
                V1[e_i : min(n_days, e_i + 252), j] = True

    sec_df = pd.read_parquet(STD_ROOT / "securities" / "securities.parquet")
    delist_map = (
        sec_df.dropna(subset=["delist_date"])
        .drop_duplicates("security_id", keep="last")
        .set_index("security_id")["delist_date"]
    )
    for sid, ddt in delist_map.items():
        if sid in ids:
            j = ids.get_loc(sid)
            d_i = int(days.searchsorted(pd.Timestamp(ddt)))
            if 0 < d_i <= n_days:
                future_bad60[max(0, d_i - 60) : min(n_days, d_i), j] = True

    # First disclosure per (security_id, report_date) for PEAD event study & strategy
    fd = piv_df.sort_values("avail_day").drop_duplicates(["security_id", "report_date"], keep="first").copy()
    fd = fd.sort_values(["security_id", "report_date"]).reset_index(drop=True)
    fd["ue_op_std"] = fd.groupby("security_id")["ue_op"].transform(lambda s: s.shift(1).rolling(8, min_periods=4).std())
    with np.errstate(divide="ignore", invalid="ignore"):
        fd["sue_op_z"] = np.where(fd["ue_op_std"] > 1e5, fd["ue_op"] / fd["ue_op_std"], np.nan)

    evt_t = days.searchsorted(fd["avail_day"])
    evt_j = ids.get_indexer(fd["security_id"])
    ok_e = (evt_t >= 60) & (evt_t < n_days - 2) & (evt_j >= 0)
    fd = fd.loc[ok_e].copy()
    fd["t"] = evt_t[ok_e]
    fd["j"] = evt_j[ok_e]

    adj_cl = panel["adj_close"]
    hs300 = panel["benchmarks"]["000300"].to_numpy(dtype=np.float64)
    t_arr = fd["t"].to_numpy()
    j_arr = fd["j"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        fd["evt_car1"] = (adj_cl[t_arr, j_arr] / adj_cl[t_arr - 1, j_arr] - 1.0) - (hs300[t_arr] / hs300[t_arr - 1] - 1.0)

    fd_s = fd.sort_values(["security_id", "t", "report_date"]).drop_duplicates(["security_id", "t"], keep="last").reset_index(drop=True)
    pead_id = np.full((n_days, n_sec), np.nan, dtype=np.float64)
    pead_id[fd_s["t"].to_numpy(), fd_s["j"].to_numpy()] = np.arange(1, len(fd_s) + 1, dtype=np.float64)
    pid_f = pd.DataFrame(pead_id).ffill().to_numpy(copy=True)
    pid_i = np.where(np.isfinite(pid_f), pid_f, 0.0).astype(np.int64)

    def map_fd(col: str) -> np.ndarray:
        arr = np.concatenate([[np.nan], fd_s[col].to_numpy(dtype=np.float64)])
        return arr[pid_i]

    return {
        "V1": V1,
        "V2": V2,
        "V2_neg_eq": V2_neg_eq,
        "V3": V3,
        "V4": V4,
        "V5": V5,
        "V6": V6,
        "STRICT": V1 | V2 | V4 | V6,
        "FULL": V1 | V2 | V3 | V4 | V5 | V6,
        "future_bad60": future_bad60,
        "piv_flat": piv_flat,
        "first_disc": fd,
        "pead_daily": {
            "sue_op_roa": map_fd("sue_op_roa"),
            "sue_ni_roa": map_fd("sue_ni_roa"),
            "sue_op_z": map_fd("sue_op_z"),
            "q_rev_yoy": map_fd("q_rev_yoy"),
            "q_ni": map_fd("q_ni"),
            "evt_car1": map_fd("evt_car1"),
            "days_since": np.arange(n_days)[:, None] - map_fd("t"),
        },
    }


# ---------------------------------------------------------------------------
# 3. 本地近期公告流读取（std/announcements + std/disclosures + raw/np_anotice）
# ---------------------------------------------------------------------------

def _load_local_announcement_stream(as_of_day: date, lookback_cal_days: int = 30) -> pd.DataFrame:
    """汇聚本地已落盘全部近期公告流（严格 published_day <= as_of_day），去重返回标准化明细表。"""
    start_day = as_of_day - timedelta(days=lookback_cal_days)
    rows: list[dict] = []

    # 1. std/announcements/day=*.parquet
    ann_files = sorted(glob.glob(str(STD_ROOT / "announcements" / "*.parquet")))
    if ann_files:
        df_a = pd.concat([pd.read_parquet(f) for f in ann_files], ignore_index=True)
        for rec in df_a.itertuples(index=False):
            pub_str = str(getattr(rec, "published_at", "") or "")
            td_str = str(getattr(rec, "trading_date", "") or pub_str[:10])
            if not td_str or len(td_str) < 10:
                continue
            d = date.fromisoformat(td_str[:10])
            if start_day <= d <= as_of_day:
                rows.append({
                    "code": str(rec.code).zfill(6),
                    "name": str(getattr(rec, "name", "") or ""),
                    "title": str(getattr(rec, "title", "") or ""),
                    "category": str(getattr(rec, "category", "") or ""),
                    "event_date": d.isoformat(),
                    "published_at": pub_str,
                    "source": "std/announcements",
                    "url": str(getattr(rec, "url", "") or ""),
                })

    # 2. std/disclosures/day=*/*.parquet (仅提取定期报告更正公告作为会计差错/更正信号)
    disc_files = sorted(glob.glob(str(STD_ROOT / "disclosures" / "**" / "*.parquet"), recursive=True))
    if disc_files:
        df_d = pd.concat([pd.read_parquet(f) for f in disc_files], ignore_index=True)
        if not df_d.empty:
            df_corr = df_d[df_d["notice_kind"].eq("更正")]
            for rec in df_corr.itertuples(index=False):
                pub_ts = pd.Timestamp(rec.published_at).tz_convert(BJ) if pd.notna(rec.published_at) else None
                d = pub_ts.date() if pub_ts is not None else date.fromisoformat(str(rec.day)[:10])
                if start_day <= d <= as_of_day:
                    rows.append({
                        "code": str(rec.code).zfill(6),
                        "name": str(getattr(rec, "name", "") or ""),
                        "title": str(getattr(rec, "title", "") or ""),
                        "category": f"定期报告更正({getattr(rec, 'report_type', '')})",
                        "event_date": d.isoformat(),
                        "published_at": pub_ts.strftime("%Y-%m-%d %H:%M:%S") if pub_ts is not None else d.isoformat(),
                        "source": "std/disclosures",
                        "url": str(getattr(rec, "url", "") or ""),
                    })

    # 3. raw/eastmoney/np_anotice (个股近期公告流缓存)
    np_dir = RAW_ROOT / "eastmoney" / "np_anotice"
    if np_dir.exists():
        for bp in sorted(np_dir.rglob("*.bin")):
            dt_folder = bp.parent.name
            if dt_folder.startswith("dt=") and dt_folder[3:] > as_of_day.isoformat():
                continue
            raw_text = bp.read_text(encoding="utf-8", errors="ignore")
            if not raw_text.startswith("{"):
                continue
            payload = json.loads(raw_text)
            items = (payload.get("data") or {}).get("list") or []
            for it in items:
                nd = str(it.get("notice_date") or "")[:10]
                if len(nd) != 10:
                    continue
                d = date.fromisoformat(nd)
                if not (start_day <= d <= as_of_day):
                    continue
                title = str(it.get("title") or "")
                cols = it.get("columns") or []
                cat = str(cols[0].get("column_name") or "") if cols and isinstance(cols[0], dict) else ""
                art_code = str(it.get("art_code") or "")
                for cinfo in (it.get("codes") or []):
                    code = str(cinfo.get("stock_code") or "").zfill(6)
                    if not code.isdigit():
                        continue
                    rows.append({
                        "code": code,
                        "name": str(cinfo.get("short_name") or ""),
                        "title": title,
                        "category": cat,
                        "event_date": nd,
                        "published_at": str(it.get("display_time") or nd),
                        "source": "raw/eastmoney/np_anotice",
                        "url": f"https://data.eastmoney.com/notices/detail/{code}/{art_code}.html" if art_code else "",
                    })

    if not rows:
        return pd.DataFrame(columns=["code", "name", "title", "category", "event_date", "published_at", "source", "url"])
    df = pd.DataFrame(rows)
    df = df.sort_values(["event_date", "published_at"], ascending=[False, False]).drop_duplicates(
        ["code", "title", "event_date"], keep="first"
    ).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 4. 实时负面排雷否决层：compute_daily_veto_shield(as_of_day)
# ---------------------------------------------------------------------------

def compute_daily_veto_shield(
    as_of_day: str | date | None = None,
    lookback_ann_days: int = 30,
) -> dict:
    """计算指定交易日全市场负面排雷拦截清单与逐票原因（严格 PIT，可直接供 /alpha-rules 与 /candidates 调用）。"""
    latest_str = my._latest_market_date()
    target_day = date.fromisoformat(as_of_day) if isinstance(as_of_day, str) else (as_of_day or date.fromisoformat(latest_str))
    target_str = min(target_day.isoformat(), latest_str)
    target_ts = pd.Timestamp(target_str)

    # 加载全部活跃 A 股元数据
    sec = pd.read_parquet(STD_ROOT / "securities" / "securities.parquet")
    sec = sec[
        sec["instrument_type"].eq("STOCK")
        & sec["exchange"].isin(["SSE", "SZSE"])
        & sec["board"].isin(["MAIN", "CHINEXT", "STAR"])
    ].sort_values("valid_from").drop_duplicates("security_id", keep="last")
    active_sec = sec[
        (sec["list_date"].isna() | (pd.to_datetime(sec["list_date"]) <= target_ts))
        & (sec["delist_date"].isna() | (pd.to_datetime(sec["delist_date"]) > target_ts))
    ].copy()
    ids = pd.Index(sorted(active_sec["security_id"].unique()), name="security_id")
    meta = active_sec.set_index("security_id").reindex(ids)

    ind_map = {}
    if my.INDUSTRY_MAP_PATH.exists():
        sw = pd.read_csv(my.INDUSTRY_MAP_PATH, dtype=str)
        c_col = "证券代码" if "证券代码" in sw.columns else ("code" if "code" in sw.columns else sw.columns[0])
        i_col = "industry" if "industry" in sw.columns else sw.columns[1]
        ind_map = dict(zip(sw[c_col].str.zfill(6), sw[i_col]))

    # 1. ST/*ST 当前风险状态 + 巨潮风险警示公告 + 摘帽 1 年冷却
    nh = pd.read_parquet(STD_ROOT / "name_history" / "name_history.parquet").dropna(subset=["valid_from"])
    nh = nh[nh["security_id"].isin(ids)].copy()
    nh["valid_from"] = pd.to_datetime(nh["valid_from"]).dt.normalize()
    nh["valid_to"] = pd.to_datetime(nh["valid_to"]).dt.normalize()

    cn_ann = pd.read_parquet(STD_ROOT / "name_history" / "cninfo_announcement_index.parquet")
    cn_ann["announce_date"] = pd.to_datetime(cn_ann["announce_date"]).dt.normalize()
    cn_recent = cn_ann[
        cn_ann["keyword"].isin(["实施退市风险警示", "实施其他风险警示"])
        & (cn_ann["announce_date"] <= target_ts)
        & (cn_ann["announce_date"] >= target_ts - pd.Timedelta(days=30))
    ]
    cn_warn_by_code = {str(r.code).zfill(6): (str(r.announce_date.date()), str(r.title)) for r in cn_recent.itertuples(index=False)}

    st_current: dict[str, str] = {}
    st_cooldown: dict[str, str] = {}
    for rec in nh.itertuples(index=False):
        bad = (
            rec.risk_status != "NORMAL"
            or bool(rec.delisting_period)
            or "退市" in str(rec.name)
            or str(rec.name).upper().startswith(("ST", "*ST", "SST", "S*ST"))
        )
        if not bad:
            continue
        if rec.valid_from <= target_ts and (pd.isna(rec.valid_to) or rec.valid_to > target_ts):
            st_current[rec.security_id] = f"当前处于风险警示/退市整理状态({rec.name}/{rec.risk_status})"
        elif pd.notna(rec.valid_to) and target_ts - pd.Timedelta(days=365) <= rec.valid_to <= target_ts:
            st_cooldown[rec.security_id] = f"摘帽未满1年冷却期(原{rec.name}，撤销日{rec.valid_to.date()})"

    # 2. 财报级严格 PIT 排雷（仅需近 4 年财报加速）
    piv_df = _load_extended_pit_filings(ids, target_str)
    latest_fin = (
        piv_df.sort_values(["security_id", "avail_day", "report_date"], kind="mergesort")
        .drop_duplicates("security_id", keep="last")
        .set_index("security_id")
    )

    # 3. 近期公告流负面排雷（V7）
    ann_df = _load_local_announcement_stream(date.fromisoformat(target_str), lookback_cal_days=lookback_ann_days)
    ann_hits_by_code: dict[str, list[dict]] = {}
    for rec in ann_df.itertuples(index=False):
        title = rec.title
        for sub_id, label, sev, pat, excl in LIVE_NEG_PATTERNS:
            if pat.search(title) and (excl is None or not excl.search(title)):
                ann_hits_by_code.setdefault(rec.code, []).append({
                    "sub_rule": sub_id,
                    "label": label,
                    "severity": sev,
                    "event_date": rec.event_date,
                    "title": title,
                    "source": rec.source,
                })
                break

    # 汇总逐票拦截清单
    vetoed_list: list[dict] = []
    rule_counts: dict[str, int] = {k: 0 for k in ["V0_ST_CURRENT", *VETO_RULE_META.keys()]}

    for sid in ids:
        code = str(meta.at[sid, "code"]).zfill(6)
        name = str(meta.at[sid, "name"])
        ind = ind_map.get(code, "其他")
        is_fin_sec = ind in my.FINANCIAL_INDUSTRIES
        triggered: list[str] = []
        reasons: list[str] = []
        sev = "HIGH"

        if sid in st_current:
            triggered.append("V0_ST_CURRENT")
            reasons.append(st_current[sid])
            sev = "CRITICAL"
        if code in cn_warn_by_code:
            ad, ttl = cn_warn_by_code[code]
            triggered.append("V1_RISK_ALERT_COOLDOWN")
            reasons.append(f"近30日巨潮风险警示公告({ad}): {ttl}")
            sev = "CRITICAL"
        elif sid in st_cooldown:
            triggered.append("V1_RISK_ALERT_COOLDOWN")
            reasons.append(st_cooldown[sid])
            sev = "CRITICAL"

        rep_date_str = None
        avail_day_str = None
        if sid in latest_fin.index:
            fr = latest_fin.loc[sid]
            rep_date_str = str(pd.Timestamp(fr["report_date"]).date())
            avail_day_str = str(pd.Timestamp(fr["avail_day"]).date())
            if not is_fin_sec:
                if fr["v_v2_loss_cash"] == 1.0:
                    triggered.append("V2_LOSS_CASH_COLLAPSE")
                    eq_v = fr["equity_parent"]
                    ni_v = fr["net_income_parent_ttm"]
                    ocf_v = fr["operating_cash_flow_ttm"]
                    if pd.notna(eq_v) and eq_v <= 0:
                        reasons.append(f"资不抵债(归母净资产 {eq_v/1e8:.2f}亿)")
                    elif pd.notna(ni_v) and ni_v < 0 and pd.notna(ocf_v) and ocf_v < 0:
                        reasons.append(f"盈利与现金流双负(TTM净利 {ni_v/1e8:.2f}亿, OCF {ocf_v/1e8:.2f}亿)")
                    else:
                        reasons.append(f"连续亏损或连续失血(TTM净利 {ni_v/1e8:.2f}亿, OCF {ocf_v/1e8:.2f}亿)")
                    sev = "CRITICAL"
                if fr["v_v3_accrual"] == 1.0:
                    triggered.append("V3_HIGH_ACCRUAL_AR")
                    reasons.append(
                        f"高应计/应收膨胀(应计率 {fr['accr']*100:.1f}%, 应收/营收 {fr['ar_rev']*100:.1f}%)"
                        if pd.notna(fr["accr"]) and pd.notna(fr["ar_rev"])
                        else "高应计或应收异常膨胀"
                    )
                if fr["v_v4_debt"] == 1.0:
                    triggered.append("V4_DEBT_LIQUIDITY_CRISIS")
                    lev_s = f"{fr['lev']*100:.1f}%" if pd.notna(fr["lev"]) else "N/A"
                    csc_s = f"{fr['cash_st_cov']:.2f}x" if pd.notna(fr["cash_st_cov"]) else "N/A"
                    ic_s = f"{fr['int_cov']:.2f}x" if pd.notna(fr["int_cov"]) else "N/A"
                    reasons.append(f"高杠杆偿债压力(负债率 {lev_s}, 现金短债比 {csc_s}, 利息覆盖 {ic_s})")
                    sev = "CRITICAL"
                if fr["v_v6_anom"] == 1.0:
                    triggered.append("V6_FINANCIAL_ANOMALY")
                    reasons.append("非经营利润虚胖/存贷双高/持续失血财务异常")
            if fr["v_v5_cliff"] == 1.0:
                triggered.append("V5_EARNINGS_CLIFF")
                qy_s = f"{fr['q_ni_yoy']*100:+.1f}%" if pd.notna(fr["q_ni_yoy"]) else "N/A"
                ry_s = f"{fr['q_rev_yoy']*100:+.1f}%" if pd.notna(fr["q_rev_yoy"]) else "N/A"
                reasons.append(f"最新单季业绩断崖恶化(单季净利同比 {qy_s}, 营收同比 {ry_s})")

        if code in ann_hits_by_code:
            triggered.append("V7_LIVE_ANNOUNCEMENT_RISK")
            for ah in ann_hits_by_code[code][:3]:
                reasons.append(f"[{ah['label']} {ah['event_date']}] {ah['title']}")
                if ah["severity"] == "CRITICAL":
                    sev = "CRITICAL"

        if triggered:
            for tr_code in triggered:
                rule_counts[tr_code] = rule_counts.get(tr_code, 0) + 1
            vetoed_list.append({
                "security_id": sid,
                "code": code,
                "name": name,
                "industry": ind,
                "severity": sev,
                "triggered_rules": triggered,
                "rule_count": len(triggered),
                "reasons": reasons,
                "latest_report_date": rep_date_str,
                "avail_day": avail_day_str,
            })

    vetoed_list.sort(key=lambda x: (0 if x["severity"] == "CRITICAL" else 1, -x["rule_count"], x["code"]))
    veto_by_code = {item["code"]: item for item in vetoed_list}

    # 检查既有五项基本面规则当日扫描 Top 候选是否命中排雷盾
    core_intercepts: list[dict] = []
    from invest.modules.screening import alpha_rules as ar_mod
    for rid in CORE_FIVE_WEIGHTS_OFFICIAL:
        res = ar_mod.scan_rule(rid, day=date.fromisoformat(target_str))
        for row in res.get("top") or []:
            c = str(row["code"]).zfill(6)
            if c in veto_by_code:
                core_intercepts.append({
                    "rule_id": rid,
                    "rule_name": CORE_RULE_NAMES.get(rid, rid),
                    "rank": row.get("rank"),
                    "code": c,
                    "name": row.get("name"),
                    "industry": row.get("industry"),
                    "veto_info": veto_by_code[c],
                })

    return {
        "as_of_day": target_str,
        "computed_at": _bj_now_iso(),
        "lookback_ann_days": lookback_ann_days,
        "total_active_a_shares": len(ids),
        "vetoed_count": len(vetoed_list),
        "veto_rate": _clean_float(len(vetoed_list) / max(len(ids), 1), 4),
        "live_announcements_scanned": len(ann_df),
        "by_rule_counts": rule_counts,
        "core_alpha_top_intercepts": core_intercepts,
        "vetoed_stocks": vetoed_list,
    }


# ---------------------------------------------------------------------------
# 5. 实时正向事件扫描：scan_live_positive_events(as_of_day)
# ---------------------------------------------------------------------------

def scan_live_positive_events(
    as_of_day: str | date | None = None,
    pead_lookback_td: int = 30,
    ann_lookback_cal_days: int = 15,
    veto_shield: dict | None = None,
) -> dict:
    """扫描截至 as_of_day 的正向事件池：PEAD 盈余超预期、注销式回购/回购方案、重要股东增持、业绩预增。"""
    latest_str = my._latest_market_date()
    target_day = date.fromisoformat(as_of_day) if isinstance(as_of_day, str) else (as_of_day or date.fromisoformat(latest_str))
    target_str = min(target_day.isoformat(), latest_str)
    target_ts = pd.Timestamp(target_str)

    if veto_shield is None:
        veto_shield = compute_daily_veto_shield(target_str)
    vetoed_codes = {x["code"] for x in veto_shield["vetoed_stocks"]}

    # 1. 公告流正向事件（注销式回购 / 回购方案 / 重要股东增持 / 业绩预增）
    ann_df = _load_local_announcement_stream(date.fromisoformat(target_str), lookback_cal_days=ann_lookback_cal_days)
    sec = pd.read_parquet(STD_ROOT / "securities" / "securities.parquet")
    sec = sec[sec["instrument_type"].eq("STOCK")].sort_values("valid_from").drop_duplicates("code", keep="last")
    code_meta = sec.set_index("code")[["security_id", "name", "exchange", "board"]].to_dict("index")

    ind_map = {}
    if my.INDUSTRY_MAP_PATH.exists():
        sw = pd.read_csv(my.INDUSTRY_MAP_PATH, dtype=str)
        c_col = "证券代码" if "证券代码" in sw.columns else ("code" if "code" in sw.columns else sw.columns[0])
        i_col = "industry" if "industry" in sw.columns else sw.columns[1]
        ind_map = dict(zip(sw[c_col].str.zfill(6), sw[i_col]))

    pos_buckets: dict[str, list[dict]] = {k: [] for k, _, _, _ in LIVE_POS_PATTERNS}
    seen_bucket_code: set[tuple[str, str]] = set()
    for rec in ann_df.itertuples(index=False):
        if rec.code not in code_meta:
            continue
        for ev_type, ev_label, pat, excl in LIVE_POS_PATTERNS:
            if pat.search(rec.title) and (excl is None or not excl.search(rec.title)):
                key = (ev_type, rec.code)
                if key in seen_bucket_code:
                    break
                seen_bucket_code.add(key)
                cm = code_meta[rec.code]
                pos_buckets[ev_type].append({
                    "code": rec.code,
                    "security_id": cm["security_id"],
                    "name": rec.name or cm["name"],
                    "industry": ind_map.get(rec.code, "其他"),
                    "event_type": ev_type,
                    "event_label": ev_label,
                    "event_date": rec.event_date,
                    "title": rec.title,
                    "source": rec.source,
                    "url": rec.url,
                    "veto_passed": rec.code not in vetoed_codes,
                })
                break

    # 2. PEAD 盈余超预期活池（最近 pead_lookback_td 交易日内披露新定期报告）
    cal = pd.DatetimeIndex(
        pd.to_datetime(pd.read_parquet(STD_ROOT / "calendar" / "exchange=CN")["trading_date"])
    ).sort_values()
    cal_le = cal[cal <= target_ts]
    win_start = cal_le[max(0, len(cal_le) - pead_lookback_td)]
    bar_start = cal_le[max(0, len(cal_le) - 90)]

    panel_recent = my._build_clean_stock_panel(str(bar_start.date()), target_str)
    ids_r = panel_recent["ids"]
    days_r = panel_recent["days"]
    piv_r = _load_extended_pit_filings(ids_r, target_str)
    fd_r = piv_r.sort_values("avail_day").drop_duplicates(["security_id", "report_date"], keep="first").copy()
    fd_r = fd_r.sort_values(["security_id", "report_date"]).reset_index(drop=True)
    fd_r["ue_op_std"] = fd_r.groupby("security_id")["ue_op"].transform(lambda s: s.shift(1).rolling(8, min_periods=4).std())
    with np.errstate(divide="ignore", invalid="ignore"):
        fd_r["sue_op_z"] = np.where(fd_r["ue_op_std"] > 1e5, fd_r["ue_op"] / fd_r["ue_op_std"], np.nan)

    recent_fd = fd_r[(fd_r["avail_day"] >= win_start) & (fd_r["avail_day"] <= target_ts)].copy()
    recent_fd = recent_fd.sort_values("avail_day").drop_duplicates("security_id", keep="last")

    adj_cl = panel_recent["adj_close"]
    amt20_last = pd.DataFrame(np.where(panel_recent["tradable"], panel_recent["amt"], 0.0)).rolling(20).mean().iloc[-1].to_numpy()
    vol60_last = pd.DataFrame(adj_cl).pct_change(fill_method=None).rolling(60, min_periods=20).std().iloc[-1].to_numpy()
    hs300 = panel_recent["benchmarks"]["000300"].to_numpy(dtype=np.float64)

    pead_rows: list[dict] = []
    for rec in recent_fd.itertuples(index=False):
        j = ids_r.get_loc(rec.security_id)
        code = str(panel_recent["codes"][j]).zfill(6)
        ind = str(panel_recent["industries"][j])
        if ind in my.FINANCIAL_INDUSTRIES:
            continue
        if not panel_recent["eligible"][-1, j] or amt20_last[j] < 30_000_000:
            continue
        if not (pd.notna(rec.sue_op_roa) and rec.sue_op_roa >= 0.012 and pd.notna(rec.q_ni) and rec.q_ni > 0):
            continue
        if not (pd.notna(rec.q_rev_yoy) and rec.q_rev_yoy >= 0.12 and pd.notna(rec.operating_cash_flow_ttm) and rec.operating_cash_flow_ttm > 0):
            continue
        t_e = int(days_r.searchsorted(rec.avail_day))
        car1 = None
        if 1 <= t_e < len(days_r) and np.isfinite(adj_cl[t_e, j]) and np.isfinite(adj_cl[t_e - 1, j]) and adj_cl[t_e - 1, j] > 0:
            car1 = float((adj_cl[t_e, j] / adj_cl[t_e - 1, j] - 1.0) - (hs300[t_e] / hs300[t_e - 1] - 1.0))
        pead_rows.append({
            "code": code,
            "security_id": rec.security_id,
            "name": str(panel_recent["names"][j]),
            "industry": ind,
            "report_date": str(pd.Timestamp(rec.report_date).date()),
            "avail_day": str(pd.Timestamp(rec.avail_day).date()),
            "sue_op_roa": _clean_float(rec.sue_op_roa, 5),
            "sue_op_z": _clean_float(rec.sue_op_z, 3) if pd.notna(rec.sue_op_z) else None,
            "q_rev_yoy": _clean_float(rec.q_rev_yoy, 4),
            "q_ni_yoy": _clean_float(rec.q_ni_yoy, 4) if pd.notna(rec.q_ni_yoy) else None,
            "evt_car1": _clean_float(car1, 4),
            "vol60": _clean_float(vol60_last[j], 5) if np.isfinite(vol60_last[j]) else None,
            "amt20": _clean_float(amt20_last[j], 0),
            "veto_passed": code not in vetoed_codes,
        })

    pead_df = pd.DataFrame(pead_rows)
    if not pead_df.empty:
        pead_df["score"] = (
            0.40 * pead_df["sue_op_roa"].rank(pct=True)
            + 0.25 * pead_df["q_rev_yoy"].rank(pct=True)
            + 0.20 * pead_df["evt_car1"].fillna(0.0).rank(pct=True)
            + 0.15 * (-pead_df["vol60"].fillna(pead_df["vol60"].median())).rank(pct=True)
        )
        pead_df = pead_df.sort_values(["veto_passed", "score"], ascending=[False, False]).head(30)
        pead_pool = [
            {k: (_clean_float(v, 4) if k == "score" else v) for k, v in row.items()}
            for row in pead_df.to_dict("records")
        ]
    else:
        pead_pool = []

    return {
        "as_of_day": target_str,
        "computed_at": _bj_now_iso(),
        "pead_window_start": str(win_start.date()),
        "ann_window_start": (date.fromisoformat(target_str) - timedelta(days=ann_lookback_cal_days)).isoformat(),
        "counts": {
            "pead_sue_candidates": len(pead_pool),
            "cancel_buyback": len(pos_buckets["CANCEL_BUYBACK"]),
            "buyback_plan_or_first": len(pos_buckets["BUYBACK_PLAN_OR_FIRST"]),
            "insider_increase": len(pos_buckets["INSIDER_INCREASE"]),
            "earnings_pre_up": len(pos_buckets["EARNINGS_PRE_UP"]),
        },
        "pead_sue_pool": pead_pool,
        "cancel_buyback_pool": pos_buckets["CANCEL_BUYBACK"],
        "buyback_plan_pool": pos_buckets["BUYBACK_PLAN_OR_FIRST"][:40],
        "insider_increase_pool": pos_buckets["INSIDER_INCREASE"],
        "earnings_pre_up_pool": pos_buckets["EARNINGS_PRE_UP"],
    }


# ---------------------------------------------------------------------------
# 6. 高速精确等价排分 + 带换手率与暴雷率统计的 11 年回测引擎
# ---------------------------------------------------------------------------

def _cs_rank_rows(mat: np.ndarray, mask: np.ndarray, row_idx: np.ndarray) -> np.ndarray:
    sub = np.where(mask[row_idx] & np.isfinite(mat[row_idx]), mat[row_idx], np.nan)
    return pd.DataFrame(sub).rank(axis=1, pct=True).to_numpy()


def _cs_rank_cash_rows(mat: np.ndarray, mask: np.ndarray, row_idx: np.ndarray) -> np.ndarray:
    m = mask[row_idx]
    sub = np.where(m & np.isfinite(mat[row_idx]), mat[row_idx], np.nan)
    cnt = np.sum(np.isfinite(sub), axis=1, keepdims=True)
    ranks = (pd.DataFrame(sub).rank(axis=1, method="first").to_numpy() - 1.0) / np.maximum(cnt - 1.0, 1.0)
    ranks = np.where(m & np.isfinite(ranks), ranks, np.where(m, 0.5, np.nan))
    return np.where(cnt >= 50, ranks, np.nan)


def _make_buffered_weights_fast(
    score_sub: np.ndarray,
    pool_sub: np.ndarray,
    row_idx: np.ndarray,
    n_days: int,
    industries: np.ndarray,
    top_k: int,
    buffer_mult: float,
    sector_cap: int | None = None,
    exposure: np.ndarray | None = None,
) -> np.ndarray:
    n_sec = score_sub.shape[1]
    weights = np.full((n_days, n_sec), np.nan, dtype=np.float64)
    current_held: list[int] = []
    buf_rank = int(round(top_k * buffer_mult))

    for k, t in enumerate(row_idx):
        valid = pool_sub[k] & np.isfinite(score_sub[k])
        cand_idx = np.where(valid)[0]
        if len(cand_idx) == 0:
            weights[t] = np.zeros(n_sec)
            current_held = []
            continue
        order = cand_idx[np.argsort(-score_sub[k, cand_idx])]
        rank_of = {int(j): r + 1 for r, j in enumerate(order)}

        selected: list[int] = []
        sec_cnt: dict[str, int] = {}

        def can_add(j: int) -> bool:
            if sector_cap is None:
                return True
            ind = str(industries[j])
            return sec_cnt.get(ind, 0) < sector_cap

        def add(j: int) -> None:
            selected.append(j)
            ind = str(industries[j])
            sec_cnt[ind] = sec_cnt.get(ind, 0) + 1

        kept = [j for j in current_held if j in rank_of and rank_of[j] <= buf_rank]
        kept.sort(key=lambda j: rank_of[j])
        for j in kept:
            if len(selected) >= top_k:
                break
            if can_add(j):
                add(j)

        for j in order:
            jj = int(j)
            if len(selected) >= top_k:
                break
            if jj in selected:
                continue
            if can_add(jj):
                add(jj)

        current_held = selected
        exp_t = 1.0 if exposure is None else float(np.clip(exposure[t], 0.0, 1.0))
        row = np.zeros(n_sec)
        if selected and exp_t > 0:
            w_each = exp_t / len(selected)
            for j in selected:
                row[j] = w_each
        weights[t] = row
    return weights


def _backtest_weights_with_turnover(
    panel: dict,
    target_weights: np.ndarray,
    buy_cost: float = 0.0012,
    sell_cost: float = 0.0023,
    delay: int = 1,
    eval_start_idx: int = 0,
) -> tuple[pd.Series, float]:
    """与 multi_year._backtest_weights 撮合逻辑严格一致，额外精确累计双边换手率（年化单边倍数）。"""
    days = panel["days"]
    adj_open = panel["adj_open"]
    adj_close = panel["adj_close"]
    tradable = panel["tradable"]
    lim_up = panel["at_limit_up_open"]
    lim_dn = panel["at_limit_dn_open"]

    n_days, n_sec = adj_close.shape
    nav = np.ones(n_days, dtype=np.float64)
    shares = np.zeros(n_sec, dtype=np.float64)
    cash = 1.0
    last_price = np.full(n_sec, np.nan, dtype=np.float64)

    has_signal = np.any(np.isfinite(target_weights), axis=1)
    active_target = np.zeros(n_sec, dtype=np.float64)
    pending_mask = np.zeros(n_sec, dtype=bool)
    traded_ratio_sum = 0.0

    for t in range(n_days):
        op_t = adj_open[t]
        cl_t = adj_close[t]
        tr_t = tradable[t]
        valid_cl = np.isfinite(cl_t) & (cl_t > 0)
        mark_open = np.where(tr_t & np.isfinite(op_t) & (op_t > 0), op_t, last_price)

        sig_idx = t - delay
        if sig_idx >= 0 and has_signal[sig_idx]:
            w = np.nan_to_num(target_weights[sig_idx], nan=0.0)
            w = np.clip(w, 0.0, 1.0)
            s_w = w.sum()
            if s_w > 1.0:
                w = w / s_w
            active_target = w
            pending_mask = (w > 1e-6) | (shares > 0)

        if np.any(pending_mask):
            held = shares > 0
            port_val = cash + (float(np.sum(shares[held] * mark_open[held])) if np.any(held) else 0.0)
            if port_val > 0:
                target_val = active_target * port_val
                curr_val = np.where(held, shares * mark_open, 0.0)
                diff_val = target_val - curr_val

                settled = pending_mask & (np.abs(diff_val) <= 1e-6) & (~((active_target == 0.0) & held))
                pending_mask[settled] = False

                any_sell_blocked = False
                sell_idx = np.where(pending_mask & held & (diff_val < -1e-6))[0]
                for j in sell_idx:
                    if (not tr_t[j]) or lim_dn[t, j] or (not np.isfinite(op_t[j])) or op_t[j] <= 0:
                        any_sell_blocked = True
                        continue
                    sell_amt = min(-diff_val[j], shares[j] * op_t[j])
                    shares[j] = max(0.0, shares[j] - sell_amt / op_t[j])
                    if active_target[j] <= 1e-9 or shares[j] * op_t[j] < 1e-7:
                        shares[j] = 0.0
                    cash += sell_amt * (1.0 - sell_cost)
                    if t >= eval_start_idx:
                        traded_ratio_sum += sell_amt / port_val
                    pending_mask[j] = False

                buy_idx = np.where(pending_mask & (diff_val > 1e-6))[0]
                if len(buy_idx) > 0 and cash > 1e-7:
                    executable = [
                        (j, diff_val[j]) for j in buy_idx
                        if tr_t[j] and (not lim_up[t, j]) and np.isfinite(op_t[j]) and op_t[j] > 0
                    ]
                    want_total = sum(v for _, v in executable)
                    if want_total > 0:
                        scale = min(1.0, cash / (want_total * (1.0 + buy_cost)))
                        for j, want_v in executable:
                            buy_amt = want_v * scale
                            if buy_amt > 1e-7:
                                shares[j] += buy_amt / op_t[j]
                                cash -= buy_amt * (1.0 + buy_cost)
                                if t >= eval_start_idx:
                                    traded_ratio_sum += buy_amt / port_val
                            if (not any_sell_blocked) and scale >= 0.9999:
                                pending_mask[j] = False

        last_price = np.where(valid_cl, cl_t, last_price)
        held = shares > 0
        stock_val = float(np.sum(shares[held] * last_price[held])) if np.any(held) else 0.0
        nav[t] = cash + stock_val

    years_span = max((days[-1] - days[eval_start_idx]).days / 365.25, 1.0)
    ann_one_way_turnover = (traded_ratio_sum / 2.0) / years_span
    return pd.Series(nav, index=days), ann_one_way_turnover


def _pack_series_metrics(
    nav_s: pd.Series,
    eval_days: pd.DatetimeIndex,
    bench_nav: list[float | None],
    years: list[int],
) -> dict:
    s = nav_s.reindex(eval_days).dropna()
    if len(s) < 2:
        return {}
    s = s / float(s.iloc[0])
    dates = [d.strftime("%Y-%m-%d") for d in eval_days]
    aligned = s.reindex(eval_days).ffill()
    arr = [float(x) if pd.notna(x) else None for x in aligned.to_numpy()]
    oos_i = int(eval_days.searchsorted(my.OOS_START))
    m_all = my.compute_interval_metrics(dates, arr, bench_nav=bench_nav)
    m_is = my.compute_interval_metrics(dates, arr, bench_nav=bench_nav, start_idx=0, end_idx=oos_i - 1)
    m_oos = my.compute_interval_metrics(dates, arr, bench_nav=bench_nav, start_idx=oos_i)
    yearly, win_y = my.compute_yearly_returns(dates, arr, years)
    oos_years = [y for y in years if y >= 2021]
    oos_pos = sum(1 for y in oos_years if yearly.get(str(y)) is not None and yearly[str(y)] > 0)
    return {
        "cagr": m_all["cagr"],
        "total_return": m_all["total_return"],
        "ann_vol": m_all["ann_vol"],
        "sharpe": m_all["sharpe"],
        "max_dd": m_all["max_dd"],
        "calmar": m_all["calmar"],
        "month_win_rate": m_all["month_win_rate"],
        "excess_cagr": m_all["excess_cagr"],
        "win_years": win_y,
        "is_cagr": m_is["cagr"],
        "is_sharpe": m_is["sharpe"],
        "is_dd": m_is["max_dd"],
        "oos_cagr": m_oos["cagr"],
        "oos_sharpe": m_oos["sharpe"],
        "oos_dd": m_oos["max_dd"],
        "oos_win_years": f"{oos_pos}/{len(oos_years)}",
        "yearly": yearly,
    }


def _eval_crash_stats(
    w_mat: np.ndarray,
    crash_mat: np.ndarray,
    eval_start_i: int,
) -> dict:
    n_days = w_mat.shape[0]
    sig_days = np.where(np.any(np.isfinite(w_mat), axis=1))[0]
    sig_days = sig_days[sig_days >= eval_start_i]
    tot_pos, crash_pos = 0, 0
    held_stocks: set[int] = set()
    crashed_stocks: set[int] = set()
    for k, t in enumerate(sig_days):
        t_next = int(sig_days[k + 1]) if k + 1 < len(sig_days) else n_days - 1
        held_j = np.where(w_mat[t] > 1e-6)[0]
        t0_h = min(int(t) + 1, n_days - 1)
        t1_h = min(t_next + 1, n_days)
        for j in held_j:
            jj = int(j)
            tot_pos += 1
            held_stocks.add(jj)
            if np.any(crash_mat[t0_h:t1_h, jj]):
                crash_pos += 1
                crashed_stocks.add(jj)
    return {
        "position_crash_rate": _clean_float(crash_pos / max(tot_pos, 1), 6),
        "crash_positions": crash_pos,
        "total_positions": tot_pos,
        "unique_stock_crash_rate": _clean_float(len(crashed_stocks) / max(len(held_stocks), 1), 6),
        "crashed_unique_stocks": len(crashed_stocks),
        "total_unique_stocks": len(held_stocks),
    }


# ---------------------------------------------------------------------------
# 7. 主研究实证入口：run_phase1_a1_backtest()
# ---------------------------------------------------------------------------

def run_phase1_a1_backtest(save_json: bool = True) -> dict:
    """运行 EV-1/2 全套 11 年严格 PIT 实证（负面排雷消融 + 五项规则对照 + PEAD 独立回测 + 实时扫描）。"""
    end_day_str = my._latest_market_date()
    inventory = inventory_event_sources()

    panel = my._build_clean_stock_panel("2015-01-01", end_day_str)
    days = panel["days"]
    ids = panel["ids"]
    n_days, n_sec = len(days), len(ids)

    fin = my._build_clean_financial_panels(
        days, ids, panel["close"], panel["industries"],
        codes=panel["codes"], actions=panel["actions"],
    )
    piv_df = _load_extended_pit_filings(ids, end_day_str)
    veto_pack = _build_pit_veto_and_sue_matrices(panel, fin, piv_df)

    eval_days = days[days >= my.AXIS_START]
    eval_start_i = int(days.searchsorted(my.AXIS_START))
    years = sorted({int(d.year) for d in eval_days})
    bench_nav, bench_end = my._load_real_hs300(eval_days)
    bench_metrics = my.compute_interval_metrics([d.strftime("%Y-%m-%d") for d in eval_days], bench_nav)

    # 构建暴雷判定矩阵：前瞻 20 个交易日跌幅 > 30% 或未来 60 个交易日内触发 ST/*ST/退市
    adj_cl = panel["adj_close"]
    adj_df = pd.DataFrame(adj_cl)
    fwd20_ret = (adj_df.shift(-20) / adj_df - 1.0).to_numpy()
    fwd60_ret = (adj_df.shift(-60) / adj_df - 1.0).to_numpy()
    crash_mat = (fwd20_ret < -0.30) | veto_pack["future_bad60"]

    amt_trad = np.where(panel["tradable"], panel["amt"], 0.0)
    amt20 = pd.DataFrame(amt_trad).rolling(20).mean().to_numpy()
    ret = adj_df.pct_change(fill_method=None)
    vol20 = ret.rolling(20).std().to_numpy()
    vol60 = ret.rolling(60).std().to_numpy()
    ma60 = adj_df.rolling(60).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        turn_daily = np.where(fin["shares_raw"] > 0, panel["vol"] / fin["shares_raw"], np.nan)
    turn20 = pd.DataFrame(turn_daily).rolling(20).mean().to_numpy()

    base = panel["eligible"] & (panel["age"] >= 120) & (amt20 >= 30_000_000)
    b60 = np.sum(base & (adj_cl > ma60), axis=1) / np.maximum(np.sum(base & np.isfinite(ma60), axis=1), 1)
    exp_smooth = 0.50 + 0.50 * np.clip(0.5 + (b60 - 0.45) / 0.20, 0.0, 1.0)
    ind = panel["industries"]
    non_fin = (~fin["is_financial"])[None, :]
    amt_pct = my._cs_rank(amt20, base)
    pool_trim40 = base & (panel["close"] >= 2.0) & (amt_pct >= 0.40)
    pool_trim20 = base & (amt_pct >= 0.20)
    div_blend = 0.5 * panel["div_12m"] + 0.5 * panel["div_3y"]

    # --- A. 全市场横截面排雷抓雷能力检验 ---
    base_univ = (days >= my.AXIS_START)[:, None] & base
    cs_power: dict[str, dict] = {}
    base_cr = float(crash_mat[base_univ].mean())
    for key, mat in [
        ("V1_RISK_ALERT_COOLDOWN", veto_pack["V1"]),
        ("V2_LOSS_CASH_COLLAPSE", veto_pack["V2"]),
        ("V3_HIGH_ACCRUAL_AR", veto_pack["V3"]),
        ("V4_DEBT_LIQUIDITY_CRISIS", veto_pack["V4"]),
        ("V5_EARNINGS_CLIFF", veto_pack["V5"]),
        ("V6_FINANCIAL_ANOMALY", veto_pack["V6"]),
        ("STRICT_V1_V2_V4_V6", veto_pack["STRICT"]),
        ("FULL_V1_TO_V6", veto_pack["FULL"]),
    ]:
        hit = base_univ & mat
        ok = base_univ & (~mat)
        cr_hit = float(crash_mat[hit].mean()) if hit.sum() else 0.0
        cr_ok = float(crash_mat[ok].mean()) if ok.sum() else 0.0
        cs_power[key] = {
            "blocked_ratio": _clean_float(float(hit.sum() / max(base_univ.sum(), 1)), 5),
            "crash_rate_vetoed": _clean_float(cr_hit, 5),
            "crash_rate_passed": _clean_float(cr_ok, 5),
            "crash_lift_ratio": _clean_float(cr_hit / max(cr_ok, 1e-9), 3),
            "fwd20_ret_vetoed": _clean_float(float(np.nanmean(fwd20_ret[hit])) if hit.sum() else None, 5),
            "fwd20_ret_passed": _clean_float(float(np.nanmean(fwd20_ret[ok])) if ok.sum() else None, 5),
            "fwd20_spread_pass_minus_veto": _clean_float(
                float(np.nanmean(fwd20_ret[ok]) - np.nanmean(fwd20_ret[hit])) if hit.sum() else None, 5
            ),
        }

    # --- B. 快速等价构建 7 条基本面规则权重（仅在调仓日计算横截面排分，数学完全等价） ---
    row_10 = np.arange(120, n_days - 1, 10)
    row_15 = np.arange(120, n_days - 1, 15)
    row_20 = np.arange(120, n_days - 1, 20)

    def build_rule_weights(veto_map: dict[str, np.ndarray | None]) -> dict[str, np.ndarray]:
        def ok_for(rid: str) -> np.ndarray:
            vm = veto_map.get(rid)
            return np.ones((n_days, n_sec), dtype=bool) if vm is None else (~vm)

        w: dict[str, np.ndarray] = {}

        p1 = pool_trim40 & non_fin & np.isfinite(vol20) & ok_for("lowvol_cash_large@1")
        sc1 = 0.6 * _cs_rank_cash_rows(-vol20, p1, row_10) + 0.2 * _cs_rank_cash_rows(fin["ocf_ni"], p1, row_10) + 0.2 * _cs_rank_cash_rows(fin["roe"], p1, row_10)
        w["lowvol_cash_large@1"] = _make_buffered_weights_fast(sc1, p1[row_10], row_10, n_days, ind, top_k=8, buffer_mult=3.0)

        p2 = base & (panel["close"] >= 2.0) & non_fin & np.isfinite(vol20) & ok_for("lowvol_cash_sectorcap@1")
        sc2 = 0.6 * _cs_rank_cash_rows(-vol20, p2, row_10) + 0.2 * _cs_rank_cash_rows(fin["ocf_ni"], p2, row_10) + 0.2 * _cs_rank_cash_rows(fin["roe"], p2, row_10)
        w["lowvol_cash_sectorcap@1"] = _make_buffered_weights_fast(sc2, p2[row_10], row_10, n_days, ind, top_k=8, buffer_mult=3.0, sector_cap=3)

        p3 = base & (panel["div_12m"] >= 0.03) & (panel["div_streak"] >= 1) & ok_for("dividend_lowvol_smooth@1")
        sc3 = 0.5 * _cs_rank_rows(panel["div_12m"], p3, row_10) + 0.5 * _cs_rank_rows(-vol20, p3, row_10)
        w["dividend_lowvol_smooth@1"] = _make_buffered_weights_fast(sc3, p3[row_10], row_10, n_days, ind, top_k=10, buffer_mult=2.0, exposure=exp_smooth)

        p4 = base & (panel["div_12m"] >= 0.03) & (panel["div_streak"] >= 2) & ok_for("dividend_lowvol_hold@1")
        sc4 = 0.3 * _cs_rank_rows(div_blend, p4, row_15) + 0.7 * _cs_rank_rows(-vol60, p4, row_15)
        w["dividend_lowvol_hold@1"] = _make_buffered_weights_fast(sc4, p4[row_15], row_15, n_days, ind, top_k=10, buffer_mult=3.0)

        p7 = base & non_fin & (panel["div_12m"] >= 0.025) & (panel["div_streak"] >= 2) & (fin["ocf_ni"] > 0.75) & (fin["ep"] > 0.04) & ok_for("lowturn_fcf_dividend@1")
        sc7 = (
            0.25 * _cs_rank_rows(div_blend, p7, row_15)
            + 0.20 * _cs_rank_rows(fin["fcf_yield"], p7, row_15)
            + 0.20 * _cs_rank_rows(-turn20, p7, row_15)
            + 0.25 * _cs_rank_rows(-vol60, p7, row_15)
            + 0.10 * _cs_rank_rows(fin["roe"], p7, row_15)
        )
        w["lowturn_fcf_dividend@1"] = _make_buffered_weights_fast(sc7, p7[row_15], row_15, n_days, ind, top_k=12, buffer_mult=3.0, sector_cap=2)

        p8 = pool_trim20 & non_fin & (fin["roe"] > 0.08) & (fin["ocf_ni"] > 0.60) & (fin["leverage"] < 0.75) & ok_for("gross_quality_accrual@1")
        sc8 = (
            0.30 * _cs_rank_rows(fin["gpa"], p8, row_20)
            + 0.25 * _cs_rank_rows(-fin["accruals"], p8, row_20)
            + 0.25 * _cs_rank_rows(fin["fcf_a"], p8, row_20)
            + 0.20 * _cs_rank_rows(-vol60, p8, row_20)
        )
        w["gross_quality_accrual@1"] = _make_buffered_weights_fast(sc8, p8[row_20], row_20, n_days, ind, top_k=12, buffer_mult=3.0, sector_cap=3)

        p9 = pool_trim20 & non_fin & (fin["roa"] > 0.02) & (fin["ocf_ni"] > 0.80) & (fin["ep"] > 0.04) & (fin["bp"] > 0.40) & ok_for("fscore_deep_value@1")
        sc9 = (
            0.20 * _cs_rank_rows(fin["ep"], p9, row_20)
            + 0.15 * _cs_rank_rows(fin["bp"], p9, row_20)
            + 0.15 * _cs_rank_rows(fin["fcf_yield"], p9, row_20)
            + 0.15 * _cs_rank_rows(fin["delta_roe"], p9, row_20)
            + 0.15 * _cs_rank_rows(-fin["asset_growth"], p9, row_20)
            + 0.20 * _cs_rank_rows(-vol60, p9, row_20)
        )
        w["fscore_deep_value@1"] = _make_buffered_weights_fast(sc9, p9[row_20], row_20, n_days, ind, top_k=12, buffer_mult=3.0, sector_cap=2)
        return w

    def uniform_map(vmat: np.ndarray | None) -> dict[str, np.ndarray | None]:
        return {k: vmat for k in CORE_RULE_NAMES if "@" in k}

    adaptive_map = uniform_map(veto_pack["FULL"])
    # 纯红利规则含金融及强周期高息股，只接硬风险底线 V1 + 资不抵债
    adaptive_map["dividend_lowvol_hold@1"] = veto_pack["V1"] | veto_pack["V2_neg_eq"]
    adaptive_map["dividend_lowvol_smooth@1"] = veto_pack["V1"] | veto_pack["V2_neg_eq"]

    scenarios = {
        "base": uniform_map(None),
        "veto_full": uniform_map(veto_pack["FULL"]),
        "veto_strict": uniform_map(veto_pack["STRICT"]),
        "veto_adaptive": adaptive_map,
    }
    ablation_configs = {
        "V1_only": veto_pack["V1"],
        "V2_only": veto_pack["V2"],
        "V3_only": veto_pack["V3"],
        "V4_only": veto_pack["V4"],
        "V5_only": veto_pack["V5"],
        "V6_only": veto_pack["V6"],
    }

    def evaluate_scenario(vmap: dict[str, np.ndarray | None], include_2x: bool = True) -> tuple[dict, dict[str, np.ndarray]]:
        wm = build_rule_weights(vmap)
        out_rules: dict[str, dict] = {}
        navs_1x: dict[str, pd.Series] = {}
        navs_2x: dict[str, pd.Series] = {}
        turn_map: dict[str, float] = {}
        crash_map: dict[str, dict] = {}

        for rid, w in wm.items():
            n1, trn = _backtest_weights_with_turnover(panel, w, buy_cost=0.0012, sell_cost=0.0023, delay=1, eval_start_idx=eval_start_i)
            navs_1x[rid] = n1
            turn_map[rid] = trn
            crash_map[rid] = _eval_crash_stats(w, crash_mat, eval_start_i)
            entry = {
                "rule_id": rid,
                "name": CORE_RULE_NAMES[rid],
                "fee_1x": _pack_series_metrics(n1, eval_days, bench_nav, years),
                "ann_one_way_turnover": _clean_float(trn, 3),
                "crash_stats": crash_map[rid],
            }
            if include_2x:
                n2, _ = _backtest_weights_with_turnover(panel, w, buy_cost=0.0024, sell_cost=0.0046, delay=1, eval_start_idx=eval_start_i)
                navs_2x[rid] = n2
                entry["fee_2x"] = _pack_series_metrics(n2, eval_days, bench_nav, years)
            out_rules[rid] = entry

        df_1x = pd.DataFrame(navs_1x).loc[eval_days]
        df_2x = pd.DataFrame(navs_2x).loc[eval_days] if include_2x else None

        for cname, cw in [("five_core_combo", CORE_FIVE_WEIGHTS_OFFICIAL), ("five_core_equal", CORE_FIVE_WEIGHTS_EQUAL)]:
            c1 = my._combine_navs_fixed(df_1x, cw, rebal_step=20, cost=0.0003)
            c_turn = sum(cw[k] * turn_map[k] for k in cw)
            c_pos = sum(crash_map[k]["crash_positions"] for k in cw)
            t_pos = sum(crash_map[k]["total_positions"] for k in cw)
            entry = {
                "rule_id": cname,
                "name": CORE_RULE_NAMES[cname],
                "fee_1x": _pack_series_metrics(c1, eval_days, bench_nav, years),
                "ann_one_way_turnover": _clean_float(c_turn, 3),
                "crash_stats": {
                    "position_crash_rate": _clean_float(c_pos / max(t_pos, 1), 6),
                    "crash_positions": c_pos,
                    "total_positions": t_pos,
                },
            }
            if include_2x and df_2x is not None:
                c2 = my._combine_navs_fixed(df_2x, cw, rebal_step=20, cost=0.0006)
                entry["fee_2x"] = _pack_series_metrics(c2, eval_days, bench_nav, years)
            out_rules[cname] = entry

        return out_rules, wm

    scenario_results: dict[str, dict] = {}
    base_weights: dict[str, np.ndarray] = {}
    for sname, smap in scenarios.items():
        res_s, wm_s = evaluate_scenario(smap, include_2x=True)
        scenario_results[sname] = res_s
        if sname == "base":
            base_weights = wm_s

    # 6 个单子盾消融矩阵（对组合 + 五项核心规则的独立边际贡献）
    ablation_results: dict[str, dict] = {}
    for aname, amat in ablation_configs.items():
        res_a, _ = evaluate_scenario(uniform_map(amat), include_2x=False)
        ablation_results[aname] = {
            "five_core_combo": res_a["five_core_combo"],
            "five_core_equal": res_a["five_core_equal"],
            "by_rule_cagr_sharpe": {
                rid: {
                    "cagr": res_a[rid]["fee_1x"]["cagr"],
                    "sharpe": res_a[rid]["fee_1x"]["sharpe"],
                    "max_dd": res_a[rid]["fee_1x"]["max_dd"],
                    "crash_positions": res_a[rid]["crash_stats"]["crash_positions"],
                }
                for rid in CORE_FIVE_WEIGHTS_OFFICIAL
            },
        }

    # --- C. 抽取历史上被负面排雷层成功拦截的典型真地雷案例 ---
    intercepted_cases: list[dict] = []
    seen_case: set[tuple[str, str]] = set()
    v_rule_mats = [
        ("V1", veto_pack["V1"]), ("V2", veto_pack["V2"]), ("V3", veto_pack["V3"]),
        ("V4", veto_pack["V4"]), ("V5", veto_pack["V5"]), ("V6", veto_pack["V6"]),
    ]
    for rid in CORE_FIVE_WEIGHTS_OFFICIAL:
        w_base = base_weights[rid]
        sig_days = np.where(np.any(np.isfinite(w_base), axis=1))[0]
        sig_days = sig_days[sig_days >= eval_start_i]
        for t in sig_days:
            held_j = np.where(w_base[t] > 1e-6)[0]
            for j in held_j:
                if veto_pack["FULL"][t, j]:
                    r20 = fwd20_ret[t, j] if np.isfinite(fwd20_ret[t, j]) else None
                    r60 = fwd60_ret[t, j] if np.isfinite(fwd60_ret[t, j]) else None
                    is_bad60 = bool(veto_pack["future_bad60"][t, j])
                    if (r60 is not None and r60 <= -0.25) or (r20 is not None and r20 <= -0.20) or is_bad60:
                        code = str(panel["codes"][j]).zfill(6)
                        ym = str(days[t].date())[:7]
                        if (code, ym) in seen_case:
                            continue
                        seen_case.add((code, ym))
                        hit_v = [vn for vn, vm in v_rule_mats if vm[t, j]]
                        intercepted_cases.append({
                            "date": str(days[t].date()),
                            "rule_id": rid,
                            "rule_name": CORE_RULE_NAMES[rid],
                            "code": code,
                            "name": str(panel["names"][j]),
                            "industry": str(panel["industries"][j]),
                            "veto_rules": hit_v,
                            "fwd20_ret": _clean_float(r20, 4),
                            "fwd60_ret": _clean_float(r60, 4),
                            "future_st_or_delist_60d": is_bad60,
                        })
    intercepted_cases.sort(key=lambda x: (0 if x["future_st_or_delist_60d"] else 1, x["fwd60_ret"] if x["fwd60_ret"] is not None else 0.0))
    intercepted_cases = intercepted_cases[:25]

    # --- D. 正向事件策略 PEAD 11 年严格回测（Event Study + 独立组合 20D/40D/60D） ---
    fd = veto_pack["first_disc"].copy()
    t_arr = fd["t"].to_numpy()
    j_arr = fd["j"].to_numpy()
    hs300 = panel["benchmarks"]["000300"].to_numpy(dtype=np.float64)
    adj_op = panel["adj_open"]
    fd["eligible"] = panel["eligible"][t_arr, j_arr] & (panel["age"][t_arr, j_arr] >= 120) & (amt20[t_arr, j_arr] >= 30_000_000)

    for H in (20, 40, 60):
        t_in = np.minimum(t_arr + 1, n_days - 1)
        t_out = np.minimum(t_arr + 1 + H, n_days - 1)
        ok_h = (
            (t_arr + 1 + H < n_days)
            & panel["tradable"][t_in, j_arr]
            & (~panel["at_limit_up_open"][t_in, j_arr])
            & np.isfinite(adj_op[t_in, j_arr])
            & np.isfinite(adj_cl[t_out, j_arr])
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            r_st = np.where(ok_h, adj_cl[t_out, j_arr] / adj_op[t_in, j_arr] - 1.0, np.nan)
            r_bm = np.where(ok_h, hs300[t_out] / hs300[t_in] - 1.0, np.nan)
        fd[f"ex_{H}"] = r_st - r_bm

    fd_ev = fd[fd["eligible"] & (fd["avail_day"] >= pd.Timestamp("2016-01-01")) & fd["sue_ni_roa"].notna()].copy()
    fd_ev["q_bucket"] = fd_ev.groupby("report_date")["sue_ni_roa"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=["Q1_worst", "Q2", "Q3", "Q4", "Q5_best"]) if len(s) >= 20 else np.nan
    )
    event_study_quintiles: list[dict] = []
    for q_label in ("Q1_worst", "Q2", "Q3", "Q4", "Q5_best"):
        g = fd_ev[fd_ev["q_bucket"] == q_label]
        event_study_quintiles.append({
            "quintile": q_label,
            "count": int(len(g)),
            "excess_20d": _clean_float(float(g["ex_20"].mean()), 5),
            "excess_40d": _clean_float(float(g["ex_40"].mean()), 5),
            "excess_60d": _clean_float(float(g["ex_60"].mean()), 5),
            "win_rate_60d": _clean_float(float((g["ex_60"] > 0).mean()), 4),
        })

    # 独立 PEAD 组合回测（对比：A 原始纯 SUE 滚动池、B 经营利润 SUE + 估值/现金流护栏 + 披露日跳空确认、C 标准化 SUE_Z + 低估低波、以及叠加负面排雷盾）
    pd_d = veto_pack["pead_daily"]
    pead_base = base & (panel["close"] >= 2.0) & non_fin
    pead_strategies: dict[str, dict] = {}

    pead_specs = [
        (
            "pead_pure_sue_ni",
            "纯净利润 SUE 盈余漂移（无估值低波护栏对照）",
            pead_base & (pd_d["days_since"] >= 0) & (pd_d["days_since"] <= 65) & (pd_d["q_ni"] > 0) & (fin["ocf_ni"] > 0.0) & (pd_d["q_rev_yoy"] > 0.10) & np.isfinite(pd_d["sue_ni_roa"]),
            lambda m, r: 0.50 * _cs_rank_rows(pd_d["sue_ni_roa"], m, r) + 0.30 * _cs_rank_rows(pd_d["q_rev_yoy"], m, r) + 0.20 * _cs_rank_rows(pd_d["evt_car1"], m, r),
        ),
        (
            "pead_op_car_value",
            "经营利润 SUE + 披露日跳空确认 + 估值质量护栏",
            pead_base & (pd_d["days_since"] >= 0) & (pd_d["days_since"] <= 75) & (pd_d["q_ni"] > 0) & (fin["ocf_ni"] > 0.60) & (fin["ep"] > 0.035) & (pd_d["evt_car1"] > 0.0) & np.isfinite(pd_d["sue_op_roa"]),
            lambda m, r: 0.35 * _cs_rank_rows(pd_d["sue_op_roa"], m, r) + 0.25 * _cs_rank_rows(pd_d["evt_car1"], m, r) + 0.20 * _cs_rank_rows(fin["ep"], m, r) + 0.20 * _cs_rank_rows(-vol60, m, r),
        ),
        (
            "pead_op_car_value_vetoed",
            "经营利润 SUE + 跳空 + 估值护栏 + 负面排雷盾",
            pead_base & (~veto_pack["FULL"]) & (pd_d["days_since"] >= 0) & (pd_d["days_since"] <= 75) & (pd_d["q_ni"] > 0) & (fin["ocf_ni"] > 0.60) & (fin["ep"] > 0.035) & (pd_d["evt_car1"] > 0.0) & np.isfinite(pd_d["sue_op_roa"]),
            lambda m, r: 0.35 * _cs_rank_rows(pd_d["sue_op_roa"], m, r) + 0.25 * _cs_rank_rows(pd_d["evt_car1"], m, r) + 0.20 * _cs_rank_rows(fin["ep"], m, r) + 0.20 * _cs_rank_rows(-vol60, m, r),
        ),
        (
            "pead_suez_value_lowvol",
            "标准化经营利润 SUE_Z + 低估低波护栏",
            pead_base & (~veto_pack["FULL"]) & (pd_d["days_since"] >= 0) & (pd_d["days_since"] <= 90) & (pd_d["q_ni"] > 0) & (fin["ocf_ni"] > 0.70) & (fin["ep"] > 0.04) & (pd_d["q_rev_yoy"] > 0.0) & np.isfinite(pd_d["sue_op_z"]),
            lambda m, r: 0.30 * _cs_rank_rows(pd_d["sue_op_z"], m, r) + 0.20 * _cs_rank_rows(fin["ep"], m, r) + 0.20 * _cs_rank_rows(pd_d["evt_car1"], m, r) + 0.30 * _cs_rank_rows(-vol60, m, r),
        ),
    ]

    for pid, pname, pmask, score_fn in pead_specs:
        horizons: dict[str, dict] = {}
        for H in (20, 40, 60):
            r_idx = np.arange(240, n_days - 1, H)
            sc_sub = score_fn(pmask, r_idx)
            w_p = _make_buffered_weights_fast(sc_sub, pmask[r_idx], r_idx, n_days, ind, top_k=15, buffer_mult=2.5, sector_cap=3)
            n1, trn = _backtest_weights_with_turnover(panel, w_p, buy_cost=0.0012, sell_cost=0.0023, delay=1, eval_start_idx=eval_start_i)
            n2, _ = _backtest_weights_with_turnover(panel, w_p, buy_cost=0.0024, sell_cost=0.0046, delay=1, eval_start_idx=eval_start_i)
            horizons[f"{H}D"] = {
                "hold_days": H,
                "fee_1x": _pack_series_metrics(n1, eval_days, bench_nav, years),
                "fee_2x": _pack_series_metrics(n2, eval_days, bench_nav, years),
                "ann_one_way_turnover": _clean_float(trn, 3),
                "crash_stats": _eval_crash_stats(w_p, crash_mat, eval_start_i),
            }
        pead_strategies[pid] = {"id": pid, "name": pname, "horizons": horizons}

    # --- E. 实时排雷拦截清单与正向事件池 ---
    live_veto = compute_daily_veto_shield(end_day_str)
    live_pos = scan_live_positive_events(end_day_str, veto_shield=live_veto)

    payload = {
        "schema_version": "phase1_a1_event_veto_v1",
        "generated_at": _bj_now_iso(),
        "data_cutoff": end_day_str,
        "backtest_window": {
            "start_date": "2015-07-01",
            "end_date": end_day_str,
            "is_window": "2015-07-01..2020-12-31",
            "oos_window": f"2021-01-01..{end_day_str}",
            "rf_annual": RF_ANNUAL,
            "fee_1x": {"buy": 0.0012, "sell": 0.0023},
            "fee_2x": {"buy": 0.0024, "sell": 0.0046},
            "execution": "T收盘信号 + T+1开盘价成交 + 涨跌停阻塞 + 含256只退市股",
        },
        "benchmark_hs300": {
            "end_date": bench_end,
            "cagr": bench_metrics["cagr"],
            "sharpe": bench_metrics["sharpe"],
            "max_dd": bench_metrics["max_dd"],
        },
        "data_inventory": inventory,
        "veto_rule_definitions": VETO_RULE_META,
        "cross_sectional_veto_power": {
            "universe": "2015-07-01..最新日 流动合格非ST A股(上市>=120日, 20日均成交>=3000万)",
            "crash_definition": "未来20交易日跌幅>30% 或 未来60交易日内触发ST/*ST/退市",
            "baseline_universe_crash_rate": _clean_float(base_cr, 5),
            "by_shield": cs_power,
        },
        "veto_backtest_comparison": scenario_results,
        "veto_single_rule_ablation": ablation_results,
        "historical_intercepted_landmines": intercepted_cases,
        "pead_backtest": {
            "event_study_eligible_count": int(len(fd_ev)),
            "event_study_window": f"2016-01-01..{end_day_str}",
            "sue_ni_roa_quintiles": event_study_quintiles,
            "strategies": pead_strategies,
        },
        "live_veto_shield": {
            "as_of_day": live_veto["as_of_day"],
            "total_active_a_shares": live_veto["total_active_a_shares"],
            "vetoed_count": live_veto["vetoed_count"],
            "veto_rate": live_veto["veto_rate"],
            "live_announcements_scanned": live_veto["live_announcements_scanned"],
            "by_rule_counts": live_veto["by_rule_counts"],
            "core_alpha_top_intercepts": live_veto["core_alpha_top_intercepts"],
            "sample_critical_top100": live_veto["vetoed_stocks"][:100],
            "vetoed_codes_all": [x["code"] for x in live_veto["vetoed_stocks"]],
        },
        "live_positive_events": live_pos,
    }

    if save_json:
        MODEL_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = MODEL_JSON_PATH.with_name(f".{MODEL_JSON_PATH.name}.{uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, MODEL_JSON_PATH)

    return payload


if __name__ == "__main__":
    result = run_phase1_a1_backtest(save_json=True)
    b = result["veto_backtest_comparison"]["base"]
    f = result["veto_backtest_comparison"]["veto_full"]
    a = result["veto_backtest_comparison"]["veto_adaptive"]
    print(f"Saved: {MODEL_JSON_PATH} ({MODEL_JSON_PATH.stat().st_size:,} bytes)")
    for label, d in [("BASE", b), ("VETO_FULL", f), ("VETO_ADAPTIVE", a)]:
        for k in ("five_core_combo", "five_core_equal"):
            m1 = d[k]["fee_1x"]
            m2 = d[k]["fee_2x"]
            cs = d[k]["crash_stats"]
            print(
                f"  [{label:13s}] {k:16s} 1x: CAGR={m1['cagr']*100:+5.2f}% Shp={m1['sharpe']:.3f} DD={m1['max_dd']*100:6.2f}% "
                f"(IS={m1['is_cagr']*100:+5.2f}% OOS={m1['oos_cagr']*100:+5.2f}%) | "
                f"2x: CAGR={m2['cagr']*100:+5.2f}% Shp={m2['sharpe']:.3f} | "
                f"Turn={d[k]['ann_one_way_turnover']:.2f}x Crash={cs['crash_positions']}/{cs['total_positions']}"
            )
    lv = result["live_veto_shield"]
    lp = result["live_positive_events"]
    print(f"Live Veto ({lv['as_of_day']}): {lv['vetoed_count']}/{lv['total_active_a_shares']} ({lv['veto_rate']*100:.2f}%), core intercepts={len(lv['core_alpha_top_intercepts'])}")
    print(f"Live Pos ({lp['as_of_day']}): {lp['counts']}")
