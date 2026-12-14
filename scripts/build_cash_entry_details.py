"""从月度现金建仓逐日账生成损益和回撤明细，按原表日期逐一校验。"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


SCHEMES = {
    "fund_reference": "reference", "fund_public_core": "core", "fund_w147_boost": "strong",
    "fund_public_boost": "boost", "fund_public_three": "three", "fund_joint_three": "joint",
}
ROTATION_SCHEMES = {f"fund_{key}": key for key in ("iv05", "iv10", "iv15", "iv20", "iv25", "gvz10", "gvz20", "iv2015")}
HIGH52_SCHEMES = {f"fund_{key}": key for key in (
    "iv2052", "iv205202", "bg_pub12_iv20", "bg_pub12_high52", "bg_pub12_high5202",
    "bg_gate15_high52", "bg_gate15_high5202",
)}
MAINLINE_SCHEMES = {f"fund_{key}": key for key in ("main_towdro", "main_breadth", "main_online", "main_synergy", "main_top12", "main_boost_gate")}
V2_FAMILY_SCHEMES = {f"fund_{key}": key for key in ("v2_reserve", "v2_blend", "v2_three", "v2_smooth", "v2_mm63", "v2_core", "v2_boost")}
LABELS = ["股票", "标普500", "纳斯达克100", "黄金", "商品", "国债", "现金利息", "交易费用"]
GAINS = {
    "real": ["gain513500", "gain513100", "gain518880", "gain160216", "gain511090", "gain511260", "gain511010"],
    "proxy": ["gain_sp500_cny_tr", "gain_ndx100_cny_tr", "gain_gold_cny_tr", "gain_commodity_cny_tr",
              "gain_bond30y_tr", "gain_bond10y_tr", "gain_bond5y_tr"],
}


def drawdown(nav, capital):
    depth = nav / nav.cummax() - 1
    trough = depth.idxmin()
    if depth.at[trough] == 0:
        return None
    peak = nav.loc[:trough].iloc[::-1].idxmax()
    high = nav.at[peak]
    recovered = nav.loc[trough:].ge(high)
    recovery = recovered.idxmax() if recovered.any() else None
    return dict(peak=str(peak.date()), trough=str(trough.date()), recovery=str(recovery.date()) if recovery else None,
                days=((recovery or nav.index[-1]) - peak).days, loss_cents=round(float(high - nav.at[trough]) * capital * 100))


def daily_parts(ledger, basis):
    gains = GAINS[basis]
    stocks = ledger.stock_gain + ledger.gain_hs300 if basis == "proxy" else ledger.stock_gain
    daily = np.column_stack([stocks, ledger[gains[:4]], ledger[gains[4:]].sum(axis=1),
                             ledger.interest, -(ledger.stock_fee + ledger.fund_fee)])
    return pd.DataFrame(daily.cumsum(axis=0), index=ledger.index)


def build(source, path):
    raw = path.read_bytes()
    history = json.loads(raw)
    scheme, capital = history["scheme"], history["capital"]
    if path.stem != f"{scheme}_{capital}":
        raise ValueError(f"方案或本金与文件名不符 {path}")
    contributions, episodes = {}, {}
    for basis, periods in history["windows"].items():
        case = {"real": "normal", "proxy": "proxy"}[basis]
        groups = {}
        contributions[basis] = {term: [] for term in periods}
        episodes[basis] = {term: [] for term in periods}
        for term, rows in periods.items():
            for index, row in enumerate(rows):
                groups.setdefault(row["start"], []).append((term, index, row))
        values = {}
        for start, group in groups.items():
            route = (V2_FAMILY_SCHEMES[scheme] if scheme in V2_FAMILY_SCHEMES
                     else MAINLINE_SCHEMES[scheme] if scheme in MAINLINE_SCHEMES
                     else HIGH52_SCHEMES[scheme] if scheme in HIGH52_SCHEMES
                     else ROTATION_SCHEMES[scheme] if scheme in ROTATION_SCHEMES else SCHEMES[scheme])
            book = f"{case}_{start[:7].replace('-', '')}_{capital}_{route}"
            book_dir = "entry_books" if scheme in MAINLINE_SCHEMES or scheme in V2_FAMILY_SCHEMES else "books"
            ledger = pd.read_parquet(source / book_dir / f"{book}_ledger.parquet").set_index("date")
            if str(ledger.index[0].date()) != start or ledger.nav.iat[0] != 1:
                raise ValueError(f"建仓日或期初净值不符 {book}")
            parts = daily_parts(ledger, basis)
            for term, index, row in group:
                end = pd.Timestamp(row["end"])
                nav = ledger.nav.loc[:end]
                cents = [round(float(item) * 100) for item in parts.loc[end]]
                if (abs(nav.at[end] * capital - row["final"]) > .005001
                        or round(float((nav / nav.cummax() - 1).min()), 10) != row["dd"]
                        or cents[-1] != -round(row["fees"] * 100)
                        or abs(round(row["final"] * 100) - capital * 100 - sum(cents)) > 4):
                    raise ValueError(f"期末资产、回撤或损益不符 {book} {row['end']}")
                values[term, index] = cents, drawdown(nav, capital)
        for term, rows in periods.items():
            for index in range(len(rows)):
                cents, episode = values[term, index]
                contributions[basis][term].append(cents)
                episodes[basis][term].append(episode)
    fingerprint = sha256(raw).hexdigest()
    return {
        "contributions": dict(source_sha256=fingerprint, labels=LABELS, windows=contributions),
        "drawdowns": dict(source_sha256=fingerprint, windows=episodes),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="含 books 子目录的建仓回测目录")
    parser.add_argument("catalog", type=Path, help="含各方案和本金 JSON 的月度建仓目录")
    parser.add_argument("output", type=Path, help="验收用的新输出目录")
    parser.add_argument("--rotation", action="store_true", help="复算美股与黄金隐波方案的建仓账")
    parser.add_argument("--high52", action="store_true", help="复算 52 周高点两套观察方案的建仓账")
    parser.add_argument("--mainline", action="store_true", help="复算主线前沿研究观察方案的建仓账")
    parser.add_argument("--v2-family", action="store_true", help="复算全家族 2.0 研究观察方案的建仓账")
    args = parser.parse_args()
    target_schemes = (HIGH52_SCHEMES if args.high52 else V2_FAMILY_SCHEMES if args.v2_family else MAINLINE_SCHEMES if args.mainline
                      else ROTATION_SCHEMES if args.rotation else SCHEMES)
    for scheme in target_schemes:
        for capital in (1000000, 3000000):
            path = args.catalog / f"{scheme}_{capital}.json"
            for kind, payload in build(args.source, path).items():
                destination = args.output / kind / path.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("x", encoding="utf8") as stream:
                    json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            print(path.name, "已核对", flush=True)


if __name__ == "__main__":
    main()
