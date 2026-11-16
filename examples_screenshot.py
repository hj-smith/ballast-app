"""INV-009 实际本机 OCR 验收：所有图片与账户均为编造数据。"""
import hashlib
import json
import sqlite3
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageDraw, ImageFont

from invest.modules.data import lookup_by_name, resolve
from invest.modules.imports import confirm, import_screenshots, list_pending
from invest.modules.ledger import Account, AccountState, init_schema, load_state, save_state
from invest.platform.runtime.paths import ACCOUNTS_DB, SYSTEM_ROOT

DATA = SYSTEM_ROOT / "examples_data"
DAY = date(2026, 11, 16)


def check(label, actual, expected):
    print(f"{label}：实际 {actual} / 期望 {expected}；实际 = 期望：{actual == expected}")
    assert actual == expected, label


def picture(filename, wrong_price=False, short_name=False):
    image = Image.new("RGB", (1200, 690), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 32)
    small = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 25)
    draw.text((35, 18), "虚构持仓示例（全部数据编造）", font=font, fill="black")
    for x, text in zip((35, 500, 860), ("名称", "市值", "盈亏")):
        draw.text((x, 80), text, font=small, fill="black")
    for x, text in zip((35, 330, 620, 910), ("数量", "可用", "成本", "现价")):
        draw.text((x, 120), text, font=small, fill="black")
    holdings = [("招商银行", "43,400.00", "+3,400.00", "1000", "800", "40.000", "48.400" if wrong_price else "43.400"),
                ("标普500ETF" if short_name else "标普500ETF南方", "9,750.00", "+250.00", "5000", "5000", "1.900", "1.950"),
                ("测试科技", "1,200.00", "-100.00", "100", "100", "13.000", "12.000")]
    for index, row in enumerate(holdings):
        y = 190 + index * 160
        for x, text in zip((35, 500, 860), row[:3]):
            draw.text((x, y), text, font=font, fill="black")
        for x, text in zip((35, 330, 620, 910), row[3:]):
            draw.text((x, y + 58), text, font=font, fill="black")
        draw.line((30, y + 115, 1160, y + 115), fill="#dddddd", width=1)
    DATA.mkdir(exist_ok=True)
    path = DATA / filename
    image.save(path)
    return path


def account(label):
    state = AccountState(Account(f"INV-009-虚构-{label}-{uuid4().hex[:12]}", "REAL",
                                 opening_cash=Decimal("100000"), opening_as_of=DAY))
    with sqlite3.connect(ACCOUNTS_DB) as conn:
        init_schema(conn)
        save_state(conn, state)
    conn.close()
    return state


def restored(state):
    with sqlite3.connect(ACCOUNTS_DB) as conn:
        loaded = load_state(conn, state.account.account_id, state.rules)
    conn.close()
    return loaded


def main():
    print("所有图片由 Pillow 合成，内容与账户全部编造；OCR 仅在本机 CPU 执行。")
    good = picture("inv009_positions.png")
    bad = picture("inv009_inconsistent.png", wrong_price=True)
    state = account("持仓")
    batch = import_screenshots([str(good)], state.account.account_id)
    rows = list_pending(batch)
    print("OCR 原文：\n" + rows[0]["raw_fields"]["ocr_text"])
    check("三行状态", [row["row_status"] for row in rows], ["CONFIRMED", "CONFIRMED", "PENDING"])
    stock, etf = (resolve("SSE", code, DAY) for code in ("600036", "513650"))
    check("两只名称匹配", [row["normalized_fields"]["security_id"] for row in rows], [stock, etf, None])
    check("两只置信度至少 0.9", all(row["normalized_fields"]["confidence"] >= 0.9 for row in rows[:2]), True)
    check("两只算术一致", all(all(row["raw_fields"]["arithmetic_checks"].values()) for row in rows[:2]), True)
    check("未知证券保留", rows[2]["raw_fields"]["name"], "测试科技")
    check("原图 SHA256", rows[0]["raw_fields"]["image_sha256"], hashlib.sha256(good.read_bytes()).hexdigest())
    with sqlite3.connect(ACCOUNTS_DB) as conn:
        source, raw = conn.execute("SELECT source_kind, raw_content FROM imports_batch WHERE batch_id=?", (batch,)).fetchone()
    conn.close()
    check("材料来源与 OCR 原文", (source, json.loads(raw)[0]["ocr_text"] == rows[0]["raw_fields"]["ocr_text"]), ("IMAGE", True))
    check("确认前没有入账", restored(state).lots, [])

    print("例 2：现价与市值、盈亏不一致")
    inconsistent = import_screenshots([str(bad)], state.account.account_id)
    bad_rows = list_pending(inconsistent)
    check("错误行置信度下降", bad_rows[0]["normalized_fields"]["confidence"] < 0.7, True)
    check("相关数值字段待确认", [bad_rows[0]["field_states"][field]["status"] for field in
                                ("qty", "sellable_qty", "cost_price", "price", "market_value", "unrealized_pnl")], ["PENDING"] * 6)
    check("错误价格保留原文", bad_rows[0]["raw_fields"]["price"], "48.400")
    check("错误行不能自动入账", len(confirm(inconsistent, [bad_rows[0]["row_id"]])["pending"]), 1)
    check("错误行未造持仓", restored(state).lots, [])

    print("例 3：同图重复导入")
    repeated = import_screenshots([str(good)], state.account.account_id)
    with sqlite3.connect(ACCOUNTS_DB) as conn:
        status = conn.execute("SELECT status FROM imports_batch WHERE batch_id=?", (repeated,)).fetchone()[0]
    conn.close()
    check("重复文件状态", status, "DUPLICATE_FILE")
    check("重复文件不入账", confirm(repeated)["status"], "重复文件")
    check("确认原批次前仍为空", restored(state).lots, [])

    print("例 4：确认原批次后两只 OPENING")
    result = confirm(batch)
    check("入账两行、待确认一行", (len(result["applied"]), len(result["pending"])), (2, 1))
    loaded = restored(state)
    check("证券 / 来源 / 数量 / 成本", [(lot.security_id, lot.origin, lot.qty_remaining, lot.cost_basis) for lot in loaded.lots],
          [(stock, "OPENING", 800, Decimal("32000.000")), (stock, "OPENING", 200, Decimal("8000.000")),
           (etf, "OPENING", 5000, Decimal("9500.000"))])  # 期初按截图"可用"拆成今日可卖 / 次日可卖（掌门 11-17）
    check("再次确认不加仓", confirm(batch)["applied"], [])
    check("重复文件确认后账本不变", (confirm(repeated)["status"], restored(state) == loaded), ("重复文件", True))

    print("补核：多图批次，先前导过的图片逐图去重")
    multi = import_screenshots([str(good), str(bad)], state.account.account_id)
    check("重复图片不进入待确认列表", list_pending(multi), [])
    check("多图重复不入账", confirm(multi)["applied"], [])
    print("补核：卡中 ETF 短名称按精确别名查询")
    short = picture("inv009_short_name.png", short_name=True)
    short_batch = import_screenshots([str(short)], state.account.account_id)
    short_row = list_pending(short_batch)[1]
    aliases = lookup_by_name("标普500ETF", datetime.now(timezone(timedelta(hours=8))).date())
    expected_short = ("标普500ETF", "CONFIRMED", aliases[0]) if len(aliases) == 1 else ("标普500ETF", "PENDING", None)
    check("短名称原文与状态", (short_row["raw_fields"]["name"], short_row["row_status"], short_row["normalized_fields"]["security_id"]),
          expected_short)
    print("验收通过：三个虚构持仓、错误现价、重复图片、OPENING 入账、多图去重与精确名称匹配全部实际 = 期望。")


if __name__ == "__main__":
    main()
