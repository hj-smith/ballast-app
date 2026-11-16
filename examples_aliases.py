"""INV-011 精确名称别名验收；图片、账户和临时歧义名称全部编造。"""
import sqlite3
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from PIL import Image, ImageDraw, ImageFont

import examples_screenshot as screenshots
from examples_screenshot import account, check, picture
from invest.modules.data import lookup_by_name, rebuild_source_aliases, resolve
from invest.modules.imports import confirm, import_screenshots, list_pending
from invest.modules.imports.staging import confirm_row_security, stage_rows
from invest.platform.runtime.paths import BUSINESS_DB, SYSTEM_ROOT

BJ = timezone(timedelta(hours=8))


def main():
    day = datetime.now(BJ).date()
    print("所有新增账户、截图和歧义别名均为编造数据。")
    rebuild_source_aliases()
    with sqlite3.connect(BUSINESS_DB) as conn:
        count = conn.execute("SELECT count(*) FROM security_alias").fetchone()[0]
        distribution = conn.execute("SELECT source, count(*) FROM security_alias GROUP BY source ORDER BY source").fetchall()
    print(f"别名总数：{count}；来源分布：{distribution}")
    check("重建有来源别名", count > 0, True)
    stock, etf = (resolve("SSE", code, day) for code in ("600036", "513650"))
    state = account("INV-011-别名")
    identity = state.account.account_id
    screenshots.DATA = SYSTEM_ROOT / "scratch" / "INV-011"
    screenshots.DATA.mkdir(parents=True, exist_ok=True)
    first = picture("aliases_first.png", short_name=True)
    before = lookup_by_name("标普500ETF", day)
    batch = import_screenshots([str(first)], identity)
    row = list_pending(batch)[1]
    if before:
        print("实际路径：现有来源或用户确认别名直接精确匹配。")
        check("已有短名匹配", row["normalized_fields"]["security_id"], etf)
    else:
        print("实际路径：新浪没有短名称，首次 PENDING，用户指定 513650 后记住。")
        check("首次短名称待确认", row["row_status"], "PENDING")
        check("用户指定后确认", confirm_row_security(batch, row["row_id"], etf), "CONFIRMED")
        check("确认别名生效", lookup_by_name("标普500ETF", day), [etf])
        with sqlite3.connect(BUSINESS_DB) as conn:
            stored = conn.execute("SELECT source, valid_from FROM security_alias WHERE alias=? AND security_id=?",
                                  ("标普500ETF", etf)).fetchall()
        check("用户别名来源与日期", ("USER_CONFIRMED", day.isoformat()) in stored, True)
    check("确认后可以入账", len(confirm(batch, [row["row_id"]])["applied"]), 1)
    second = screenshots.DATA / "aliases_second.png"
    image = Image.open(first)
    draw = ImageDraw.Draw(image)
    draw.rectangle((30, 345, 1170, 465), fill="white")
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 32)
    for x, text in zip((35, 500, 860), ("标普500ETF", "11,700.00", "+300.00")):
        draw.text((x, 350), text, font=font, fill="black")
    for x, text in zip((35, 330, 620, 910), ("6000", "6000", "1.900", "1.950")):
        draw.text((x, 408), text, font=font, fill="black")
    image.save(second)
    repeated = list_pending(import_screenshots([str(second)], identity))[1]
    check("另一张截图同名自动匹配", (repeated["row_status"], repeated["normalized_fields"]["security_id"],
                                    repeated["normalized_fields"]["qty"]), ("CONFIRMED", etf, 6000))
    for name, expected in (("招 商 银 行", stock), ("标普５００ＥＴＦ南方", etf)):
        check(f"名称规范化 {name}", lookup_by_name(name, day), [expected])
        batch = stage_rows(identity, [{"证券名称": name, "qty": "100", "statement_as_of": day.isoformat()}],
                           "POSITION_SNAPSHOT", "generic")
        check("文件按名称识别", list_pending(batch)[0]["normalized_fields"]["security_id"], expected)
    alias = "INV011同名" + uuid4().hex
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(BUSINESS_DB) as conn:
        conn.executemany("INSERT INTO security_alias VALUES (?, ?, 'INV011_EXAMPLE', ?, ?, ?)",
                         [(alias, stock, day.isoformat(), (day + timedelta(days=1)).isoformat(), now),
                          (alias, etf, day.isoformat(), (day + timedelta(days=1)).isoformat(), now)])
    candidates = sorted([stock, etf])
    check("同名多候选", lookup_by_name(alias, day), candidates)
    batch = stage_rows(identity, [{"name": alias, "qty": "100", "statement_as_of": day.isoformat()}],
                       "POSITION_SNAPSHOT", "generic")
    row = list_pending(batch)[0]
    check("歧义行待确认", row["row_status"], "PENDING")
    reason = row["field_states"]["security_id"]["reason"]
    print("歧义原因：" + reason)
    check("原因列出两个候选", all(candidate in reason for candidate in candidates), True)
    check("区间右端不生效", lookup_by_name(alias, day + timedelta(days=1)), [])
    check("用户指定消除歧义", confirm_row_security(batch, row["row_id"], stock), "CONFIRMED")
    with sqlite3.connect(BUSINESS_DB) as conn:
        conn.execute("DELETE FROM security_alias WHERE alias=?", (alias,))
    check("临时别名清理", lookup_by_name(alias, day), [])
    rebuild_source_aliases()
    check("重建保留用户短名", lookup_by_name("标普500ETF", day), [etf])
    print("验收通过：来源重建、用户确认、再次截图、名称规范化、文件名称匹配、多候选和生效区间全部实际 = 期望。")


if __name__ == "__main__":
    main()
