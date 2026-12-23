"""历史名称与风险警示状态：回测和模拟撮合要知道"那一天这只股票叫什么、是不是 ST"。

依据 INV-008 卡（深市）与 INV-018 卡（沪市、北交所、深市"从没改过名"）：

- std 表 `数据/std/name_history/name_history.parquet`，一行一个区间：`security_id`、`name`、
  `risk_status`、`delisting_period`、`valid_from`、`valid_to`（当前区间为空）、`source`、
  `raw_ref`、`fetched_at`。区间左闭右开：`valid_from ≤ 日 < valid_to`，与 `securities` 的
  SCD 口径一致。
- 对外三个查询：`name_on(sid, 日)`、`risk_status_on(sid, 日)`（查不到历史返回 None，不当正常股）、
  `observed_from(sid)`（有历史记录覆盖的最早日期）。

来源（按卡的优先级，全部官方）：
1. 深交所官方"简称变更"表（市场数据 → 股票数据 → 名称变更）：
   `https://www.szse.cn/api/report/ShowReport?SHOWTYPE=xlsx&CATALOGID=SSGSGMXX&TABKEY=tab2`，
   xlsx 字段原文 `变更日期`、`证券代码`、`证券简称`、`变更前简称`、`变更后简称`；
   全量 7505 行 / 3130 只（1994-01-03 起）。变更生效日 = `变更日期`，当日开盘起生效；
   一段 = [变更日期, 下一个变更日期)。最早一段的名称取该只最早一条的 `变更前简称`，
   起始日取主数据的上市日（上市当天就是这个名字）。
   深交所这张表 1994-01-03 起是全量记录，没有记录的证券 = 上市以来一直是现在的名字，
   戴帽一定伴随改名，所以也从没戴过帽 → 按"上市日起一段、当前名称、NORMAL"补上，
   source 记 `SZSE_NO_CHANGE_RECORD`。
2. 上交所 / 北交所官方公告（巨潮资讯，证监会指定信息披露平台，覆盖两所全部公告）：
   `http://www.cninfo.com.cn/new/hisAnnouncement/query` 按标题关键词
   `实施退市风险警示`／`撤销退市风险警示`／`实施其他风险警示`／`撤销其他风险警示`／
   `证券简称变更` 检索，只留"决定生效"的那一类公告（去掉申请、进展、可能、提示、审议）。
   公告 PDF 正文里的"实施/撤销风险警示的起始日：X 年 X 月 X 日"、"简称由“A”变更为“B”"
   直接给出生效日与新简称；正文没写生效日的，按公告日的下一交易日并标出。
   每段 source 写公告号 `CNINFO:<announcementId>`。
   巨潮上交所公告存档从 2003 年才有内容（1998—2002 检索结果 0 条），所以
   "没有公告记录" 只在 2003-01-01 之后成立：没有公告的沪市 / 北交所证券按
   "max(上市日, 2003-01-01) 起一段、官方现行简称、NORMAL" 补上，source 记
   `CNINFO_NO_TRANSITION`；2003 年以前不冒充有记录。

风险警示状态从名称推：简称以 `*ST` 开头 → `*ST`（退市风险警示），`ST` 开头 → `ST`
（其他风险警示），否则 `NORMAL`；取值照 `种子/A股交易规则种子.csv` 的 risk_status 写法
（种子 limit_policy 行写的是 `ST|*ST`）。历史名里还有 S 股标记（`SST华塑`、`S*ST聚友`、
`S ST华新`），S 不算名称的一部分，剥掉前导 S 再判，否则这些戴帽期间会被误判成 NORMAL。
名称带"退"的是退市整理期，风险警示口径里没有这一档，记 `NORMAL` 并另给布尔列
`delisting_period`。
"""
from __future__ import annotations

import io
import re
import time
import zlib
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from invest.platform.persistence.files import write_parquet
from invest.modules.data.securities import STD_SECURITIES_PATH
from invest.platform.calendar.trading_calendar import next_trading_day
from invest.platform.persistence.raw import write_http_bytes
from invest.platform.runtime.paths import STD_ROOT

STD_NAME_HISTORY_PATH = STD_ROOT / "name_history" / "name_history.parquet"
CNINFO_TRANSITION_CACHE_PATH = STD_ROOT / "name_history" / "cninfo_transitions.parquet"
CNINFO_INDEX_CACHE_PATH = STD_ROOT / "name_history" / "cninfo_announcement_index.parquet"
COLUMNS = ["security_id", "name", "risk_status", "delisting_period", "valid_from", "valid_to",
           "source", "raw_ref", "fetched_at"]
DATE_COLUMNS = ["valid_from", "valid_to"]
PAUSE_SECONDS = 1.0
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")

# 深交所：名称变更 xlsx，TABKEY tab1=全称变更、tab2=简称变更（本卡只用 tab2）。
SZSE_NAME_CHANGE_URL = "https://www.szse.cn/api/report/ShowReport"
SZSE_NAME_CHANGE_PARAMS = {"SHOWTYPE": "xlsx", "CATALOGID": "SSGSGMXX", "TABKEY": "tab2",
                           "random": "0.1"}
SZSE_NAME_CHANGE_HEADERS = {"Referer": "https://www.szse.cn/www/market/stock/changename/index.html",
                            "User-Agent": USER_AGENT}
SZSE_SOURCE = "SZSE_SSGSGMXX_TAB2"
SZSE_NO_CHANGE_SOURCE = "SZSE_NO_CHANGE_RECORD"
# 上交所：股票列表（主板 A 股 + 科创板），只用来核对"现在是不是 ST"、取官方现行简称。
SSE_STOCK_LIST_URL = "https://query.sse.com.cn/sseQuery/commonQuery.do"
SSE_STOCK_TYPES = ("1", "8")           # 1=主板A股，8=科创板
SSE_STOCK_LIST_PARAMS = {
    "REG_PROVINCE": "", "CSRC_CODE": "", "STOCK_CODE": "",
    "sqlId": "COMMON_SSE_CP_GPJCTPZ_GPLB_GP_L", "COMPANY_STATUS": "2,4,5,7,8",
    "type": "inParams", "isPagination": "true", "pageHelp.cacheSize": "1",
    "pageHelp.beginPage": "1", "pageHelp.pageSize": "10000", "pageHelp.pageNo": "1",
    "pageHelp.endPage": "1",
}
SSE_STOCK_LIST_HEADERS = {"Referer": "https://www.sse.com.cn/assortment/stock/list/share/",
                          "User-Agent": USER_AGENT}
SSE_RISK_WARNING_STATE = "8"            # STATE_CODE_STOCK 8=风险警示（4=正常）
# 巨潮资讯：两所公告查询（上交所、北交所）。
CNINFO_QUERY_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
CNINFO_STATIC_URL = "http://static.cninfo.com.cn/"
CNINFO_HEADERS = {"User-Agent": USER_AGENT,
                  "Referer": "http://www.cninfo.com.cn/new/commonUrl?url=disclosure/list/notice"}
CNINFO_KEYWORDS = ("实施退市风险警示", "撤销退市风险警示", "实施其他风险警示",
                   "撤销其他风险警示", "证券简称变更")
CNINFO_PLATES = (("sh", "SSE"), ("bj", "BSE"))
CNINFO_SEARCH_START = "1990-12-01"
CNINFO_TITLE_SKIP = ("申请", "进展", "可能", "提示", "说明", "回复", "问询", "决定", "关注函",
                     "终止", "存在", "第二次", "第三次", "第一次")
CNINFO_RENAME_SKIP = ("审议", "拟变更", "董事会", "进展", "问询", "回复", "终止", "决定")
# 巨潮上交所公告存档从 2003 年才有内容，2003 以前"没有记录"不能当"没戴过帽"。
CNINFO_ARCHIVE_START = date(2003, 1, 1)
NO_TRANSITION_SOURCE = "CNINFO_NO_TRANSITION"
PARSER_VERSION = "v7"
EXCHANGE_CALENDAR = {"SSE": "SSE", "SZSE": "SZSE", "BSE": "BSE"}
BEIJING = timezone(timedelta(hours=8))


def _strip_s_flag(name: str) -> tuple[str, bool]:
    """剥掉 S 股标记（SST华塑、S*ST聚友、S ST华新）里的前导 S；返回名称与是否剥过。"""
    text = str(name).replace(" ", "")
    if text.startswith("S") and text[1:].startswith(("*ST", "ST")):
        return text[1:], True
    return text, False


def _risk_status_from_name(name: str) -> str:
    """按简称前缀判风险警示状态；S 股标记剥掉再判。"""
    text, _ = _strip_s_flag(name)
    if text.startswith("*ST"):
        return "*ST"
    if text.startswith("ST"):
        return "ST"
    return "NORMAL"


def _is_delisting_period(name: str) -> bool:
    """退市整理期的简称带"退"（退市海润），种子口径里没有这一档，单列布尔列。"""
    return "退" in str(name)


def _szse_name_changes() -> tuple[pd.DataFrame, str]:
    """深交所官方简称变更全量（一次 xlsx），原文落 raw 层，返回表和 raw 路径。"""
    requested_at = datetime.now(timezone.utc)
    urls = (SZSE_NAME_CHANGE_URL, SZSE_NAME_CHANGE_URL.replace("https://", "http://", 1))
    response, used_url, last_err = None, SZSE_NAME_CHANGE_URL, None
    for url in urls:
        headers = {**SZSE_NAME_CHANGE_HEADERS,
                   "Referer": SZSE_NAME_CHANGE_HEADERS["Referer"].replace("https://", "http://", 1) if url.startswith("http://") else SZSE_NAME_CHANGE_HEADERS["Referer"]}
        for attempt in range(2):
            try:
                response = requests.get(url, params=SZSE_NAME_CHANGE_PARAMS, headers=headers, timeout=60)
                response.raise_for_status()
                used_url = url
                break
            except (requests.exceptions.RequestException, OSError) as exc:
                last_err = exc
                if attempt == 0:
                    time.sleep(1.5)
        if response is not None:
            break
    if response is None:
        raise last_err
    raw_ref = str(write_http_bytes("szse", "name_change", used_url,
                                   SZSE_NAME_CHANGE_PARAMS, response.content,
                                   requested_at, response.status_code))
    frame = pd.read_excel(io.BytesIO(response.content), engine="openpyxl",
                          dtype={"证券代码": str})
    frame["code"] = frame["证券代码"].str.strip().str.zfill(6)
    frame["changed"] = pd.to_datetime(frame["变更日期"]).dt.date
    return frame, raw_ref


def _sse_current_list() -> tuple[pd.DataFrame, list[str]]:
    """上交所现行股票名单（主板 A 股 + 科创板），含官方证券简称与风险警示状态。"""
    rows: list[dict] = []
    raw_refs: list[str] = []
    for stock_type in SSE_STOCK_TYPES:
        requested_at = datetime.now(timezone.utc)
        params = {"STOCK_TYPE": stock_type, **SSE_STOCK_LIST_PARAMS}
        response = requests.get(SSE_STOCK_LIST_URL, params=params,
                                headers=SSE_STOCK_LIST_HEADERS, timeout=60)
        raw_refs.append(str(write_http_bytes("sse", "stock_list", SSE_STOCK_LIST_URL,
                                             params, response.content, requested_at,
                                             response.status_code)))
        rows += response.json()["result"]
        time.sleep(PAUSE_SECONDS)
    frame = pd.DataFrame(rows)
    frame["code"] = frame["A_STOCK_CODE"].str.strip()
    return frame, raw_refs


def _security_index() -> dict[tuple[str, str], tuple[str, date | None]]:
    """(exchange, code) → (security_id, 上市日)；上市日取该证券最早一版的 list_date。"""
    std = pd.read_parquet(STD_SECURITIES_PATH)
    std["list_date"] = pd.to_datetime(std["list_date"])
    index: dict[tuple[str, str], tuple[str, date | None]] = {}
    for security_id, group in std.groupby("security_id", sort=True):
        list_dates = group["list_date"].dropna()
        row = group.iloc[0]
        index[(row["exchange"], row["code"])] = (
            security_id, list_dates.min().date() if len(list_dates) else None)
    return index


# ---------------------------------------------------------------------------
# 巨潮资讯公告：检索 → 取 PDF 正文 → 抠生效日与新简称


def _cninfo_query(plate: str, keyword: str, page: int) -> tuple[list[dict], int, str]:
    """一页公告检索结果（原文落 raw 层）；返回行、总页数、raw 路径。"""
    today = datetime.now(BEIJING).date().isoformat()
    params = {"pageNum": str(page), "pageSize": "30", "column": "szse",
              "tabName": "fulltext", "plate": plate, "stock": "", "searchkey": keyword,
              "secdate": "", "tdate": "", "category": "", "trade": "",
              "seDate": f"{CNINFO_SEARCH_START}~{today}", "sortName": "", "sortType": "",
              "isHLtitle": "true"}
    requested_at = datetime.now(timezone.utc)
    response = requests.post(CNINFO_QUERY_URL, data=params, headers=CNINFO_HEADERS, timeout=60)
    raw_ref = str(write_http_bytes("cninfo", "announcement_query", CNINFO_QUERY_URL, params,
                                   response.content, requested_at, response.status_code))
    payload = response.json()
    return payload.get("announcements") or [], payload.get("totalpages") or 0, raw_ref


def _cninfo_index() -> pd.DataFrame:
    """两所全部关键词的公告索引；同一天只抓一次，省得每跑一遍例子都翻 190 页。"""
    if CNINFO_INDEX_CACHE_PATH.exists():
        cached = pd.read_parquet(CNINFO_INDEX_CACHE_PATH)
        if cached["pulled_on"].iloc[0] == datetime.now(BEIJING).date().isoformat():
            return cached
    rows: list[dict] = []
    for plate, exchange in CNINFO_PLATES:
        for keyword in CNINFO_KEYWORDS:
            announcements, pages, raw_ref = _cninfo_query(plate, keyword, 1)
            rows += [dict(item, plate=plate, exchange=exchange, keyword=keyword,
                          raw_ref=raw_ref) for item in announcements]
            for page in range(2, pages + 1):
                time.sleep(PAUSE_SECONDS)
                announcements, _, raw_ref = _cninfo_query(plate, keyword, page)
                rows += [dict(item, plate=plate, exchange=exchange, keyword=keyword,
                              raw_ref=raw_ref) for item in announcements]
            time.sleep(PAUSE_SECONDS)
    frame = pd.DataFrame(rows).drop_duplicates("announcementId")
    frame["title"] = frame["announcementTitle"].str.replace(r"</?em>", "", regex=True)
    frame["announce_date"] = pd.to_datetime(frame["announcementTime"], unit="ms").dt.date
    frame["code"] = frame["secCode"].str.strip()
    frame["pulled_on"] = datetime.now(BEIJING).date().isoformat()
    CNINFO_INDEX_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(frame, CNINFO_INDEX_CACHE_PATH)
    return frame


def _cninfo_decisive(title: str) -> bool:
    """只留"决定生效"的公告：戴帽、摘帽、改名；申请、进展、可能、提示、审议都不要。"""
    if ("退市风险警示" in title or "其他风险警示" in title) and (
            "撤销" in title or "实施" in title):
        return not any(word in title for word in CNINFO_TITLE_SKIP)
    if "证券简称变更" in title or "变更证券简称" in title:
        return not any(word in title for word in CNINFO_RENAME_SKIP)
    return False


def _pdf_stream_bytes(body: bytes) -> bytes:
    start = body.find(b"stream") + 6
    return body[start:body.find(b"endstream", start)].lstrip(b"\r\n")


def _pdf_objects(content: bytes) -> tuple[dict[int, bytes], bytes]:
    """对象号 → 对象原文；PDF 1.5 以后的 /ObjStm 压缩对象流也拆开，返回额外的可搜文本。"""
    plain: dict[int, bytes] = {}
    for match in re.finditer(rb"(?<![0-9])(\d+)\s+0\s+obj", content):
        start = match.end()
        plain[int(match.group(1))] = content[start:content.find(b"endobj", start)]
    extra = b""
    for body in list(plain.values()):
        if b"/ObjStm" not in body:
            continue
        data = _inflate(_pdf_stream_bytes(body))
        extra += b"\n" + data
        count = int(re.search(rb"/N\s+(\d+)", body).group(1))
        first = int(re.search(rb"/First\s+(\d+)", body).group(1))
        header = data[:first].split()
        if len(header) < count * 2 or not all(item.isdigit() for item in header):
            continue
        numbers = [int(value) for value in header]
        for position in range(count):
            number, offset = numbers[position * 2], numbers[position * 2 + 1]
            end = (first + numbers[position * 2 + 3] if position + 1 < count else len(data))
            plain.setdefault(number, data[first + offset:end])
    return plain, extra


def _pdf_bytes_text(content: bytes) -> str:
    """从 PDF 里抠文字：FlateDecode 内容流 + ToUnicode CMap；数字常用的简单字体按 cp1252 解。"""
    objects, extra = _pdf_objects(content)
    scan = content + extra
    fonts: dict[str, int] = {}
    for match in re.finditer(rb"/Font\s*<<(.*?)>>", scan, re.S):
        for name, number in re.findall(rb"/(\w+)\s+(\d+)\s+0\s+R", match.group(1)):
            fonts[name.decode()] = int(number)

    resolved: dict[str, tuple[str, dict | None]] = {}
    for name, number in fonts.items():
        body = objects.get(number)
        if body is None:
            continue
        cmap_ref = re.search(rb"/ToUnicode\s+(\d+)\s+0\s+R", body)
        if not cmap_ref:
            resolved[name] = ("simple", None)
            continue
        cmap_body = objects.get(int(cmap_ref.group(1)))
        if cmap_body is None:
            continue
        resolved[name] = ("cid", _parse_to_unicode(_inflate(_pdf_stream_bytes(cmap_body))))

    pieces: list[str] = []
    for match in re.finditer(rb"stream\r?\n", content):
        start = match.end()
        try:
            data = _inflate(content[start:content.find(b"endstream", start)].rstrip(b"\r\n"))
        except zlib.error:
            continue
        if b"Tj" not in data and b"TJ" not in data:
            continue
        current: tuple[str, dict | None] | None = None
        for token in _PDF_TOKEN.finditer(data):
            if token.group(1):
                current = resolved.get(token.group(1).decode())
            elif token.group(3) is not None:
                for literal, hexed in re.findall(
                        rb"\(((?:\\.|[^\\()])*)\)|<([0-9A-Fa-f\s]*)>", token.group(3), re.S):
                    raw = _pdf_unescape(literal) if literal else re.sub(rb"\s", b"", hexed)
                    pieces.append(_pdf_decode(current, raw))
            elif token.group(0).startswith(b"<"):
                pieces.append(_pdf_decode(current, re.sub(rb"\s", b"", token.group(2))))
            else:
                pieces.append(_pdf_decode(current, _pdf_unescape(token.group(0)[1:-1])))
    return "".join(pieces)


def _inflate(data: bytes) -> bytes:
    """FlateDecode 流；个别 PDF 写的是裸 deflate，再不然就是没压缩，原样返回。"""
    for wbits in (zlib.MAX_WBITS, -zlib.MAX_WBITS):
        try:
            return zlib.decompressobj(wbits).decompress(data)
        except zlib.error:
            continue
    return data


def _parse_to_unicode(raw: bytes) -> dict[int, str]:
    cmap: dict[int, str] = {}
    for block in re.findall(rb"beginbfchar(.*?)endbfchar", raw, re.S):
        for source, target in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block):
            cmap[int(source, 16)] = bytes.fromhex(target.decode()).decode("utf-16-be", "ignore")
    for block in re.findall(rb"beginbfrange(.*?)endbfrange", raw, re.S):
        for low, high, start in re.findall(
                rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block):
            low_i, high_i, base = int(low, 16), int(high, 16), int(start, 16)
            for offset in range(high_i - low_i + 1):
                cmap[low_i + offset] = chr(base + offset)
    return cmap


def _pdf_unescape(raw: bytes) -> bytes:
    out = bytearray()
    index = 0
    escapes = {0x6E: 10, 0x72: 13, 0x74: 9, 0x62: 8, 0x66: 12}
    while index < len(raw):
        char = raw[index]
        if char != 0x5C or index + 1 >= len(raw):
            out.append(char)
            index += 1
            continue
        nxt = raw[index + 1]
        if nxt in escapes:
            out.append(escapes[nxt])
            index += 2
        elif 0x30 <= nxt <= 0x37:
            digits = b""
            cursor = index + 1
            while cursor < len(raw) and len(digits) < 3 and 0x30 <= raw[cursor] <= 0x37:
                digits += raw[cursor:cursor + 1]
                cursor += 1
            out.append(int(digits, 8) & 0xFF)
            index = cursor
        elif nxt in (0x0A, 0x0D):
            index += 2
        else:
            out.append(nxt)
            index += 2
    return bytes(out)


_PDF_TOKEN = re.compile(
    rb"/(\w+)\s+[-0-9.]+\s+Tf"
    rb"|\((?:\\.|[^\\()])*\)"
    rb"|<([0-9A-Fa-f\s]*)>"
    rb"|\[((?:\((?:\\.|[^\\()])*\)|<[0-9A-Fa-f\s]*>|[^\[\]<>()\\])*)\]\s*TJ",
    re.S)


def _pdf_decode(font: tuple[str, dict | None] | None, raw: bytes) -> str:
    if font is None:
        return ""
    kind, table = font
    if kind == "cid":
        hexed = re.sub(rb"\s", b"", raw)
        if len(hexed) % 4 or not re.fullmatch(rb"[0-9A-Fa-f]*", hexed):
            return ""
        return "".join(table.get(int(hexed[i:i + 4], 16), "")
                       for i in range(0, len(hexed) - 3, 4))
    return raw.decode("cp1252", "ignore")


_DATE_TEXT = r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日"
_EFFECTIVE_PATTERNS = (
    r"(?:实施|实行|撤销|变更)[^。；]{0,20}?起始日期?[：:是为\s]*" + _DATE_TEXT,
    r"(?:起始日期?|简称变更日期|变更日期)[：:是为\s]*" + _DATE_TEXT,
    r"自\s*" + _DATE_TEXT + r"\s*起(?:被|继续)?(?:实施|实行|撤销|变更)",
    r"(?:实施|实行|撤销|变更)(?:退市风险警示|其他风险警示|证券简称)?[^。；]{0,15}?自\s*"
    + _DATE_TEXT + r"\s*起",
    r"于\s*" + _DATE_TEXT + r"\s*起(?:被|实施|实行|撤销)",
)
_NAME_PATTERNS = (
    r"(?:证券)?简称由[“\"]([^”\"]{1,12})[”\"]变更为[“\"]([^”\"]{1,12})[”\"]",
    r"变更后(?:的)?(?:证券|股票|A股)?简称[为：:\s]*[“\"]?([^”\"，。；、\s]{1,12})",
    r"(?:实施|实行|撤销)[^。；]{0,25}?(?:后|之后的)(?:股票|证券|A股)?简称[为：:\s]*[“\"]?"
    r"([^”\"，。；、\s]{1,12})",
    r"(?:股票|证券)简称(?:变更)?为[：:\s]*[“\"]([^”\"]{1,12})[”\"]",
)


def _clean_name(raw: str | None) -> str | None:
    """抠出来的简称：去掉 PDF 里夹带的语种标记（en-US、zh-CN）和空白。"""
    if raw is None:
        return None
    text = raw
    for marker in ("en-US", "zh-CN", "en-GB"):
        text = text.replace(marker, "")
    text = text.replace(" ", "").replace("\u3000", "")
    return text or None


def _parse_transition(title: str, body: str, announce_date: date,
                      exchange: str) -> dict:
    """从公告正文抠出生效日与新简称；正文没写生效日就按公告日的下一交易日并标出。"""
    body = re.sub(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})", r"\1年\2月\3日", body)
    effective, from_text = None, False
    for pattern in _EFFECTIVE_PATTERNS:
        match = re.search(pattern, body)
        if match:
            effective = date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
            from_text = True
            break
    if effective is None:
        effective = next_trading_day(exchange, announce_date)
    name_before, name_after = None, None
    match = re.search(_NAME_PATTERNS[0], body)
    if match:
        name_before, name_after = _clean_name(match.group(1)), _clean_name(match.group(2))
    else:
        for pattern in _NAME_PATTERNS[1:]:
            match = re.search(pattern, body)
            if match:
                name_after = _clean_name(match.group(1))
                break
    return {"effective_date": effective, "date_from_text": from_text,
            "name_before": name_before, "name_after": name_after}


def _collect_transitions(current_risk_codes: set[str]) -> tuple[pd.DataFrame, dict]:
    """巨潮公告 → 生效日 / 前简称 / 后简称；已有缓存的公告不再下载，改解析本地 raw 原文。

    下载顺序按卡的优先级：现行风险警示名单优先，其次按公告日从新到旧（近 5 年先做）。
    限时到点就停，缓存里已有多少用多少，覆盖范围在摘要里报。
    """
    catalogue = _cninfo_index()
    decisive = catalogue[catalogue["title"].map(_cninfo_decisive)].copy()
    # 先做现行风险警示名单、再做戴帽摘帽（其余状态靠它）、最后才是单纯改名
    decisive["priority"] = [0 if row["code"] in current_risk_codes else
                            1 if "简称" not in row["title"] else 2
                            for row in decisive.to_dict("records")]
    decisive = decisive.sort_values(["priority", "announce_date"], ascending=[True, False])
    cached = _load_transition_cache()
    known = set(cached["announcement_id"])
    stale = set(cached.loc[cached["parser_version"] != PARSER_VERSION, "announcement_id"])
    reparsed = [_transition_row(dict(row, announcementId=row["announcement_id"]),
                               Path(row["raw_ref"]).read_bytes(), row["raw_ref"])
                for row in cached.to_dict("records") if row["announcement_id"] in stale]
    fresh: list[dict] = []
    for _, row in decisive.iterrows():
        if row["announcementId"] in known:
            continue
        requested_at = datetime.now(timezone.utc)
        url = CNINFO_STATIC_URL + row["adjunctUrl"]
        response = requests.get(url, headers={"User-Agent": USER_AGENT,
                                              "Referer": "http://www.cninfo.com.cn/"},
                                timeout=120)
        raw_ref = str(write_http_bytes("cninfo", "announcement_pdf", url, {},
                                       response.content, requested_at, response.status_code))
        fresh.append(_transition_row(row, response.content, raw_ref))
        time.sleep(PAUSE_SECONDS)
        if len(fresh) % 50 == 0:
            _save_transition_cache(cached, reparsed, fresh)
    frame = _save_transition_cache(cached, reparsed, fresh)
    stats = {"announcements_searched": int(len(catalogue)),
             "announcements_decisive": int(len(decisive)),
             "announcements_downloaded": len(fresh),
             "announcements_reused": int(len(frame)) - len(fresh) - len(reparsed)}
    return frame, stats


def _load_transition_cache() -> pd.DataFrame:
    if not CNINFO_TRANSITION_CACHE_PATH.exists():
        return pd.DataFrame(columns=["announcement_id", "parser_version"])
    return pd.read_parquet(CNINFO_TRANSITION_CACHE_PATH)


def _save_transition_cache(cached: pd.DataFrame, reparsed: list[dict],
                           fresh: list[dict]) -> pd.DataFrame:
    stale = {row["announcement_id"] for row in reparsed}
    kept = [row for row in cached.to_dict("records") if row["announcement_id"] not in stale]
    frame = pd.DataFrame(kept + reparsed + fresh)
    write_parquet(frame, CNINFO_TRANSITION_CACHE_PATH)
    return frame


def _transition_row(row: pd.Series, content: bytes, raw_ref: str) -> dict:
    body = _pdf_bytes_text(content)
    parsed = _parse_transition(row["title"], body, row["announce_date"], row["exchange"])
    return {"announcement_id": row["announcementId"], "exchange": row["exchange"],
            "code": row["code"], "announce_date": row["announce_date"],
            "title": row["title"], "raw_ref": raw_ref, "parser_version": PARSER_VERSION,
            **parsed}


# ---------------------------------------------------------------------------
# 区间构造


def _row(security_id: str, name: str, start: date, end: date | None, source: str,
         raw_ref: str, fetched_at: datetime) -> dict:
    return {"security_id": security_id, "name": name,
            "risk_status": _risk_status_from_name(name),
            "delisting_period": _is_delisting_period(name),
            "valid_from": start, "valid_to": end, "source": source, "raw_ref": raw_ref,
            "fetched_at": fetched_at}


def _szse_intervals(changes: pd.DataFrame, index: dict, raw_ref: str,
                    fetched_at: datetime) -> tuple[list[dict], dict]:
    """把一只一只的变更记录展开成左闭右开区间；返回行与统计。"""
    rows: list[dict] = []
    unresolved: list[str] = []
    no_list_date = 0
    s_prefixed = 0
    for code, group in changes.sort_values(["code", "changed"]).groupby("code", sort=True):
        hit = index.get(("SZSE", code))
        if hit is None:
            unresolved.append(code)
            continue
        security_id, list_date = hit
        group = group.reset_index(drop=True)
        segments: list[tuple[str, date | None]] = [
            (str(group.loc[0, "变更前简称"]).strip(), list_date)]
        for _, change in group.iterrows():
            segments.append((str(change["变更后简称"]).strip(), change["changed"]))
        if list_date is None:
            # 上市日不知道就摆不下最早那一段；从第一条变更日期起算，单独计数
            no_list_date += 1
            segments = segments[1:]
        cleaned: list[tuple[str, date | None]] = []
        for name, start in segments:
            if cleaned and cleaned[-1][0] == name:
                continue                      # 同名不算一次变更，并回前一段
            cleaned.append((name, start))
        for position, (name, start) in enumerate(cleaned):
            end = cleaned[position + 1][1] if position + 1 < len(cleaned) else None
            if _risk_status_from_name(name) != "NORMAL" and _strip_s_flag(name)[1]:
                s_prefixed += 1
            rows.append(_row(security_id, name, start, end, SZSE_SOURCE, raw_ref, fetched_at))
    return rows, {"unresolved_codes": unresolved, "no_list_date": no_list_date,
                  "s_prefixed_risk_segments": s_prefixed}


def _szse_no_change_intervals(index: dict, changes: pd.DataFrame,
                              current_names: pd.Series,
                              fetched_at: datetime) -> tuple[list[dict], dict]:
    """深交所 1994-01-03 起是全量记录：没有记录 = 上市以来就是现在的名字、从没戴过帽。"""
    changed = set(changes["code"])
    rows: list[dict] = []
    before_1994: list[str] = []
    no_list_date: list[str] = []
    for (exchange, code), (security_id, list_date) in index.items():
        if exchange != "SZSE" or code in changed:
            continue
        name = current_names[security_id]
        if list_date is None:
            no_list_date.append(code)
            continue
        if list_date < date(1994, 1, 3):
            before_1994.append(code)
        rows.append(_row(security_id, name, list_date, None, SZSE_NO_CHANGE_SOURCE, "",
                         fetched_at))
    return rows, {"szse_no_change_filled": len(rows),
                  "szse_no_change_before_1994": len(before_1994),
                  "szse_no_change_no_list_date": len(no_list_date)}


def _none_if_missing(value):
    """parquet 里缺值读出来是 NaN，统一成 None，否则会写进 std 表变成字符串 'nan'。"""
    return None if value is None or (isinstance(value, float) and pd.isna(value)) else value


def _transition_intervals(events: pd.DataFrame, index: dict, current_names: dict,
                          fetched_at: datetime) -> tuple[list[dict], dict]:
    """沪市 / 北交所：按公告给出的生效日与新简称串成左闭右开区间。"""
    rows: list[dict] = []
    unresolved: list[str] = []
    date_fallback = 0
    name_filled = 0
    name_missing = 0
    same_day_merged = 0
    chain_mismatch = 0
    pre_archive = 0
    delisted_no_name = 0
    securities = 0
    for (exchange, code), group in events.groupby(["exchange", "code"], sort=True):
        hit = index.get((exchange, code))
        if hit is None:
            unresolved.append(f"{exchange}:{code}")
            continue
        security_id, list_date = hit
        group = group.sort_values(["effective_date", "announcement_id"])
        entries = [{**entry, "name_before": _none_if_missing(entry["name_before"]),
                    "name_after": _none_if_missing(entry["name_after"])}
                   for entry in group.to_dict("records")]
        for entry in entries:
            if not entry["date_from_text"]:
                date_fallback += 1
        merged: dict[date, dict] = {}
        for entry in entries:
            if entry["effective_date"] in merged:
                same_day_merged += 1
            merged[entry["effective_date"]] = entry
        entries = list(merged.values())
        # 后一条公告写明的"前简称"补前一条没抠出来的"后简称"
        after = [entry["name_after"] for entry in entries]
        for position in range(len(entries) - 1, -1, -1):
            if after[position] is None and position + 1 < len(entries):
                after[position] = entries[position + 1]["name_before"]
        settled: list[str | None] = []
        for position, name in enumerate(after):
            if _none_if_missing(name) is None:
                name = settled[-1] if settled else current_names.get(security_id)
                name_filled += 1
            settled.append(name)
        first_name = entries[0]["name_before"] or next(
            (item for item in settled if _none_if_missing(item)), None)
        segments: list[tuple[str, date, str, str]] = []
        if first_name is not None:
            segments.append((first_name, list_date or entries[0]["effective_date"],
                             f"CNINFO:{entries[0]['announcement_id']}", entries[0]["raw_ref"]))
        for position, entry in enumerate(entries):
            if _none_if_missing(settled[position]) is None:
                name_missing += 1
                continue
            segments.append((settled[position], entry["effective_date"],
                             f"CNINFO:{entry['announcement_id']}", entry["raw_ref"]))
        cleaned: list[tuple[str, date, str, str]] = []
        for name, start, source, raw_ref in segments:
            if cleaned and cleaned[-1][0] == name:
                cleaned[-1] = (name, min(cleaned[-1][1], start), source, raw_ref)
                continue
            cleaned.append((name, start, source, raw_ref))
        if not cleaned:
            name_missing += 1
            continue
        if ("撤销" in entries[0]["title"] and "实施" not in entries[0]["title"]
                and list_date is not None and list_date < CNINFO_ARCHIVE_START):
            # 第一条公告就是摘帽：戴帽开始日比公告存档还早，不往前冒充到上市日
            cleaned[0] = (cleaned[0][0], CNINFO_ARCHIVE_START, cleaned[0][2], cleaned[0][3])
            pre_archive += 1
        current = current_names.get(security_id)
        if current is not None and cleaned[-1][0] != current:
            chain_mismatch += 1
            cleaned[-1] = (current, cleaned[-1][1], cleaned[-1][2], cleaned[-1][3])
        elif current is None:
            delisted_no_name += 1
        for position, (name, start, source, raw_ref) in enumerate(cleaned):
            end = cleaned[position + 1][1] if position + 1 < len(cleaned) else None
            rows.append(_row(security_id, name, start, end, source, raw_ref, fetched_at))
        securities += 1
    return rows, {"sse_bse_securities_with_events": securities,
                  "unresolved_codes": unresolved, "date_fallback": date_fallback,
                  "name_filled": name_filled, "name_missing_events": name_missing,
                  "same_day_merged": same_day_merged, "chain_mismatch": chain_mismatch,
                  "pre_archive_first_segment": pre_archive,
                  "delisted_current_name_unknown": delisted_no_name}


def _no_transition_intervals(index: dict, events: pd.DataFrame, current_names: dict,
                             exchange: str, fallback_names: pd.Series,
                             fetched_at: datetime) -> tuple[list[dict], dict]:
    """没有公告记录的证券：2003 年起（公告存档起点）到今一段，官方现行简称。"""
    with_events = set(events.loc[events["exchange"] == exchange, "code"])
    rows: list[dict] = []
    missing_name = 0
    for (own_exchange, code), (security_id, list_date) in index.items():
        if own_exchange != exchange or code in with_events:
            continue
        name = current_names.get(security_id, fallback_names[security_id])
        if name is None:
            missing_name += 1
            continue
        start = max(list_date, CNINFO_ARCHIVE_START) if list_date else CNINFO_ARCHIVE_START
        rows.append(_row(security_id, name, start, None, NO_TRANSITION_SOURCE, "", fetched_at))
    risky = [row for row in rows if row["risk_status"] != "NORMAL"]
    return rows, {"missing_name": missing_name, "risk_named": len(risky),
                  "risk_named_codes": [row["security_id"] for row in risky][:20]}


def current_risk_warning() -> dict[str, list[str]]:
    """两所官方"现在是不是风险警示"名单：上交所股票列表 `STATE_CODE_STOCK`=8；
    深交所简称变更里每只最后一条 `变更后简称` 以 ST/*ST 开头。"""
    sse_list, _ = _sse_current_list()
    changes, _ = _szse_name_changes()
    return {
        "SSE": sorted(sse_list.loc[sse_list["STATE_CODE_STOCK"] == SSE_RISK_WARNING_STATE,
                                    "code"]),
        "SZSE": _szse_risk_warning_codes(changes),
    }


def _szse_risk_warning_codes(changes: pd.DataFrame) -> list[str]:
    """深交所每只最后一条 `变更后简称` 以 ST/*ST 开头的代码，即现行的风险警示名单。"""
    return sorted(code for code, group in changes.sort_values("changed").groupby("code")
                  if _risk_status_from_name(group.iloc[-1]["变更后简称"]) != "NORMAL")


def refresh_name_history() -> dict:
    """重建 std 名称历史表（官方全量，可复跑），返回摘要。"""
    fetched_at = datetime.now(timezone.utc)
    changes, szse_raw_ref = _szse_name_changes()
    sse_list, sse_raw_refs = _sse_current_list()
    index = _security_index()
    master = pd.read_parquet(STD_SECURITIES_PATH)
    current_names = (master.sort_values(["security_id", "valid_from"])
                     .groupby("security_id")["name"].last())
    sse_risk = sse_list[sse_list["STATE_CODE_STOCK"] == SSE_RISK_WARNING_STATE]

    rows, szse_stats = _szse_intervals(changes, index, szse_raw_ref, fetched_at)
    no_change_rows, no_change_stats = _szse_no_change_intervals(
        index, changes, current_names, fetched_at)
    events, event_stats = _collect_transitions(set(sse_risk["code"]))
    sse_names = {index[("SSE", code)][0]: str(name).replace(" ", "")
                 for code, name in zip(sse_list["code"], sse_list["SEC_NAME_CN"])
                 if ("SSE", code) in index}
    event_rows, event_interval_stats = _transition_intervals(
        events, index, {**current_names.to_dict(), **sse_names}, fetched_at)
    sse_gap_rows, sse_gap_stats = _no_transition_intervals(
        index, events, sse_names, "SSE", current_names, fetched_at)
    bse_gap_rows, bse_gap_stats = _no_transition_intervals(
        index, events, {}, "BSE", current_names, fetched_at)

    frame = pd.DataFrame(rows + no_change_rows + event_rows + sse_gap_rows + bse_gap_rows,
                         columns=COLUMNS)
    for column in DATE_COLUMNS:
        frame[column] = pd.to_datetime(frame[column])
    frame["delisting_period"] = frame["delisting_period"].astype(bool)
    frame = frame.sort_values(["security_id", "valid_from"]).reset_index(drop=True)
    STD_NAME_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(frame, STD_NAME_HISTORY_PATH)

    exchange_of = {security_id: exchange for (exchange, _), (security_id, _) in index.items()}
    interval_counts = frame["security_id"].map(exchange_of).value_counts()
    with_history = frame["security_id"].nunique()
    first_from = frame.groupby("security_id")["valid_from"].min()
    coverage_by_year = {str(year): int((first_from <= pd.Timestamp(year, 12, 31)).sum())
                        for year in range(1995, 2027)}
    covered = set(frame["security_id"])
    missing = master.drop_duplicates("security_id").loc[
        lambda df: ~df["security_id"].isin(covered)]
    no_history = master.drop_duplicates("security_id").loc[lambda df: ~df["security_id"].isin(covered),
                                                          ["security_id", "exchange", "code"]]
    no_history["list_date"] = [index[(row["exchange"], row["code"])][1]
                               for row in no_history.to_dict("records")]
    no_history["delist_date"] = master.drop_duplicates("security_id").set_index(
        "security_id").loc[no_history["security_id"], "delist_date"].to_numpy()
    return {
        "fetched_at": fetched_at.isoformat(),
        "std_rows": len(frame),
        "securities_with_history": with_history,
        "by_exchange": {exchange: int(interval_counts.get(exchange, 0))
                        for exchange in ("SSE", "SZSE", "BSE")},
        "risk_warning_intervals": int((frame["risk_status"] != "NORMAL").sum()),
        "risk_warning_by_status": frame[frame["risk_status"] != "NORMAL"]
                                   ["risk_status"].value_counts().to_dict(),
        "delisting_period_intervals": int(frame["delisting_period"].sum()),
        "master_securities": master["security_id"].nunique(),
        "missing_history": len(missing),
        "missing_history_by_exchange": missing["exchange"].value_counts().to_dict(),
        "missing_history_delisted": int(no_history["delist_date"].notna().sum()),
        "missing_history_delisted_by_exchange": (
            no_history[no_history["delist_date"].notna()]["exchange"]
            .value_counts().to_dict()),
        "coverage_by_year": coverage_by_year,
        "szse_change_rows": len(changes),
        "szse_change_codes": int(changes["code"].nunique()),
        "sse_current_stocks": len(sse_list),
        "sse_current_risk_warning": len(sse_risk),
        "szse_current_risk_warning": len(_szse_risk_warning_codes(changes)),
        "sse_raw_refs": sse_raw_refs,
        "sse_no_transition_filled": len(sse_gap_rows),
        "sse_no_transition_missing_name": sse_gap_stats["missing_name"],
        "sse_no_transition_risk_named": sse_gap_stats["risk_named"],
        "bse_no_transition_filled": len(bse_gap_rows),
        "bse_no_transition_missing_name": bse_gap_stats["missing_name"],
        "bse_no_transition_risk_named": bse_gap_stats["risk_named"],
        "cninfo_archive_start": CNINFO_ARCHIVE_START.isoformat(),
        **szse_stats, **no_change_stats, **event_stats, **event_interval_stats,
    }


def load_name_history() -> pd.DataFrame:
    frame = pd.read_parquet(STD_NAME_HISTORY_PATH)
    for column in DATE_COLUMNS:
        frame[column] = pd.to_datetime(frame[column])
    return frame


def _intervals_of(security_id: str) -> pd.DataFrame:
    frame = load_name_history()
    return frame[frame["security_id"] == security_id]


def _row_on(security_id: str, on_date: date) -> pd.Series | None:
    day = pd.Timestamp(on_date)
    rows = _intervals_of(security_id)
    rows = rows[(rows["valid_from"] <= day)
                & (rows["valid_to"].isna() | (rows["valid_to"] > day))]
    return None if rows.empty else rows.iloc[0]


def name_on(security_id: str, on_date: date) -> str | None:
    """on_date 当日的证券简称；这一天没有历史记录返回 None（不是"没有名字"）。"""
    row = _row_on(security_id, on_date)
    return None if row is None else row["name"]


def risk_status_on(security_id: str, on_date: date) -> str | None:
    """on_date 当日的风险警示状态（`*ST`／`ST`／`NORMAL`）；没有历史记录返回 None。"""
    row = _row_on(security_id, on_date)
    return None if row is None else row["risk_status"]


def observed_from(security_id: str) -> date | None:
    """有历史记录覆盖的最早日期；没有历史返回 None。"""
    rows = _intervals_of(security_id)
    if rows.empty:
        return None
    return rows["valid_from"].min().date()
