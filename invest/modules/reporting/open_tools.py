"""宽容文件导入、SQLite 只读查询与 Excel 估值映射。"""
from __future__ import annotations

import csv
import io
import json
import posixpath
import re
import sqlite3
from contextlib import closing
from datetime import date, datetime, time, timedelta
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

from lxml import etree
from openpyxl import load_workbook
from openpyxl.cell.cell import MergedCell
from openpyxl.utils.cell import coordinate_to_tuple, get_column_letter, range_boundaries

from invest.app import kit
from invest.modules.data.bars import DAILY_ROOT, load_daily
from invest.modules.data.corporate_actions import load_corporate_actions
from invest.modules.data.financials import ttm
from invest.modules.portfolio.dividends import ttm_cash_per_share
from invest.modules.research.external import decode
from invest.modules.valuation.store import loads as load_valuation_json
from invest.platform.runtime.paths import BUSINESS_DB, DATA_ROOT

IMPORT_ROOT = DATA_ROOT / '上传' / '扩展导入'
IDENTIFIER = re.compile(r'(?:(?:SH|SZ|BJ|SSE|SZSE|BSE)[.:-]?)?(\d{1,6})(?:\.0+)?(?:\.(?:SH|SZ|BJ|SSE|SZSE|BSE))?', re.I)
TERMINAL_CODE = re.compile(r'[012](\d{6})')
CODE_COLUMNS = {'证券代码', '股票代码', '代码', 'code', 'symbol', 'ticker', 'security_id'}
NAME_COLUMNS = {'证券名称', '股票名称', '名称', '简称', 'name', 'security_name'}
SCHEMA = '''
CREATE TABLE IF NOT EXISTS user_watchlist (
 id INTEGER PRIMARY KEY, pool TEXT NOT NULL, batch_id TEXT NOT NULL, original_file TEXT NOT NULL,
 row_number INTEGER NOT NULL, raw_row TEXT NOT NULL, security_id TEXT, code TEXT, name TEXT);
CREATE TABLE IF NOT EXISTS excel_refresh_profile (
 id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, rules TEXT NOT NULL);
'''
METRICS = dict(close='未复权收盘价（元/股或元/份）', pe_ttm='收盘价 / 正的基本每股收益 TTM，缺失时采用已保存估值的普通股 EPS（倍）',
               dividend_yield='近 365 天已除息税前每股现金分红 / 收盘价（小数）')
DICTIONARY = [
    ('std/daily_bars', 'security_id, trading_date, open, high, low, close, volume, amount, source, fetched_at',
     'OHLC 未复权，元/股或元/份，成交量股或份，成交额元', '交易日收盘后确认，fetched_at 为采集时刻'),
    ('kit.daily_bars', 'trading_date, open, high, low, close, volume, amount, factor',
     '复权因子无量纲，价格以元计', 'end 是复权截面，qfq 以该截面最后收盘为锚点'),
    ('std/financials', 'security_id, statement, report_date, std_item, value, unit, notice_date, available_at, version_seen_at, pit_evidence',
     '依 unit，常见为元、元/股', '报告期不是可见日，正式回测使用 strict 时点口径'),
    ('valuation_run / valuation_result', 'security_id, as_of, input_refs_json / run_id, method, per_share',
     '估值快照及模型结果，输入值和口径见引用', '不得向历史截面引入 as_of 更晚的估值'),
    ('scan_run / scan_candidate', 'run_id, trading_date, finished_at / rule_id, security_id, feature_snapshot',
     '规则版本及触发时的特征快照，单位见字段', 'trading_date 是信号日，finished_at 是实际产出时间'),
    ('std/disclosures', 'security_id, title, published_at, source, url', '公告原始来源链接', '按披露时刻可见，上交所日期粒度'),
    ('security / security_identifier', 'security_id, exchange, code, valid_from, valid_to', '证券标识及生效区间', '历史查询按当日有效标识关联'),
]
SDK = '''from datetime import date, datetime
from invest.app.kit import BJ, daily_bars, find_security
from invest.modules.data.bars import load_daily
from invest.modules.data.financials import statement_asof
from invest.modules.reporting.open_tools import metric_values, query_sql

sid = find_security('600036')['security_id']
now = datetime.now(BJ)
end = now.date()
start = date(end.year - 1, 1, 1)
print(load_daily(sid, start, end).tail())           # 原始日线
print(daily_bars(sid, start, end, 'qfq').tail())     # 前复权
print(statement_asof(sid, 'revenue', date(end.year - 1, 12, 31), now, 'strict'))
print(metric_values(sid, {'pe_ttm', 'dividend_yield'}, end))
print(query_sql("SELECT trading_date, rule_id FROM scan_candidate "
                "WHERE security_id = ? ORDER BY trading_date DESC LIMIT 10", params=(sid,)))
'''


def _database():
    conn = sqlite3.connect(BUSINESS_DB)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def symbol_code(text):
    text = text.strip()
    tdx = TERMINAL_CODE.fullmatch(text)
    code = IDENTIFIER.fullmatch(text)
    if tdx:
        return tdx.group(1)
    if code:
        return code.group(1).zfill(6)
    return None


def import_watchlist(pool, filename, content, securities):
    batch_id = uuid4().hex
    folder = IMPORT_ROOT / batch_id
    folder.mkdir(parents=True)
    file = folder / Path(filename).name
    file.write_bytes(content)
    text = decode(content)
    first = next((line for line in text.splitlines() if line.strip()), '')
    delimiter = next((char for char in (',', '\t', ';', '|') if char in first), None)
    lines = (list(csv.reader(io.StringIO(text), delimiter=delimiter)) if delimiter else
             [[line.strip()] for line in text.splitlines()])
    by_code = {}
    by_name = {}
    for security in securities:
        by_code[security['code']] = security
        if security['name'] not in by_name:
            by_name[security['name']] = security
        else:
            by_name[security['name']] = None
    header = next((i for i, row in enumerate(lines) if any(cell.strip() for cell in row)), None)
    code_indices, name_indices = [], []
    if header is not None:
        code_indices = [i for i, field in enumerate(lines[header]) if field.strip().lower() in CODE_COLUMNS]
        name_indices = [i for i, field in enumerate(lines[header]) if field.strip().lower() in NAME_COLUMNS]
    has_header = bool(code_indices or name_indices)
    rows = []
    for number, row in enumerate(lines):
        cells = [cell.strip() for cell in row]
        if not any(cells) or (has_header and number == header):
            continue
        codes = [cells[i] for i in code_indices if i < len(cells)] if has_header else cells
        names = [cells[i] for i in name_indices if i < len(cells)] if has_header else cells
        if not has_header and delimiter is None:
            codes = [part for part in re.split(r'\s+', cells[0]) if part]
            names = cells + codes
        security = next((by_code[code] for value in codes if (code := symbol_code(value)) in by_code), None)
        if not security:
            security = next((by_name[value] for value in names if by_name.get(value)), None)
        rows.append((pool, batch_id, str(file.relative_to(IMPORT_ROOT)), number + 1, json.dumps(row, ensure_ascii=False),
                     *(security[k] if security else None for k in ('security_id', 'code', 'name'))))
    with closing(_database()) as conn, conn:
        conn.executemany('''INSERT INTO user_watchlist(pool,batch_id,original_file,row_number,raw_row,security_id,code,name)
            VALUES(?,?,?,?,?,?,?,?)''', rows)
    return batch_id, len(rows), sum(row[5] is None for row in rows)


def watchlists(pool=''):
    with closing(_database()) as conn:
        pools = [row[0] for row in conn.execute('SELECT DISTINCT pool FROM user_watchlist ORDER BY pool')]
        if not pool:
            return pools, [], []
        rows = [dict(row) for row in conn.execute('SELECT * FROM user_watchlist WHERE pool=? ORDER BY id DESC', (pool,))]
    matched = {row['security_id']: row for row in reversed(rows) if row['security_id'] is not None}
    return pools, sorted(matched.values(), key=lambda item: item['code']), [row for row in rows if row['security_id'] is None]


PRAGMA = re.compile(r'^PRAGMA\s+table_info\s*\(\s*(?:[\w]+|"[\w]+"|\'[\w]+\')\s*\)\s*;?\s*$', re.I)
PRIVATE_PREFIXES = ('ledger_', 'imports_', 'strategy_', 'sim_', 'llm_', 'ai_', 'user_', 'excel_', 'ext_')


def query_sql(sql, privacy=True, params=()):
    sql = sql.strip()
    if not (re.match(r'^(?:SELECT|WITH)\b', sql, re.I) or PRAGMA.fullmatch(sql)):
        raise ValueError('只允许 SELECT、WITH 或 PRAGMA table_info(表名)')

    def private(name):
        return privacy and (name or '').lower().startswith(PRIVATE_PREFIXES + ('sqlite_',))

    def authorize(action, name, arg, _database_name, _source):
        if action in {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE}:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ and not private(name) and not (name or '').startswith('pragma_'):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_PRAGMA and name == 'table_info' and arg and not private(arg):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and arg != 'load_extension':
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    with closing(sqlite3.connect(BUSINESS_DB.as_uri() + '?mode=ro', uri=True)) as conn:
        conn.set_authorizer(authorize)
        result = conn.execute(sql, params)
        return dict(columns=[column[0] for column in result.description], rows=result.fetchmany(200))


def latest_close(security_id, end):
    for partition in sorted(DAILY_ROOT.glob('year=*'), reverse=True):
        start = date(int(partition.name[5:]), 1, 1)
        if start > end:
            continue
        frame = load_daily(security_id, start, min(end, date(start.year, 12, 31))).dropna(subset=['close'])
        if not frame.empty:
            row = frame.iloc[-1]
            return row.close, row.trading_date
    return None, None


def _valuation_eps(security_id, end):
    with closing(sqlite3.connect(BUSINESS_DB.as_uri() + '?mode=ro', uri=True)) as conn:
        if conn.execute("SELECT 1 FROM sqlite_schema WHERE name='valuation_run'").fetchone() is None:
            return None
        rows = conn.execute('''SELECT input_refs_json FROM valuation_run WHERE security_id=? AND substr(as_of,1,10)<=?
            ORDER BY as_of DESC,created_at DESC''', (security_id, str(end)))
        for (refs,) in rows:
            value = load_valuation_json(refs).get('eps', {}).get('value')
            if value is not None:
                return value
    return None


def metric_values(security_id, metrics, end):
    close, trading_day = latest_close(security_id, end)
    result = dict.fromkeys(metrics)
    if close is None:
        return result
    if 'close' in metrics:
        result['close'] = float(close)
    if 'pe_ttm' in metrics and close > 0:
        item = ttm(security_id, 'eps_basic', datetime.combine(trading_day, time.max, kit.BJ))
        eps = item['value'] if item and item['value'] is not None else _valuation_eps(security_id, trading_day)
        if eps is not None and eps > 0:
            result['pe_ttm'] = float(close) / float(eps)
    if 'dividend_yield' in metrics and close > 0 and not load_corporate_actions(security_id).empty:
        cash = ttm_cash_per_share(security_id, trading_day)
        result['dividend_yield'] = float(cash) / float(close)
    return result


def excel_profiles():
    with closing(_database()) as conn:
        return [dict(row) for row in conn.execute('SELECT name,rules FROM excel_refresh_profile ORDER BY name')]


MAIN = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
REL = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'


def _patch_workbook(content, edits):
    """只重写含映射目标的 worksheet XML。其他 ZIP 成员（包括样式）按原字节复制。"""
    result = io.BytesIO()
    with ZipFile(io.BytesIO(content)) as source, ZipFile(result, 'w') as output:
        book = etree.fromstring(source.read('xl/workbook.xml'))
        relationships = etree.fromstring(source.read('xl/_rels/workbook.xml.rels'))
        paths = {row.get('Id'): posixpath.normpath(posixpath.join('xl', row.get('Target'))).lstrip('/')
                 for row in relationships}
        sheets = {node.get('name'): paths[node.get(REL + 'id')] for node in book.find(MAIN + 'sheets')}
        by_path = {sheets[sheet]: rows for sheet, rows in edits.items()}
        for member in source.infolist():
            data = source.read(member)
            if member.filename in by_path:
                root = etree.fromstring(data)
                sheet_data = root.find(MAIN + 'sheetData')
                rows = {int(node.get('r')): node for node in sheet_data}
                for row_number, cells in sorted(by_path[member.filename].items()):
                    if row_number not in rows:
                        row = etree.Element(MAIN + 'row', r=str(row_number))
                        next_row = next((node for node in sheet_data if int(node.get('r')) > row_number), None)
                        sheet_data.insert(sheet_data.index(next_row) if next_row is not None else len(sheet_data), row)
                        rows[row_number] = row
                    row = rows[row_number]
                    for coordinate, value in cells.items():
                        _write_number(row, coordinate, value)
                dimension = root.find(MAIN + 'dimension')
                if dimension is not None and len(sheet_data):
                    left, top, right, bottom = range_boundaries(dimension.get('ref'))
                    for row_number, cells in by_path[member.filename].items():
                        for coordinate in cells:
                            _, column = coordinate_to_tuple(coordinate)
                            left, top, right, bottom = min(left, column), min(top, row_number), max(right, column), max(bottom, row_number)
                    dimension.set('ref', f'{get_column_letter(left)}{top}:{get_column_letter(right)}{bottom}')
                data = etree.tostring(root, encoding='UTF-8')
            output.writestr(member, data)
    return result.getvalue()


def _write_number(row, coordinate, value):
    nodes = {node.get('r'): node for node in row if node.tag == MAIN + 'c'}
    cell = nodes.get(coordinate)
    if cell is None:
        column = coordinate_to_tuple(coordinate)[1]
        next_cell = next((node for key, node in nodes.items() if coordinate_to_tuple(key)[1] > column), None)
        cell = etree.Element(MAIN + 'c', r=coordinate)
        if next_cell is not None:
            row.insert(row.index(next_cell), cell)
        else:
            row.insert(row.index(list(nodes.values())[-1]) + 1 if nodes else 0, cell)
    cell.set('t', 'n')
    for name in ('v', 'is'):
        old = cell.find(MAIN + name)
        if old is not None:
            cell.remove(old)
    cell.insert(0, etree.Element(MAIN + 'v'))
    cell[0].text = repr(value)


def refresh_workbook(content, profile, mappings, end, resolve, values=metric_values):
    if not mappings.strip():
        saved = next((row['rules'] for row in excel_profiles() if row['name'] == profile), None)
        if not saved:
            raise ValueError('请填写映射规则或选择已有配置')
        mappings = saved
    workbook = load_workbook(io.BytesIO(content), data_only=False)
    rules, needed = [], {}
    for line in csv.reader(io.StringIO(mappings), skipinitialspace=True):
        if not line or not any(line):
            continue
        if len(line) != 4:
            raise ValueError('每条映射需要四列：工作表名、单元格、证券代码、指标键')
        sheet, coordinate, code, metric = (field.strip() for field in line)
        if sheet == '工作表名' and metric == '指标键':
            continue
        security = resolve(code)
        if not security or metric not in METRICS:
            raise ValueError(f'未识别证券或指标：{code}, {metric}')
        cell = workbook[sheet][coordinate]
        if not hasattr(cell, 'coordinate') or isinstance(cell, MergedCell) or cell.data_type == 'f':
            raise ValueError(f'{sheet}!{coordinate} 需要可写的单个非公式单元格')
        sid = security['security_id']
        needed.setdefault(sid, set()).add(metric)
        rules.append((sheet, cell.row, cell.coordinate, sid, metric))
    workbook.close()
    if not rules:
        raise ValueError('映射规则为空')
    data = {sid: values(sid, metrics, end) for sid, metrics in needed.items()}
    edits, missing = {}, []
    for sheet, row, coordinate, sid, metric in rules:
        value = data[sid][metric]
        if value is None:
            missing.append(f'{sheet}!{coordinate} ({metric})')
        else:
            edits.setdefault(sheet, {}).setdefault(row, {})[coordinate] = value
    output = _patch_workbook(content, edits) if edits else content
    with closing(_database()) as conn, conn:
        conn.execute('''INSERT INTO excel_refresh_profile(name,rules) VALUES(?,?)
            ON CONFLICT(name) DO UPDATE SET rules=excluded.rules''', (profile, mappings))
    return output, missing
