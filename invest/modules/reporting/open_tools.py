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
CREATE TABLE IF NOT EXISTS user_watchlist_link (
 account TEXT NOT NULL, pool TEXT NOT NULL, linked_at TEXT NOT NULL, PRIMARY KEY (account, pool));
'''
GLOBAL_ACCOUNT = '*'
METRICS = dict(close='未复权收盘价（元/股或元/份）', pe_ttm='收盘价 / 正的基本每股收益 TTM，缺失时采用已保存估值的普通股 EPS（倍）',
               dividend_yield='近 365 天已除息税前每股现金分红 / 收盘价（小数）')
DATA_GUIDE = [
    ('每日行情', '开盘、最高、最低、收盘价，以及成交量和成交额',
     '价格为元/股或元/份，成交量为股或份，成交额为元', '交易日收盘后，采集完成即可看到'),
    ('复权行情', '按分红、送股等调整后的历史价格和调整系数',
     '价格为元/股或元/份，调整系数无单位', '查看时按所选日期计算，前复权以这个日期当天或此前最近的收盘价为基准'),
    ('公司财报', '营业收入、净利润、每股收益等财务数据及披露时间',
     '按项目标注，常用元、元/股', '按实际披露时间可见，历史回测也按当时已披露的数据计算'),
    ('估值结果', '保存的估值假设、估值方法和每股估值',
     '每股估值为元/股', '保存后可见，历史查询只用估值日期在当时及以前的记录'),
    ('选股扫描', '规则版本、入选证券和触发时的数据',
     '按指标标注', '扫描完成后可见，记录信号所属的交易日和实际完成时间'),
    ('公司公告', '公告标题、披露时间和原文链接',
     '无', '按披露时间可见，上交所公告按披露日期记录'),
    ('证券资料', '证券名称、代码、交易所和代码的有效期',
     '无', '按查询日显示当时有效的证券代码'),
    ('实证选股结果', '各规则的入选名单、排名、得分、入选依据和目标仓位',
     '仓位比例用小数，排名和得分按原值', '每个交易日收盘后扫描，无入选时也保留扫描结果和原因'),
    ('选股规则', '规则说明、参数、版本和登记时间',
     '参数的比例用小数', '登记后可见，历史选股结果保留当时使用的版本'),
    ('组合模拟账户', '组合类别、策略、初始本金、现金和调仓设置',
     '金额为元，比例用小数', '随模拟交易日推进更新，挂单在下一交易日开盘撮合'),
    ('组合净值', '每日总资产、现金、持仓市值和单位净值',
     '金额为元，单位净值为总资产除以初始本金', '每个已推进交易日收盘后更新'),
    ('组合持仓与交易', '持仓份额、成本、委托、成交和费用',
     '数量为股或份，价格和费用为元', '收盘后生成委托，下一交易日开盘撮合后可见成交'),
    ('跨资产配置', '资产权重、基金明细、个股目标股数和执行摘要',
     '权重用小数，金额为元，股数按整手', '使用最新可用的基金行情和个股篮子日期'),
    ('实证选股明细', '入选证券的排名、得分、因子数值和目标仓位',
     '价格为元，比例用小数', '用当日信号计算，最晚取到本地最新收盘日'),
    ('自选池与账户关注', '导入后匹配到的证券，以及关联账户的关注名单',
     '无', '导入或关联后可见，日历和雷达会合并两份名单'),
]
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
    ('scan_run / scan_candidate（mode=ALPHA：9 条实证规则）',
     'run_id（ALPHA:YYYY-MM-DD）, trading_date, mode, rule_ids, hit_count, excluded_json / candidate_id, rule_id（名称@版本）, security_id, hit_reason, feature_snapshot',
     'hit_reason 为命中依据 JSON（实证排名、得分、因子实际值）；feature_snapshot 内 rank、score、target_weight 为名次、得分、目标仓位比例',
     '每个交易日收盘后一次扫描，signal_at 为信号时刻；规则为 0 命中时仍保留 scan_run，原因见 excluded_json'),
    ('rule_def', 'rule_id, version, rule_hash, params_json, description, status, registered_at',
     '规则登记表，params_json 为该版本全部参数，比例用小数', '规则改参数即登记新版本，历史候选保留当时版本'),
    ('port_paper_account', 'account_id（PORT:…）, name, category, strategy_kind, strategy_ref, opening_cash, cash, rebalance_days, band_threshold, status, start_day, current_day, last_rebal_day',
     '18 套组合模拟盘：跨资产配置 9、实证选股 7、合成与影子 2；金额为元，开盘本金 100 万', 'current_day 为已推进到的交易日，下一交易日开盘撮合挂单'),
    ('port_paper_nav', 'account_id, trading_date, nav, cash, market_value, unit_nav', 'nav、cash、market_value 为元，unit_nav 为 nav / 开盘本金', '每个已推进交易日收盘后一行，不含未来日'),
    ('port_paper_position / port_paper_order / port_paper_fill',
     'account_id, code, qty, avg_cost, last_price, market_value / order_id, signal_day, exec_day, side, qty, status, reason / fill_id, trading_date, side, qty, price, fee',
     '股数或份额，价格元，fee 为元；order.status 为 PENDING（次日待执行）等', 'signal_day 收盘后生成委托，exec_day 开盘撮合，成交写 fill'),
    ('allocation.engine.SCHEMES / compute_live_allocation（Python）', 'scheme_id, rows（资产权重）, etf_rows, stock_picks（穿透个股整手）, execution_summary',
     '权重为小数，金额为元，股数按整手（科创板 200 股起）', 'as_of 为 ETF 行情末日，stock_as_of 为个股篮子日期；9 套方案共用同一入口'),
    ('screening.alpha_rules.scan_rule / ALPHA_RULES（Python）', 'rule_id, day, params, top（rank, code, name, score, 因子列）, target_weight',
     '得分为全市场排名分，因子百分比取小数，价格元', 'day 为实际使用的信号日（不晚于本地最新收盘日）'),
    ('user_watchlist / user_watchlist_link / invest_watchlist', 'pool, security_id, code, name / account, pool / account, security_id, note',
     '导入池匹配结果、导入池与账户（* 为全局）的关联、账户关注池', '日历与雷达读取账户关注池与已关联导入池的并集'),
]
SDK = '''from datetime import date, datetime
from invest.app.kit import BJ, daily_bars, find_security
from invest.modules.data.bars import load_daily
from invest.modules.data.financials import statement_asof
from invest.modules.reporting.open_tools import metric_values, query_sql
from invest.modules.research.tools import get_alpha_rule_picks, get_allocation_plan, get_paper_portfolio_status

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

# 9 条实证规则：最近一次扫描每条规则入选只数，以及某条规则当日 Top 与因子
print(query_sql("SELECT rule_id, COUNT(*) FROM scan_candidate WHERE run_id = "
                "(SELECT MAX(run_id) FROM scan_run WHERE mode = 'ALPHA') GROUP BY rule_id"))
print(get_alpha_rule_picks('lowturn_fcf_dividend@1', day='', top_n=5))

# 18 套组合模拟盘：账户、净值、次日待执行挂单
print(query_sql("SELECT account_id, name, category, current_day FROM port_paper_account ORDER BY rowid"))
print(query_sql("SELECT trading_date, nav, unit_nav FROM port_paper_nav WHERE account_id = ? "
                "ORDER BY trading_date DESC LIMIT 5", params=('PORT:core_band_rebal',)))
print(query_sql("SELECT exec_day, side, code, qty FROM port_paper_order WHERE account_id = ? "
                "AND status = 'PENDING' ORDER BY exec_day, code", params=('PORT:core_band_rebal',)))
print(get_paper_portfolio_status('PORT:core_band_rebal'))

# 9 套跨资产配置：配方权重与穿透个股整手目标
print(get_allocation_plan('core_band_rebal', capital=1_000_000))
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


def pool_summaries():
    """每个导入池的匹配数、待核对数，以及它被哪些账户（'*' 为全局）关联。"""
    with closing(_database()) as conn:
        pools = [dict(row) for row in conn.execute(
            '''SELECT pool, COUNT(DISTINCT security_id) AS matched, SUM(security_id IS NULL) AS pending
               FROM user_watchlist GROUP BY pool ORDER BY pool''')]
        links = conn.execute('SELECT account, pool FROM user_watchlist_link').fetchall()
    for item in pools:
        item['linked'] = sorted(account for account, pool in links if pool == item['pool'])
    return pools


def link_pool(account, pool, linked=True):
    """把导入池关联给某个账户，account 为 '*' 表示所有账户共用。关联是实时的：池子更新后雷达立即用新名单。"""
    with closing(_database()) as conn, conn:
        if linked:
            conn.execute('INSERT OR REPLACE INTO user_watchlist_link(account,pool,linked_at) VALUES(?,?,?)',
                         (account, pool, datetime.now(kit.BJ).isoformat(timespec='seconds')))
        else:
            conn.execute('DELETE FROM user_watchlist_link WHERE account=? AND pool=?', (account, pool))


def linked_watch(account):
    """账户（含全局）关联的导入池里已匹配的证券：[{security_id, pool}]，同一证券只留一条。"""
    with closing(_database()) as conn:
        rows = conn.execute('''SELECT w.security_id, w.pool FROM user_watchlist w
            JOIN user_watchlist_link l ON l.pool = w.pool AND l.account IN (?, ?)
            WHERE w.security_id IS NOT NULL ORDER BY w.id DESC''', (account, GLOBAL_ACCOUNT)).fetchall()
    return list({row['security_id']: dict(row) for row in reversed(rows)}.values())


def sync_pool_to_watch(account, pool, add_watch, existing_ids):
    """一键把导入池里已匹配的证券写进账户关注池；已在关注池的不动其备注。返回新增只数。"""
    new = [row for row in watchlists(pool)[1] if row['security_id'] not in existing_ids]
    for row in new:
        add_watch(account, row['security_id'], f'来自导入池「{pool}」')
    return len(new)


PRAGMA = re.compile(r'^PRAGMA\s+table_info\s*\(\s*(?:[\w]+|"[\w]+"|\'[\w]+\')\s*\)\s*;?\s*$', re.I)
PRIVATE_PREFIXES = ('ledger_', 'imports_', 'strategy_', 'sim_', 'llm_', 'ai_', 'user_', 'excel_', 'ext_')


def query_sql(sql, privacy=False, params=(), limit: int | None = 200):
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
        rows = result.fetchall() if limit is None else result.fetchmany(limit)
        return dict(columns=[column[0] for column in result.description], rows=rows)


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
    rules, needed, skipped = [], {}, []
    for idx, line in enumerate(csv.reader(io.StringIO(mappings), skipinitialspace=True), 1):
        if not line or not any(line):
            continue
        if len(line) != 4:
            skipped.append(f'第 {idx} 行跳过：需要四列（工作表名、单元格、证券代码、指标键）')
            continue
        sheet, coordinate, code, metric = (field.strip() for field in line)
        if sheet == '工作表名' and metric == '指标键':
            continue
        security = resolve(code)
        if not security or metric not in METRICS:
            skipped.append(f'第 {idx} 行跳过：未识别证券或指标（{code}, {metric}）')
            continue
        if sheet not in workbook.sheetnames:
            skipped.append(f'第 {idx} 行跳过：工作表不存在（{sheet}）')
            continue
        cell = workbook[sheet][coordinate]
        if not hasattr(cell, 'coordinate') or isinstance(cell, MergedCell) or cell.data_type == 'f':
            skipped.append(f'{sheet}!{coordinate} 跳过：非可写单个普通单元格（公式/合并单元格不覆盖）')
            continue
        sid = security['security_id']
        needed.setdefault(sid, set()).add(metric)
        rules.append((sheet, cell.row, cell.coordinate, sid, metric))
    workbook.close()
    if not rules and not skipped:
        raise ValueError('映射规则为空')
    data = {sid: values(sid, metrics, end) for sid, metrics in needed.items()}
    edits, missing = {}, list(skipped)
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
