"""外部观点归档与口径计算。"""
from __future__ import annotations

import csv
import io
import json
import re
import sqlite3
import subprocess
from collections import defaultdict
from contextlib import closing, contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, pstdev
from uuid import uuid4

import pandas as pd
import pyarrow.parquet as pq

from invest.platform.runtime.paths import BUSINESS_DB, DATA_ROOT, RAW_ROOT, STD_ROOT

DOC_ROOT = DATA_ROOT / '研报库'
DISCLOSURE_ROOT = STD_ROOT / 'disclosures'
DAILY_ROOT = STD_ROOT / 'daily_bars'
BJ = timezone(timedelta(hours=8))
FIELDS = {
    'consensus': dict(code='证券代码', institution='机构', report_date='报告日', year='预测年份',
                      eps='预测EPS', revenue='预测营收', target_price='目标价', rating='评级'),
    'qa': dict(code='证券代码', platform='平台', asked_at='提问时间', replied_at='回复时间',
               question='问题', answer='回复原文', tags='产品标签', source_url='来源链接'),
    'survey': dict(code='证券代码', survey_date='调研日期', institution_count='参与机构家数',
                   institutions='核心机构', summary='管理层原话摘要', source_url='来源链接'),
    'holding': dict(code='证券代码', portfolio='组合或机构名', period='报告期', disclosed_at='披露日',
                    shares='持股数', float_ratio='占流通比', market_value='市值'),
    'crowd': dict(code='证券代码', platform='平台', observed_at='快照时间', rank='人气排名', heat='热度'),
}
TABLES = dict(consensus='ext_consensus_estimate', qa='ext_ir_qa', survey='ext_ir_survey',
              holding='ext_inst_holding', crowd='ext_crowd_sentiment')
INTEGERS = {'year', 'institution_count', 'rank'}
NUMBERS = {'eps', 'revenue', 'target_price', 'shares', 'float_ratio', 'market_value', 'heat'}
SCHEMA = '''
CREATE TABLE IF NOT EXISTS ext_consensus_estimate (
 security_id TEXT NOT NULL, code TEXT NOT NULL, institution TEXT NOT NULL, report_date TEXT NOT NULL,
 year INTEGER NOT NULL, eps REAL, revenue REAL, target_price REAL, rating TEXT,
 PRIMARY KEY(security_id, year, institution, report_date));
CREATE TABLE IF NOT EXISTS ext_ir_qa (security_id TEXT, code TEXT, platform TEXT, asked_at TEXT,
 replied_at TEXT, question TEXT, answer TEXT, tags TEXT, source_url TEXT);
CREATE TABLE IF NOT EXISTS ext_ir_survey (security_id TEXT, code TEXT, survey_date TEXT,
 institution_count INTEGER, institutions TEXT, summary TEXT, source_url TEXT);
CREATE TABLE IF NOT EXISTS ext_inst_holding (security_id TEXT NOT NULL, code TEXT NOT NULL,
 portfolio TEXT NOT NULL, period TEXT NOT NULL, disclosed_at TEXT, shares REAL, float_ratio REAL, market_value REAL,
 PRIMARY KEY(portfolio, period, security_id, disclosed_at));
CREATE TABLE IF NOT EXISTS ext_crowd_sentiment (security_id TEXT, code TEXT, platform TEXT, observed_at TEXT,
 rank INTEGER, heat REAL);
CREATE TABLE IF NOT EXISTS ext_research_doc (id INTEGER PRIMARY KEY, code TEXT, title TEXT NOT NULL,
 path TEXT NOT NULL, pages INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS ext_research_page (doc_id INTEGER, page INTEGER, body TEXT,
 PRIMARY KEY(doc_id,page));
CREATE VIRTUAL TABLE IF NOT EXISTS ext_research_fts USING fts5(body, tokenize='trigram');
'''


@contextmanager
def database():
    with closing(sqlite3.connect(BUSINESS_DB)) as conn, conn:
        conn.row_factory = sqlite3.Row
        conn.executescript(SCHEMA)
        yield conn


def decode(content):
    try:
        return content.decode('utf-8-sig')
    except UnicodeDecodeError:
        return content.decode('gb18030')


def file_records(filename, content):
    text = decode(content)
    return json.loads(text) if Path(filename).suffix.lower() == '.json' else list(csv.DictReader(io.StringIO(text)))


def record(kind, records, resolve):
    fields = FIELDS[kind]
    columns = ','.join(('security_id', *fields))
    marks = ','.join('?' for _ in range(len(fields) + 1))
    values = []
    for row in records:
        row = {key.strip(): value for key, value in row.items() if key is not None}
        item = {key: row.get(key, row.get(title)) for key, title in fields.items()}
        code = str(item['code'] or '').strip()
        security = resolve(code)
        if security is None:
            raise ValueError(f'未找到证券「{code}」')
        item['code'] = security['code']
        for key, value in item.items():
            value = value.strip() if isinstance(value, str) else value
            if value in ('', None):
                value = '' if kind == 'holding' and key == 'disclosed_at' else None
            elif key in INTEGERS:
                value = int(value)
            elif key in NUMBERS:
                value = float(value)
            if key in {'report_date', 'survey_date'} and value:
                value = date.fromisoformat(value).isoformat()
            item[key] = value
        values.append((security['security_id'], *item.values()))
    with database() as conn:
        conn.executemany(f'INSERT OR REPLACE INTO {TABLES[kind]} ({columns}) VALUES ({marks})', values)
    return len(values)


RATINGS = {
    '买入': 5, 'buy': 5, '强烈推荐': 5, '强烈买入': 5, 'strong buy': 5,
    '增持': 4, '推荐': 4, '跑赢大市': 4, 'outperform': 4, 'overweight': 4,
    '中性': 3, '持有': 3, 'neutral': 3, 'hold': 3,
    '减持': 2, '跑输大市': 2, 'underweight': 2, 'underperform': 2,
    '卖出': 1, 'sell': 1,
}


def consensus(code, year, today, close):
    with database() as conn:
        rows = conn.execute('''SELECT * FROM ext_consensus_estimate WHERE code=? AND report_date<=?
            ORDER BY institution, report_date, year''', (code, str(today))).fetchall()
    latest, latest_rating, changes = {}, {}, {'up': 0, 'down': 0}
    start = (today - timedelta(days=89)).isoformat()
    for row in rows:
        institution, report_day = row['institution'], row['report_date']
        latest[row['year'], institution] = row
        rank = RATINGS.get((row['rating'] or '').lower())
        if rank is None or latest_rating.get(institution, ('', None))[0] == report_day:
            continue
        previous = latest_rating.get(institution)
        if previous and report_day >= start and rank != previous[1]:
            changes['up' if rank > previous[1] else 'down'] += 1
        latest_rating[institution] = (report_day, rank)
    years = defaultdict(list)
    for (forecast_year, _), row in latest.items():
        if year is None or forecast_year == year:
            years[forecast_year].append(dict(row))
    summaries = []
    for forecast_year, estimates in sorted(years.items()):
        stats = {}
        for key in ('eps', 'revenue', 'target_price'):
            numbers = [row[key] for row in estimates if row[key] is not None]
            stats[key] = dict(n=len(numbers), mean=mean(numbers), low=min(numbers), high=max(numbers),
                              dispersion=pstdev(numbers)) if numbers else None
        target = stats['target_price']
        summaries.append(dict(year=forecast_year, estimates=estimates, stats=stats,
                              upside=target['mean'] / close - 1 if target and close else None))
    return dict(code=code, years=summaries, close=close, **changes)


def qa_search(code='', keyword='', tag=''):
    with database() as conn:
        return [dict(row) for row in conn.execute('''SELECT * FROM ext_ir_qa
            WHERE (?='' OR code=?) AND instr(lower(coalesce(tags,'')),lower(?))>0
            AND instr(lower(coalesce(question,'') || '\n' || coalesce(answer,'')), lower(?))>0
            ORDER BY coalesce(replied_at, asked_at) DESC,rowid DESC LIMIT 200''', (code, code, tag, keyword))]


def official_surveys():
    rows = {}
    for path in sorted(DISCLOSURE_ROOT.glob('day=*/*.parquet')):
        frame = pd.read_parquet(path, columns=['code', 'title', 'published_at', 'source', 'url'])
        for item in frame[frame.title.str.contains('投资者关系|调研|业绩说明会', na=False)].itertuples():
            day = pd.to_datetime(item.published_at, utc=True).tz_convert('Asia/Shanghai').date().isoformat()
            key = item.code, day, item.title
            if key not in rows or item.source in {'sse', 'szse'}:
                rows[key] = dict(code=item.code, survey_date=day, summary=item.title, source=item.source,
                                 source_url=item.url, institution_count=None, institutions=None)
    return list(rows.values())


def survey_timeline(code, official):
    with database() as conn:
        rows = [dict(row, source='自建纪要') for row in conn.execute(
            'SELECT * FROM ext_ir_survey WHERE code=?', (code,))]
    return sorted(rows + [row for row in official if row['code'] == code],
                  key=lambda row: row['survey_date'] or '', reverse=True)


def document_upload(filename, content, title='', code=''):
    suffix = Path(filename).suffix.lower()
    if suffix not in {'.pdf', '.md', '.txt'}:
        raise ValueError('研报文件支持 PDF、Markdown 和 TXT')
    DOC_ROOT.mkdir(parents=True, exist_ok=True)
    path = DOC_ROOT / (uuid4().hex + suffix)
    path.write_bytes(content)
    if suffix == '.pdf':
        text = subprocess.run(['pdftotext', '-enc', 'UTF-8', '-layout', str(path), '-'],
                              capture_output=True, check=False)
        if text.returncode:
            raise ValueError(text.stderr.decode('utf-8', errors='replace').strip())
        pages = text.stdout.decode('utf-8').split('\f')
        if pages[-1] == '':
            pages.pop()
    else:
        pages = decode(content).split('\f')
    with database() as conn:
        doc_id = conn.execute('INSERT INTO ext_research_doc(code,title,path,pages) VALUES(?,?,?,?)',
                              (code, title or Path(filename).stem, path.name, len(pages))).lastrowid
        for page, body in enumerate(pages, 1):
            rowid = conn.execute('INSERT INTO ext_research_page VALUES(?,?,?)', (doc_id, page, body)).lastrowid
            conn.execute('INSERT INTO ext_research_fts(rowid,body) VALUES(?,?)', (rowid, body))
    return dict(id=doc_id, pages=len(pages), text_pages=sum(bool(page.strip()) for page in pages))


def document_search(keyword):
    keyword = keyword.strip()
    if not keyword:
        return []
    query = '''SELECT d.id,d.code,d.title,p.page,p.body FROM ext_research_page p
        JOIN ext_research_doc d ON p.doc_id=d.id WHERE instr(lower(d.title),lower(?))>0 OR '''
    match = 'p.rowid IN (SELECT rowid FROM ext_research_fts WHERE ext_research_fts MATCH ?)' if len(keyword) >= 3 else 'instr(lower(p.body),lower(?))>0'
    term = '"' + keyword.replace('"', '""') + '"' if len(keyword) >= 3 else keyword
    with database() as conn:
        rows = [dict(row) for row in conn.execute(query + match + ' ORDER BY d.id DESC, p.page LIMIT 100', (keyword, term))]
    for row in rows:
        body = row.pop('body')
        start = max(0, body.lower().find(keyword.lower()) - 55)
        row['snippet'] = body[start:start + 150].strip()
    return rows


def document_page(doc_id, page):
    with database() as conn:
        row = conn.execute('''SELECT d.id,d.code,d.title,d.pages,p.page,p.body FROM ext_research_doc d
            JOIN ext_research_page p ON p.doc_id=d.id WHERE d.id=? AND p.page=?''', (doc_id, page)).fetchone()
    return dict(row) if row else None


def holding_periods():
    with database() as conn:
        return [tuple(row) for row in conn.execute('SELECT DISTINCT portfolio,period FROM ext_inst_holding ORDER BY portfolio,period DESC')]


def holding_changes(portfolio, old, new, held, today):
    with database() as conn:
        rows = conn.execute('''SELECT * FROM ext_inst_holding WHERE portfolio=? AND period IN (?,?)
            AND disclosed_at<=? ORDER BY disclosed_at''', (portfolio, old, new, str(today))).fetchall()
    snapshots = defaultdict(dict)
    for row in rows:
        snapshots[row['period']][row['security_id']] = dict(row)
    before, after = snapshots[old], snapshots[new]
    if old >= new or not before or not after:
        return None
    result = []
    for sid in sorted(before.keys() | after.keys()):
        a, b = before.get(sid), after.get(sid)
        start, end = a['shares'] if a else None, b['shares'] if b else None
        if a is None:
            status = '新进'
        elif b is None:
            status = '退出'
        elif start is None or end is None:
            status = '持股数缺失'
        else:
            status = '增持' if end > start else '减持' if end < start else '持平'
        result.append(dict(code=(b or a)['code'], old=a, new=b, status=status, overlap=sid in held))
    return result


def crowd_snapshots(code):
    with database() as conn:
        return [dict(row) for row in conn.execute('''SELECT * FROM ext_crowd_sentiment WHERE (?='' OR code=?)
            ORDER BY observed_at DESC LIMIT 100''', (code, code))]


def market_crowding(today, securities):
    files = sorted(DAILY_ROOT.glob('year=*/*.parquet'), reverse=True)
    if not files:
        return None
    frame = None
    for path in files:
        part = pq.read_table(path, columns=['security_id', 'trading_date', 'close', 'amount', 'volume'],
                             filters=[('trading_date', '>=', today - timedelta(days=45)),
                                      ('trading_date', '<=', today)]).to_pandas()
        frame = part if frame is None else pd.concat([frame, part], ignore_index=True)
        if frame.trading_date.nunique() >= 2:
            break
    market_days = sorted(frame.trading_date.unique())
    if not market_days:
        return None
    day = market_days[-1]
    current = frame[frame.trading_date.eq(day)].set_index('security_id').join(
        securities[securities.instrument_type.eq('STOCK')].set_index('security_id')[['code', 'name', 'exchange']], how='inner')
    for key in ('close', 'amount', 'volume'):
        current[key] = current[key].astype(float)
    current['amount_pct'] = current.amount.where(current.amount.gt(0)).rank(pct=True, method='max')
    if len(market_days) >= 2:
        previous = frame[frame.trading_date.eq(market_days[-2])].set_index('security_id').close.astype(float)
        current['change'] = current.close / previous.where(previous.gt(0)) - 1
    else:
        current['change'] = float('nan')
    floating = {}
    for path in sorted((RAW_ROOT / 'tencent' / 'spot_quotes_http').glob(f'dt={day}/*.bin')):
        meta = json.loads(path.with_suffix('.bin.meta.json').read_text(encoding='utf-8'))
        if datetime.fromisoformat(meta['fetched_at']).astimezone(BJ).date() > today:
            continue
        for code, payload in re.findall(r'v_((?:sh|sz|bj)\d{6})="([^"]*)"', decode(path.read_bytes())):
            fields = payload.split('~')
            if len(fields) > 72 and fields[30][:8] == day.strftime('%Y%m%d') and fields[72]:
                shares = float(fields[72])
                if shares > 0:
                    floating[code] = shares
    keys = current.exchange.map({'SSE': 'sh', 'SZSE': 'sz', 'BSE': 'bj'}) + current.code
    current['turnover'] = current.volume / keys.map(floating)
    hot = current[current.change.ge(.05) & current.turnover.ge(.05)].sort_values(['change', 'turnover'], ascending=False)

    def rows(table):
        table = table[['code', 'name', 'amount', 'amount_pct', 'change', 'turnover']].head(30).astype(object)
        return table.where(table.notna(), None).to_dict('records')

    return dict(day=day, stocks=len(current), amount_covered=int(current.amount_pct.count()),
                turnover_covered=int(current.turnover.count()), hot=rows(hot),
                amount=rows(current[current.amount_pct.notna()].sort_values('amount', ascending=False)))
