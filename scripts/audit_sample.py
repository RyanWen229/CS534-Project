"""Audit complete records from bounded CSV prefixes; Python standard library only."""
import csv
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
results = []
for year in (2022, 2023, 2024):
    path = ROOT / 'data/sample' / ('flight_%s.prefix' % year)
    raw = path.read_bytes()
    # Range requests can end in the middle of a record. These upstream CSVs
    # have one record per line; discard the trailing incomplete line.
    complete = raw[:raw.rfind(b'\n') + 1].decode('utf-8-sig')
    reader = csv.DictReader(io.StringIO(complete))
    columns = reader.fieldnames
    rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError('Empty sample or malformed CSV record: %s' % path)
    labels = []
    invalid_labels = 0
    for row in rows:
        try:
            delay = float(row['ARR_DELAY'])
            if not math.isfinite(delay):
                raise ValueError()
            labels.append(int(delay > 15))
        except (ValueError, TypeError):
            invalid_labels += 1
    counts = Counter(tuple(row[c] for c in columns) for row in rows)
    dates = [row['FL_DATE'][:10] for row in rows]
    result = dict(year=year, source_bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                  rows=len(rows), columns=columns, date_min=min(dates), date_max=max(dates),
                  valid_labels=len(labels), invalid_labels=invalid_labels,
                  delayed=sum(labels), delay_rate=sum(labels)/len(labels) if labels else None,
                  airports=len({r[k] for r in rows for k in ('ORIGIN', 'DEST')}),
                  routes=len({(r['ORIGIN'], r['DEST']) for r in rows}),
                  exact_duplicate_excess=sum(n-1 for n in counts.values()),
                  missing={c:sum(r[c].strip().lower() in ('', 'nan', 'null', 'none') for r in rows) for c in columns})
    results.append(result)
    output = ROOT / 'data/sample' / ('flight_%s.csv' % year)
    output.write_text(complete, encoding='utf-8')
(ROOT / 'reports/sample_audit.json').write_text(json.dumps(results, indent=2)+'\n')
lines = ['# Aeolus CSV 前缀样本核查', '',
         '这些是每年文件的前 2 MiB，非随机样本，不可估计全年延误率、机场覆盖或航线稀疏度。丢弃范围请求末尾的不完整行。', '',
         '|年份|完整记录|字段数|日期范围|有效标签|延误比例（仅样本）|机场|航线|完全重复的多余行|',
         '|---|---:|---:|---|---:|---:|---:|---:|---:|']
for r in results:
    lines.append('|{year}|{rows}|{ncols}|{date_min}–{date_max}|{valid_labels}|{rate:.2%}|{airports}|{routes}|{exact_duplicate_excess}|'.format(**r,ncols=len(r['columns']),rate=r['delay_rate']))
lines += ['', '标签严格采用 proposal 定义：ARR_DELAY > 15；恰好 15 分钟为负类。无效或缺失标签不能当作负类。', '',
          '详细字段缺失计数、哈希和 schema 见 sample_audit.json。', '']
(ROOT / 'reports/sample_audit.md').write_text('\n'.join(lines), encoding='utf-8')
print('\n'.join(lines))
