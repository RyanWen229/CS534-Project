"""Full-year duplicate audit using disk-backed SHA-256 key indexes."""
import argparse, csv, hashlib, json, sqlite3
from collections import Counter
from pathlib import Path
from prepare_history import load_zones, normalize

source=Path('data/raw/flight_with_weather_2022.csv')
parser=argparse.ArgumentParser()
parser.add_argument('--database',type=Path,default=Path('data/processed/duplicate_audit.sqlite'))
args=parser.parse_args()
db=args.database
db.parent.mkdir(parents=True,exist_ok=True)
if db.exists():
    raise SystemExit('Audit database already exists; use a fresh path to avoid mixing runs.')
con=sqlite3.connect(str(db))
con.executescript('PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-131072; CREATE TABLE records (business BLOB, rowhash BLOB, n INTEGER, PRIMARY KEY(business,rowhash)) WITHOUT ROWID;')
zones=load_zones('data/metadata/openflights_airports.dat')
issues=[]; batch=[]; window_keys=Counter(); window_exact=Counter(); rows=0
keycols=['FL_DATE','OP_CARRIER','OP_CARRIER_FL_NUM','ORIGIN','DEST','CRS_DEP_TIME']
def digest(value): return hashlib.sha256(json.dumps(value,separators=(',',':')).encode()).digest()
def flush():
    con.executemany('INSERT INTO records VALUES (?,?,1) ON CONFLICT(business,rowhash) DO UPDATE SET n=n+1',batch)
    con.commit(); batch.clear()
with source.open(newline='') as f:
    reader=csv.DictReader(f); cols=reader.fieldnames
    for i,r in enumerate(reader):
        rows+=1
        key=tuple(r[c] for c in keycols); full=tuple(r[c] for c in cols)
        batch.append((digest(key),digest(full)))
        if len(batch)==20000: flush()
        if '2022-01-01'<=r['FL_DATE'][:10]<'2022-01-15':
            window_keys[key]+=1; window_exact[full]+=1
            try: normalize(r,zones)
            except (ValueError,KeyError,TypeError) as e:
                issues.append(dict(source_row_id=i,reason=str(e),record=r))
        if rows%1000000==0: print('audited',rows,flush=True)
if batch: flush()
exact=con.execute('SELECT coalesce(sum(n-1),0) FROM records').fetchone()[0]
keys,excess,conflicts=con.execute('SELECT count(*),coalesce(sum(n-1),0),coalesce(sum(variants>1),0) FROM (SELECT sum(n) n,count(*) variants FROM records GROUP BY business HAVING sum(n)>1)').fetchone()
report=dict(rows=rows,key_columns=keycols,method='Disk-backed SHA-256 of parsed string tuples; hash collision risk negligible',
            exact_duplicate_excess=exact,business_duplicate_keys=keys,business_duplicate_excess=excess,
            conflicting_business_keys=conflicts,window_exact_duplicate_excess=sum(n-1 for n in window_exact.values()),
            window_business_duplicate_keys=sum(n>1 for n in window_keys.values()),window_time_rejections=issues)
Path('reports/duplicate_audit_2022.json').write_text(json.dumps(report,indent=2)+'\n')
con.close()
print(json.dumps({k:v for k,v in report.items() if k!='window_time_rejections'},indent=2))
