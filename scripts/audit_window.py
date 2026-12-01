"""Check common UTC schedule coverage across all represented airport zones."""
import json
from datetime import datetime,timezone
from pathlib import Path
from prepare_history import load_zones,local_to_utc

def main():
    flights=[json.loads(s) for s in open('data/processed/history_2022_jan.jsonl')]
    zones=load_zones('data/metadata/openflights_airports.dat')
    airports={f[k] for f in flights for k in ('origin','dest')}
    start=max(local_to_utc('2022-01-01','2022-01-01 00:00:00',zones[a]).timestamp() for a in airports)
    end=min(local_to_utc('2022-01-15','2022-01-15 00:00:00',zones[a]).timestamp() for a in airports)
    targets=[f for f in flights if '2022-01-03'<=f['date']<'2022-01-14']
    cmin=min(f['scheduled_dep']-3600 for f in targets)
    cmax=max(f['scheduled_dep']-3600 for f in targets)
    assert cmin-6*3600>=start and cmax<end
    iso=lambda x:datetime.fromtimestamp(x,timezone.utc).isoformat()
    r=dict(source_operating_date_start='2022-01-01',source_operating_date_end_exclusive='2022-01-15',
           shared_schedule_utc_start=iso(start),shared_schedule_utc_end_exclusive=iso(end),
           target_cutoff_min=iso(cmin),target_cutoff_max=iso(cmax),target_rows=len(targets),
           six_hour_schedule_window_inside_source=True,
           caveat='Scheduled-date coverage only. Arbitrarily delayed pre-2022 arrivals/overdue flights remain unknown.')
    Path('reports/window_boundary_audit.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r))
if __name__=='__main__':main()
