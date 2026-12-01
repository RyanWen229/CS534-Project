"""Compare optimized history summaries against a direct record-by-record oracle."""
import json
import random
from pathlib import Path
from build_history_features import Histories

flights=[json.loads(x) for x in Path('data/processed/history_2022_jan.jsonl').open()]
h=Histories(flights)
targets=random.Random(534).sample([f for f in flights if '2022-01-03'<=f['date']<'2022-01-14'],5)
checks=0
for target in targets:
    cutoff=target['scheduled_dep']-3600
    fast=h.features(target,cutoff)
    for endpoint in ('origin','dest'):
        airport=target[endpoint]
        for group in ('own','airport_others','airline_others'):
            def matches(f,ap):
                same_airport=ap==airport; same_carrier=f['carrier']==target['carrier']
                return {'own':same_airport and same_carrier,
                        'airport_others':same_airport and not same_carrier,
                        'airline_others':same_carrier and not same_airport}[group]
            overdue=sum(matches(f,f['origin']) and f['scheduled_dep']<cutoff<=f['actual_dep']
                        and f['actual_dep']>f['scheduled_dep'] for f in flights)
            assert fast[f'{endpoint}_{group}_overdue']==overdue
            checks+=1
            for event in ('dep','arr'):
                key='origin' if event=='dep' else 'dest'
                eligible=[f for f in flights if f['id']!=target['id'] and matches(f,f[key]) and f['actual_'+event]<cutoff]
                for hours in (1,3,6):
                    observed=[f for f in eligible if f['actual_'+event]>=cutoff-hours*3600]
                    prefix=f'{endpoint}_{group}_{event}_{hours}h'
                    n=len(observed); mean=sum(f[event+'_delay'] for f in observed)/n if n else 0
                    assert fast[prefix+'_count']==n
                    assert abs(fast[prefix+'_mean_delay']-mean)<1e-8
                    assert fast[prefix+'_observed']==int(n>0)
                    checks+=3
report=dict(targets=[t['id'] for t in targets],source_rows=len(flights),checks=checks,status='passed',
            method='Independent direct scan oracle versus sorted prefix sums, fixed seed 534')
Path('reports/history_validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
