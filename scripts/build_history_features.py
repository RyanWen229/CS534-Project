"""Cutoff-safe rolling summaries for a normalized, fully covered time window.

Outcome events are observed at event time (publication lag is not available).
All output rows use the same one-hour-before-departure cutoff.
"""
import argparse
import bisect
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

class Series:
    def __init__(self, events):
        events=sorted(events)
        self.times=[t for t,_ in events]
        self.sums=[0.0]
        for _,v in events:
            self.sums.append(self.sums[-1]+v)
    def query(self, start, end):
        # Strictly before cutoff; lower bound is inclusive.
        lo=bisect.bisect_left(self.times,start)
        hi=bisect.bisect_left(self.times,end)
        return hi-lo, self.sums[hi]-self.sums[lo]

class Histories:
    def __init__(self, flights):
        events=defaultdict(list)
        overdue=defaultdict(list)
        for f in flights:
            for airport,event,value in ((f['origin'],'dep',f['dep_delay']),
                                         (f['dest'],'arr',f['arr_delay'])):
                t=f['actual_'+event]
                keys=[('cell',f['carrier'],airport),('airport',airport),('carrier',f['carrier'])]
                for key in keys:
                    events[(key,event)].append((t,value))
            # Stock of overdue departures, across the available source window.
            # Early/on-time departures never enter the stock. For a late flight
            # only its +1 scheduled and -1 observed departure events are used.
            if f['actual_dep']>f['scheduled_dep']:
                for key in [('cell',f['carrier'],f['origin']),('airport',f['origin']),('carrier',f['carrier'])]:
                    overdue[key].extend([(f['scheduled_dep'],1),(f['actual_dep'],-1)])
        self.events={k:Series(v) for k,v in events.items()}
        self.overdue={k:Series(v) for k,v in overdue.items()}
    def query(self,key,event,start,end):
        s=self.events.get((key,event))
        return s.query(start,end) if s else (0,0.0)
    def stock(self,key,end):
        s=self.overdue.get(key)
        return s.query(float('-inf'),end)[1] if s else 0
    def features(self,f,cutoff):
        result={}
        for endpoint in ('origin','dest'):
            airport=f[endpoint]; carrier=f['carrier']
            cell=('cell',carrier,airport)
            keys={'own':cell,'airport_others':('airport',airport),'airline_others':('carrier',carrier)}
            for group,key in keys.items():
                stock=self.stock(key,cutoff)
                if group!='own': stock-=self.stock(cell,cutoff)
                result[f'{endpoint}_{group}_overdue']=stock
                for hours in (1,3,6):
                    for event in ('dep','arr'):
                        n,total=self.query(key,event,cutoff-hours*3600,cutoff)
                        if group!='own':
                            cn,ct=self.query(cell,event,cutoff-hours*3600,cutoff)
                            n-=cn; total-=ct
                        # Exclude target's own event even for unusually early flights.
                        target_airport=f['origin'] if event=='dep' else f['dest']
                        if group=='own' and target_airport==airport and cutoff-hours*3600 <= f['actual_'+event] < cutoff:
                            n-=1; total-=f[event+'_delay']
                        prefix=f'{endpoint}_{group}_{event}_{hours}h'
                        result[prefix+'_count']=n
                        result[prefix+'_mean_delay']=total/n if n else 0.0
                        result[prefix+'_observed']=int(n>0)
        return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    p.add_argument('--output',type=Path,default=Path('data/processed/features_2022_jan.csv'))
    p.add_argument('--target-start',default='2022-01-03')
    p.add_argument('--target-end',default='2022-01-14')
    a=p.parse_args()
    flights=[json.loads(line) for line in a.input.open()]
    histories=Histories(flights)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    rows=0
    with a.output.open('w',newline='') as out:
        writer=None
        for f in flights:
            if not a.target_start<=f['date']<a.target_end: continue
            cutoff=f['scheduled_dep']-3600
            row={k:f[k] for k in ('id','carrier','origin','dest','flight_number','date','scheduled_duration','local_dep_hour')}
            row['cutoff_utc']=datetime.fromtimestamp(cutoff,timezone.utc).isoformat()
            row['label_available_utc']=datetime.fromtimestamp(f['actual_arr'],timezone.utc).isoformat()
            row['target_arr_delay']=f['arr_delay']
            row.update(histories.features(f,cutoff))
            if writer is None:
                writer=csv.DictWriter(out,fieldnames=list(row)); writer.writeheader()
            writer.writerow(row); rows+=1
    print(json.dumps(dict(target_rows=rows,source_rows=len(flights),output=str(a.output))))

if __name__=='__main__': main()
