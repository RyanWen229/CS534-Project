"""Stream an Aeolus CSV, audit it, and retain a UTC-normalized date window."""
import argparse
import csv
import json
import math
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

UTC = timezone.utc

def number(value):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError('nonfinite number')
    return x

def local_to_utc(day, clock, zone):
    # FL_DATE anchors the operating date; embedded dates in time columns may
    # have been synthesized upstream. Reject ambiguous/nonexistent DST times.
    t = datetime.fromisoformat(clock).time()
    naive = datetime.combine(datetime.fromisoformat(day).date(), t)
    candidates = set()
    for fold in (0, 1):
        aware = naive.replace(tzinfo=ZoneInfo(zone), fold=fold)
        utc = aware.astimezone(UTC)
        if utc.astimezone(ZoneInfo(zone)).replace(tzinfo=None) == naive:
            candidates.add(utc)
    if len(candidates) != 1:
        raise ValueError('ambiguous/nonexistent local departure')
    return candidates.pop()

def load_zones(path):
    zones = {}
    with open(path, newline='') as f:
        for r in csv.reader(f):
            if len(r)>11 and r[4] != '\\N' and r[11] != '\\N':
                zones[r[4]] = r[11]
    return zones

def normalize(r, zones):
    origin, dest = r['ORIGIN'], r['DEST']
    scheduled = local_to_utc(r['FL_DATE'], r['CRS_DEP_TIME'], zones[origin])
    duration = number(r['CRS_ELAPSED_TIME'])
    if not 0 < duration < 1440:
        raise ValueError('invalid scheduled duration')
    arrival = scheduled + timedelta(minutes=duration)
    # Arrival day is inferred from elapsed duration rather than same-day local
    # ARR_TIME, so overnight flights and date-line crossings are supported.
    local_arr = arrival.astimezone(ZoneInfo(zones[dest]))
    expected = datetime.fromisoformat(r['CRS_ARR_TIME']).time()
    if (local_arr.hour, local_arr.minute) != (expected.hour, expected.minute):
        raise ValueError('scheduled arrival clock mismatch')
    dep_delay = number(r['DEP_DELAY'])
    arr_delay = number(r['ARR_DELAY'])
    actual_dep = scheduled + timedelta(minutes=dep_delay)
    actual_arr = arrival + timedelta(minutes=arr_delay)
    elapsed = number(r['ACTUAL_ELAPSED_TIME'])
    if abs((actual_arr-actual_dep).total_seconds()/60-elapsed)>1:
        raise ValueError('actual elapsed mismatch')
    if actual_arr <= actual_dep:
        raise ValueError('nonpositive actual duration')
    for event, value, airport in (('departure', actual_dep, origin), ('arrival', actual_arr, dest)):
        field = 'DEP_TIME' if event == 'departure' else 'ARR_TIME'
        clock = value.astimezone(ZoneInfo(zones[airport]))
        expected_clock = datetime.fromisoformat(r[field])
        difference = (clock.hour*60+clock.minute-expected_clock.hour*60-expected_clock.minute) % 1440
        if min(difference, 1440-difference) > 1:
            raise ValueError('actual '+event+' clock mismatch')
    return dict(id=None, carrier=r['OP_CARRIER'], origin=origin, dest=dest,
                flight_number=r['OP_CARRIER_FL_NUM'], date=r['FL_DATE'][:10],
                scheduled_dep=scheduled.timestamp(), scheduled_arr=arrival.timestamp(),
                actual_dep=actual_dep.timestamp(), actual_arr=actual_arr.timestamp(),
                dep_delay=dep_delay, arr_delay=arr_delay, scheduled_duration=duration,
                local_dep_hour=datetime.fromisoformat(r['CRS_DEP_TIME']).hour)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('input', type=Path)
    p.add_argument('--start', default='2022-01-01')
    p.add_argument('--end', default='2022-01-15', help='Exclusive operating-date end')
    p.add_argument('--output', type=Path, default=Path('data/processed/history_2022_jan.jsonl'))
    p.add_argument('--report', type=Path, default=Path('reports/full_scan_2022.json'))
    a=p.parse_args(); zones=load_zones('data/metadata/openflights_airports.dat')
    months=Counter(); missing=Counter(); routes=Counter(); errors=Counter()
    labels=delayed=total=selected=0; unknown=Counter()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.input.open(newline='') as f, a.output.open('w') as out:
        reader=csv.DictReader(f)
        columns=reader.fieldnames
        for i,r in enumerate(reader):
            total+=1; day=r['FL_DATE'][:10]; months[day[:7]]+=1
            routes[(r['ORIGIN'],r['DEST'])]+=1
            for k,v in r.items():
                if v is None or v.strip().lower() in ('','nan','null','none'):
                    missing[k]+=1
            try:
                label=number(r['ARR_DELAY']); labels+=1; delayed+=label>15
            except (ValueError,TypeError):
                pass
            if not a.start<=day<a.end:
                continue
            try:
                row=normalize(r,zones); row['id']=i
                out.write(json.dumps(row)+'\n'); selected+=1
            except KeyError as e:
                unknown[str(e)]+=1
            except (ValueError,TypeError) as e:
                errors[str(e)]+=1
    report=dict(source=str(a.input),rows=total,columns=columns,months=months,
                valid_arrival_labels=labels, invalid_arrival_labels=total-labels,
                delay_rate_gt15=delayed/labels if labels else None,missing=missing,
                routes=len(routes),airports=len({x for route in routes for x in route}),
                route_frequency_counts=Counter(routes.values()),window=[a.start,a.end],
                normalized_window_rows=selected,window_rejections=errors,unknown_airports=unknown,
                caveat='Observed outcomes only; cancellation/diversion handling upstream unknown. See separate duplicate audit report.')
    a.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('rows','routes','airports','normalized_window_rows','window_rejections','unknown_airports')}))

if __name__=='__main__': main()
