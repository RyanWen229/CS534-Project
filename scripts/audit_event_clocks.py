"""Compare reconstructed UTC event times with source local actual clocks."""
import csv,json
from datetime import datetime,timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from prepare_history import normalize,load_zones
zones=load_zones('data/metadata/openflights_airports.dat')
checked=0; issues=[]
with open('data/raw/flight_with_weather_2022.csv',newline='') as src:
    for i,r in enumerate(csv.DictReader(src)):
        if not '2022-01-01'<=r['FL_DATE'][:10]<'2022-01-15':continue
        try:f=normalize(r,zones)
        except (ValueError,TypeError,KeyError):continue
        checked+=1
        for event,field,airport in [('dep','DEP_TIME','ORIGIN'),('arr','ARR_TIME','DEST')]:
            reconstructed=datetime.fromtimestamp(f['actual_'+event],timezone.utc).astimezone(ZoneInfo(zones[r[airport]]))
            expected=datetime.fromisoformat(r[field])
            delta=(reconstructed.hour*60+reconstructed.minute-expected.hour*60-expected.minute)%1440
            if min(delta,1440-delta)>1:
                issues.append(dict(source_row_id=i,event=event,clock_difference_minutes=min(delta,1440-delta)))
report=dict(checked_rows=checked,tolerance_minutes=1,actual_clock_mismatches=issues)
Path('reports/event_clock_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(checked_rows=checked,mismatches=len(issues))))
