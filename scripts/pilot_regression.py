"""Linear regression smoke experiment; not the spotlight's final benchmark."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error

frame=pd.read_csv('data/processed/features_2022_jan.csv')
frame['route']=frame['origin']+'>'+frame['dest']
frame['weekday']=pd.to_datetime(frame['date']).dt.dayofweek
valid=frame['date']>='2022-01-10'
fit_cutoff=frame.loc[valid,'cutoff_utc'].min()
train=(~valid)&(frame['label_available_utc']<fit_cutoff)
y=frame['target_arr_delay']
cat=['carrier','origin','dest','flight_number','route']
base=['scheduled_duration','local_dep_hour','weekday']
history=[c for c in frame if c.startswith(('origin_','dest_'))]
own=[c for c in history if '_own_' in c]
airport=[c for c in history if '_airport_others_' in c]
airline=[c for c in history if '_airline_others_' in c]
results=[]
def score(name,pred):
    results.append(dict(model=name,mae=float(mean_absolute_error(y[valid],pred)),
                        rmse=float(np.sqrt(mean_squared_error(y[valid],pred)))))
score('training_median',np.full(valid.sum(),y[train].median()))
score('training_mean',np.full(valid.sum(),y[train].mean()))
for name,features in [('base',[]),('own',own),('own_airport',own+airport),
                      ('own_airline',own+airline),('own_both',history)]:
    prep=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),cat),
                            ('num',StandardScaler(),base+features)])
    model=make_pipeline(prep,Ridge(alpha=100,solver='lsqr',max_iter=100,tol=1e-4,fit_intercept=False))
    center=float(y[train].mean())
    model.fit(frame.loc[train,cat+base+features],y[train]-center)
    pred=model.predict(frame.loc[valid,cat+base+features])+center
    assert np.isfinite(pred).all()
    score('ridge_'+name,pred)
report=dict(kind='pipeline smoke test, not final cross-year evaluation',train_rows=int(train.sum()),
            validation_rows=int(valid.sum()),fit_cutoff_utc=fit_cutoff,
            train_dates=['2022-01-03','2022-01-09'],validation_dates=['2022-01-10','2022-01-13'],
            caveats=['January-only pilot; no hyperparameter search or uncertainty estimates',
                     'History includes only observed-outcome records; cancellation handling unknown',
                     'Ridge is a linear diagnostic, not CatBoost or MLP',
                     'Event time approximates publication time; overdue stock starts Jan 1'],results=results)
Path('reports/pilot_regression.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
