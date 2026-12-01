"""Independently recompute saved metrics and check serialized model predictions."""
import hashlib,json,pickle
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error

r=json.loads(Path('reports/baselines_january.json').read_text())
assert r['versions']['numpy']=='1.26.4'
assert len(r['results'])==32
path=Path('data/processed/features_2022_jan.csv')
assert hashlib.sha256(path.read_bytes()).hexdigest()==r['feature_file_sha256']
f=pd.read_csv(path,dtype={'flight_number':str})
f['route']=f['origin']+'>'+f['dest'];f['weekday']=pd.to_datetime(f['date']).dt.dayofweek
f=f[f['date']>='2022-01-10'].set_index('id')
root=Path('data/processed/baselines')
pred=pd.read_csv(root/'validation_predictions.csv').set_index('id')
assert len(pred)==r['validation_rows'] and pred.index.is_unique
assert set(pred.index)==set(f.index)
f=f.loc[pred.index]
assert np.allclose(f.target_arr_delay,pred.target_arr_delay)
checks=0
for row in r['results']:
    column=row['config'] if row['family']=='constant' else f"{row['family']}_{row['config']}_{row['seed']}"
    values=pred[column].to_numpy();y=pred.target_arr_delay.to_numpy()
    assert np.isfinite(values).all()
    assert abs(mean_absolute_error(y,values)-row['mae'])<1e-8
    assert abs(np.sqrt(mean_squared_error(y,values))-row['rmse'])<1e-8
    checks+=2
for config,cols in r['feature_configs'].items():
    assert not set(cols)&{'id','target_arr_delay','cutoff_utc','label_available_utc'}
    assert all(not c.startswith('actual_') for c in cols)
    X=f.iloc[:100][cols]
    for family in ('CatBoost','MLP'):
        seed=r['seeds'][0]
        if family=='CatBoost':
            m=CatBoostRegressor();m.load_model(str(root/f'CatBoost_{config}_{seed}.cbm'))
            values=m.predict(X)
        else:
            with (root/f'MLP_{config}_{seed}.pkl').open('rb') as src:bundle=pickle.load(src)
            values=bundle['model'].predict(bundle['preprocessor'].transform(X).astype(np.float32))*bundle['target_scale']+bundle['target_center']
        assert np.allclose(values,pred.iloc[:100][f'{family}_{config}_{seed}'],atol=1e-6)
        checks+=1
Path('reports/baseline_validation.json').write_text(json.dumps(dict(status='passed',checks=checks,
    metric_checks=64,serialized_model_checks=10,validation_rows=len(pred)),indent=2)+'\n')
print('Passed',checks,'metric and serialized-model checks')
