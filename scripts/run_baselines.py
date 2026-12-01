"""Matched CatBoost and one-hot MLP ablations on the January development window."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='4'
import argparse, hashlib, json, pickle, time
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from threadpoolctl import threadpool_limits
import sklearn, catboost

p=argparse.ArgumentParser()
p.add_argument('--seeds',nargs='+',type=int,default=[534,535,536])
p.add_argument('--epochs',type=int,default=30)
p.add_argument('--iterations',type=int,default=400)
a=p.parse_args()
threadpool_limits(limits=4)
path=Path('data/processed/features_2022_jan.csv')
frame=pd.read_csv(path,dtype={'flight_number':str})
frame['route']=frame['origin']+'>'+frame['dest']
frame['weekday']=pd.to_datetime(frame['date']).dt.dayofweek
valid=frame['date']>='2022-01-10'
fit_cutoff=frame.loc[valid,'cutoff_utc'].min()
train=(~valid)&(frame['label_available_utc']<fit_cutoff)
assert frame.loc[train,'label_available_utc'].max()<fit_cutoff
assert not set(frame.loc[train,'id']) & set(frame.loc[valid,'id'])
ytrain=frame.loc[train,'target_arr_delay'].to_numpy()
yvalid=frame.loc[valid,'target_arr_delay'].to_numpy()
cat=['carrier','origin','dest','flight_number','route']
base=['scheduled_duration','local_dep_hour','weekday']
history=[c for c in frame if c.startswith(('origin_','dest_'))]
own=[c for c in history if '_own_' in c]
airport=[c for c in history if '_airport_others_' in c]
airline=[c for c in history if '_airline_others_' in c]
configs={'A_base':[], 'B_own':own, 'C_airport':own+airport,
         'D_airline':own+airline, 'E_both':own+airport+airline}
root=Path('data/processed/baselines');root.mkdir(parents=True,exist_ok=True)
results=[]
predictions=frame.loc[valid,['id','date','target_arr_delay']].copy()
def metrics(pred):
    assert np.isfinite(pred).all()
    return dict(mae=float(mean_absolute_error(yvalid,pred)),rmse=float(np.sqrt(mean_squared_error(yvalid,pred))))
for name,value in [('median',np.median(ytrain)),('mean',np.mean(ytrain))]:
    pred=np.full(len(yvalid),value)
    results.append(dict(family='constant',config=name,seed=None,**metrics(pred)))
    predictions[name]=pred
metadata=dict(kind='January development results; early stopping uses this validation set, not held-out test',
              train_rows=int(train.sum()),validation_rows=int(valid.sum()),fit_cutoff_utc=fit_cutoff,
              feature_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
              seeds=a.seeds,iterations_cap=a.iterations,mlp_epochs_cap=a.epochs,
              versions=dict(numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,catboost=catboost.__version__),
              split='Operating dates Jan 3–9 train, Jan 10–13 validation; training labels available before earliest validation cutoff',
              feature_configs={k:cat+base+v for k,v in configs.items()},results=results)
def save():
    Path('reports/baselines_january.json').write_text(json.dumps(metadata,indent=2)+'\n')
    predictions.to_csv(root/'validation_predictions.csv',index=False)
for config,extra in configs.items():
    cols=cat+base+extra
    Xtrain=frame.loc[train,cols]; Xvalid=frame.loc[valid,cols]
    prep=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',dtype=np.float32),cat),
                            ('num',StandardScaler(),base+extra)],sparse_threshold=1.0)
    Ztrain=prep.fit_transform(Xtrain).astype(np.float32)
    Zvalid=prep.transform(Xvalid).astype(np.float32)
    for seed in a.seeds:
        start=time.monotonic()
        model=CatBoostRegressor(iterations=a.iterations,depth=6,learning_rate=.05,loss_function='RMSE',
                eval_metric='RMSE',random_seed=seed,thread_count=4,verbose=False,
                allow_writing_files=False,early_stopping_rounds=40)
        model.fit(Xtrain,ytrain,cat_features=cat,eval_set=(Xvalid,yvalid),use_best_model=True)
        pred=model.predict(Xvalid)
        result=dict(family='CatBoost',config=config,seed=seed,trees=int(model.tree_count_),seconds=time.monotonic()-start,**metrics(pred))
        results.append(result);predictions[f'CatBoost_{config}_{seed}']=pred
        model.save_model(str(root/f'CatBoost_{config}_{seed}.cbm'))
        save(); print(json.dumps(result),flush=True)
        start=time.monotonic()
        center=float(ytrain.mean()); scale=float(ytrain.std())
        model=MLPRegressor(hidden_layer_sizes=(64,32),activation='relu',solver='adam',alpha=.01,
                batch_size=512,learning_rate_init=.001,random_state=seed,early_stopping=False)
        best=float('inf'); best_state=None; stale=0; curve=[]; best_epoch=0
        for epoch in range(a.epochs):
            model.partial_fit(Ztrain,(ytrain-center)/scale)
            pred=model.predict(Zvalid)*scale+center
            score=metrics(pred); curve.append(dict(epoch=epoch+1,**score))
            if score['rmse']<best-1e-4:
                best=score['rmse']; best_state=pickle.dumps(model); best_epoch=epoch+1; stale=0
            else: stale+=1
            if stale>=6: break
        model=pickle.loads(best_state);pred=model.predict(Zvalid)*scale+center
        result=dict(family='MLP',config=config,seed=seed,best_epoch=best_epoch,epochs_run=len(curve),
                    seconds=time.monotonic()-start,**metrics(pred))
        results.append(result);predictions[f'MLP_{config}_{seed}']=pred
        with (root/f'MLP_{config}_{seed}.pkl').open('wb') as f:
            pickle.dump(dict(preprocessor=prep,model=model,target_center=center,target_scale=scale),f)
        (root/f'MLP_{config}_{seed}_curve.json').write_text(json.dumps(curve,indent=2)+'\n')
        save();print(json.dumps(result),flush=True)
save()
