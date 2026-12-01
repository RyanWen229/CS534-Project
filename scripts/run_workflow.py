#!/usr/bin/env python3
"""Reproducible audited-January bridge to all merged graph models.

This is a development workflow, never a fabricated 2024 test. Real UTC events
come from prepare_history.py; the approximate raw GNN CSV loader is bypassed.
"""
import os
for key in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='2'
import argparse,csv,hashlib,json,subprocess,sys,time
from dataclasses import asdict,fields
from datetime import datetime,timezone
from pathlib import Path
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from flight_delay.config import ProjectConfig
from flight_delay.data.aeolus_schema import RawFlightRecords
from flight_delay.data.preprocessing import build_split_tensors,fit_entity_vocab
from flight_delay.data.graph_builder import build_dual_graphs
from flight_delay.data.dataset import SnapshotFlightDataset
from flight_delay.models import HierDualFlightNet,TabularMLPBaseline,AirportSTPNBaseline
from flight_delay.training.trainer import train_neural_model,evaluate_model,set_seed
from flight_delay.training.metrics import compute_regression_metrics
from prepare_history import load_zones

MODELS=['full','airport_only','airline_only','flat_cell','no_graph','stpn_airport','mlp','catboost']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
    p.add_argument('--refresh-data',action='store_true',help='Repeat full-year scan and normalized window creation')
    p.add_argument('--skip-tests',action='store_true')
    a=p.parse_args()
    if a.epochs<1: p.error('--epochs must be positive')
    os.chdir(ROOT);torch.set_num_threads(2)
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src'))
    if not a.skip_tests:
        subprocess.run([sys.executable,'-m','pytest','tests','-q'],env=env,check=True)
    source=Path('data/processed/history_2022_jan.jsonl')
    if a.refresh_data or not source.exists():
        subprocess.run([sys.executable,'scripts/prepare_history.py','data/raw/flight_with_weather_2022.csv'],check=True)
    subprocess.run([sys.executable,'scripts/audit_window.py'],check=True)
    rows=[json.loads(line) for line in source.open()]
    bad={x['source_row_id'] for x in json.load(open('reports/time_anomalies.json'))['issues']}
    assert not {r['id'] for r in rows}&bad
    zones=load_zones('data/metadata/openflights_airports.dat');coords={}
    for r in csv.reader(open('data/metadata/openflights_airports.dat')):
        if r[4]!='\\N':coords[r[4]]=(float(r[6]),float(r[7]))
    def arr(key,dtype=np.float64):return np.array([r[key] for r in rows],dtype=dtype)
    local_dep=[];local_arr=[]
    for r in rows:
        for key,airport,output in [('scheduled_dep','origin',local_dep),('scheduled_arr','dest',local_arr)]:
            t=datetime.fromtimestamp(r[key],timezone.utc).astimezone(ZoneInfo(zones[r[airport]]))
            output.append(t.hour*60+t.minute)
    dates=np.array([r['date'] for r in rows]);dt=pd.to_datetime(dates)
    rec=RawFlightRecords(carrier=arr('carrier',str),origin=arr('origin',str),dest=arr('dest',str),
        sched_dep_utc=arr('scheduled_dep')/60,sched_arr_utc=arr('scheduled_arr')/60,
        actual_dep_utc=arr('actual_dep')/60,actual_arr_utc=arr('actual_arr')/60,
        dep_delay=arr('dep_delay',np.float32),arr_delay=arr('arr_delay',np.float32),
        crs_elapsed=arr('scheduled_duration',np.float32),local_dep_min=np.array(local_dep,dtype=np.float32),
        local_arr_min=np.array(local_arr,dtype=np.float32),month=dt.month.to_numpy(np.int16),
        day_of_week=dt.dayofweek.to_numpy(np.int16),
        o_lat=np.array([coords[r['origin']][0] for r in rows],np.float32),
        o_lon=np.array([coords[r['origin']][1] for r in rows],np.float32),
        d_lat=np.array([coords[r['dest']][0] for r in rows],np.float32),
        d_lon=np.array([coords[r['dest']][1] for r in rows],np.float32))
    valmask=(dates>='2022-01-10')&(dates<'2022-01-14')
    fit_cutoff=float(np.min(rec.sched_dep_utc[valmask]-60))
    trainmask=(dates>='2022-01-03')&(dates<'2022-01-10')&(rec.actual_arr_utc<fit_cutoff)
    def subset(mask):
        return RawFlightRecords(**{f.name:(getattr(rec,f.name)[mask] if getattr(rec,f.name) is not None else None) for f in fields(rec)})
    cfg=ProjectConfig();cfg.data.min_cell_flights=2;cfg.data.train_target_clip=None
    cfg.data.train_year=cfg.data.val_year=cfg.data.test_year=2022
    cfg.model.hidden_dim=16;cfg.model.num_heads=2;cfg.model.dropout=.1
    cfg.training.epochs=a.epochs;cfg.training.snapshots_per_batch=2;cfg.training.max_flights_per_batch=4096
    cfg.training.use_amp=False;cfg.training.loss='mse';cfg.training.patience=3;cfg.training.seed=534
    tr_rec=subset(trainmask);vocab=fit_entity_vocab(tr_rec,min_cell_flights=cfg.data.min_cell_flights)
    graph=build_dual_graphs(tr_rec,vocab,cfg.graph)
    out=Path('data/processed/integrated_january');out.mkdir(parents=True,exist_ok=True)
    vocab.save(out/'vocab.json');graph.save(out/'dual_graphs.npz')
    tensors=build_split_tensors(rec,vocab,cfg.data,is_train=False)
    indices=tensors['flight_record_index'];sets={};rowids={}
    for name,mask in [('train',trainmask),('validation',valmask)]:
        take=mask[indices]
        data={k:(v if k=='cell_bins' else v[take]) for k,v in tensors.items()}
        sets[name]=SnapshotFlightDataset(data,lookback_bins=cfg.data.lookback_bins,target_clip=None)
        order=np.argsort(data['flight_snap_idx'],kind='stable')
        rowids[name]=arr('id',np.int64)[indices[take]][order]
        np.savez_compressed(out/f'{name}.npz',**data,source_row_id=arr('id',np.int64)[indices[take]])
    train,valid=sets['train'],sets['validation']
    assert np.all(rec.actual_arr_utc[trainmask]<fit_cutoff)
    assert not set(rowids['train'])&set(rowids['validation'])
    report=dict(kind='Real January development workflow, not a held-out cross-year test',
        split_dates=dict(train=['2022-01-03','2022-01-09'],validation=['2022-01-10','2022-01-13'],test=None),
        normalized_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),source_rows=len(rows),
        train_rows=train.num_flights,validation_rows=valid.num_flights,
        excluded_unknown_train=int(trainmask.sum())-train.num_flights,excluded_unknown_validation=int(valmask.sum())-valid.num_flights,
        graph=dict(airports=graph.num_airports,carriers=graph.num_carriers,cells=graph.num_cells,
                   airport_edges=int(graph.apt_edge_index.shape[1]),flow_edges=int(graph.flow_edge_index.shape[1])),
        config=asdict(cfg),versions=dict(torch=torch.__version__,numpy=np.__version__),
        caveats=['Single seed and short training; development MAE selects checkpoints',
                 'Same cutoff hour-bin inputs within this experiment; not identical to earlier exact-cutoff rolling features',
                 'History delay values clipped by merged preprocessor to [-60,360]; training targets remain unclipped',
                 'Source publication times and pre-2022 carryover unknown; cancellation handling unknown'],results=[])
    predictions=pd.DataFrame(dict(source_row_id=rowids['validation'],target_arr_delay=valid.flight_target_raw))
    def record(name,pred,**extra):
        assert np.isfinite(pred).all()
        report['results'].append(dict(model=name,**compute_regression_metrics(valid.flight_target_raw,pred),**extra))
        predictions[name]=pred
        Path('reports/workflow_january.json').write_text(json.dumps(report,indent=2)+'\n')
        predictions.to_csv(out/'validation_predictions.csv',index=False)
        print(json.dumps(report['results'][-1]),flush=True)
    for name,value in [('constant_median',np.median(train.flight_target_raw)),('constant_mean',train.flight_target_raw.mean())]:
        record(name,np.full(valid.num_flights,value))
    for mode in a.models:
        set_seed(cfg.training.seed);start=time.monotonic()
        if mode=='catboost':
            def pack(ds):
                f=pd.DataFrame(np.concatenate([ds.flight_carrier_id[:,None],ds.flight_origin_id[:,None],ds.flight_dest_id[:,None],ds.flight_num_feats,ds.flight_hist_feats],axis=1))
                for i in range(3):f[i]=f[i].astype(int).astype(str)
                return f
            model=CatBoostRegressor(iterations=300,depth=6,learning_rate=.05,loss_function='RMSE',eval_metric='MAE',
                thread_count=2,random_seed=534,verbose=False,allow_writing_files=False)
            model.fit(pack(train),train.flight_target_raw,cat_features=[0,1,2],eval_set=(pack(valid),valid.flight_target_raw),early_stopping_rounds=40)
            pred=model.predict(pack(valid));model.save_model(str(out/'catboost.cbm'))
            record(mode,pred,seconds=time.monotonic()-start,trees=model.tree_count_);continue
        cfg.model.mode=mode
        if mode in HierDualFlightNet.VALID_MODES:model=HierDualFlightNet(graph,train.num_cell_features,train.num_flight_features,cfg.model)
        elif mode=='stpn_airport':model=AirportSTPNBaseline(graph,train.num_cell_features,train.num_flight_features,cfg.model)
        else:model=TabularMLPBaseline(graph.num_carriers,graph.num_airports,train.num_flight_features,train.num_hist_features,cfg.model)
        summary=train_neural_model(model,train,valid,cfg.training,out,mode,device=torch.device('cpu'))
        metrics,pred,truth,weeks=evaluate_model(model,valid,torch.device('cpu'),snapshots_per_batch=2,max_flights_per_batch=4096,use_amp=False)
        assert np.array_equal(truth,valid.flight_target_raw)
        record(mode,pred,seconds=time.monotonic()-start,best_epoch=summary['best_epoch'],parameters=summary['num_params'])
    lines=['# 合并后真实数据端到端流程验证','','仅为 2022 年一月开发窗口；单种子、短训练，不是正式跨年结论。','',
           f'训练 {train.num_flights:,} 条，验证 {valid.num_flights:,} 条。模型使用相同 UTC 数据、冻结训练图及小时历史桶。','',
           '|模型|MAE（分钟）|RMSE（分钟）|','|---|---:|---:|']
    for r in report['results']:lines.append('|%s|%.3f|%.3f|'%(r['model'],r['mae'],r['rmse']))
    lines+=['','原始预测、冻结词表、图、快照缓存与模型保存在 data/processed/integrated_january/。参数及限制见 workflow_january.json。',
            '与之前的滚动摘要实验使用不同输入窗口，不能直接将两张表作为公平模型比较。','']
    Path('reports/workflow_january.md').write_text('\n'.join(lines))
    subprocess.run([sys.executable,'scripts/verify_workflow.py'],check=True)

if __name__=='__main__':main()
