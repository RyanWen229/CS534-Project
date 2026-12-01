"""Check cached identities, recompute metrics, and reload every workflow model."""
import os
for key in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='2'
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from flight_delay.config import ModelConfig
from flight_delay.data.dataset import SnapshotFlightDataset
from flight_delay.data.graph_builder import DualGraphBundle
from flight_delay.models import HierDualFlightNet,TabularMLPBaseline,AirportSTPNBaseline
from flight_delay.training.trainer import evaluate_model
from flight_delay.training.metrics import compute_regression_metrics

torch.set_num_threads(2)
r=json.loads(Path('reports/workflow_january.json').read_text())
assert hashlib.sha256(Path('data/processed/history_2022_jan.jsonl').read_bytes()).hexdigest()==r['normalized_source_sha256']
root=Path('data/processed/integrated_january')
pred=pd.read_csv(root/'validation_predictions.csv')
tr=np.load(root/'train.npz');va=np.load(root/'validation.npz')
assert not set(tr['source_row_id'])&set(va['source_row_id'])
order=np.argsort(va['flight_snap_idx'],kind='stable')
assert np.array_equal(pred.source_row_id,va['source_row_id'][order])
ds=SnapshotFlightDataset.from_npz(root/'validation.npz',lookback_bins=6)
assert np.array_equal(pred.target_arr_delay,ds.flight_target_raw)
checks=0
for row in r['results']:
    m=compute_regression_metrics(pred.target_arr_delay.to_numpy(),pred[row['model']].to_numpy())
    for key in ('mae','rmse','p90_abs_err','f1_delay_gt15'):
        assert abs(m[key]-row[key])<1e-6,(row['model'],key)
        checks+=1
    mode=row['model']
    if mode.startswith('constant_'):continue
    cfg=ModelConfig(**r['config']['model']);cfg.mode=mode
    graph=DualGraphBundle.load(root/'dual_graphs.npz')
    if mode=='catboost':
        model=CatBoostRegressor();model.load_model(str(root/'catboost.cbm'))
        f=pd.DataFrame(np.concatenate([ds.flight_carrier_id[:,None],ds.flight_origin_id[:,None],ds.flight_dest_id[:,None],ds.flight_num_feats,ds.flight_hist_feats],axis=1))
        for i in range(3):f[i]=f[i].astype(int).astype(str)
        values=model.predict(f)
    else:
        if mode in HierDualFlightNet.VALID_MODES:model=HierDualFlightNet(graph,ds.num_cell_features,ds.num_flight_features,cfg)
        elif mode=='stpn_airport':model=AirportSTPNBaseline(graph,ds.num_cell_features,ds.num_flight_features,cfg)
        else:model=TabularMLPBaseline(graph.num_carriers,graph.num_airports,ds.num_flight_features,ds.num_hist_features,cfg)
        model.load_state_dict(torch.load(root/f'{mode}_best.pt',map_location='cpu',weights_only=False)['model_state'])
        _,values,_,_=evaluate_model(model,ds,torch.device('cpu'),snapshots_per_batch=2,max_flights_per_batch=4096,use_amp=False)
    assert np.allclose(values,pred[mode],atol=1e-6)
    checks+=1
Path('reports/workflow_validation.json').write_text(json.dumps(dict(status='passed',checks=checks,
        train_rows=len(tr['source_row_id']),validation_rows=len(pred),models=len(r['results'])-2,
        source_hash_and_row_alignment='passed'),indent=2)+'\n')
print('Workflow verification passed:',checks,'metric/model checks')
