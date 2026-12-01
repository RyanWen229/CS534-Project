"""Meaningful leakage and timezone checks for history construction."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from prepare_history import local_to_utc, normalize
from build_history_features import Histories

def flight(carrier='AA',origin='JFK',dest='ORD',dep=10000,arr=15000,dd=10,ad=20):
    return dict(carrier=carrier,origin=origin,dest=dest,scheduled_dep=dep-dd*60,
                actual_dep=dep,actual_arr=arr,dep_delay=dd,arr_delay=ad)

class HistoryTest(unittest.TestCase):
    def test_cutoff_and_group_exclusion(self):
        target=flight()
        known=flight(dep=9000,arr=9500,dd=12,ad=30)
        future=flight(dep=11000,arr=12000,dd=500,ad=900)
        boundary=flight(dep=10000,arr=13000,dd=50)
        airport_other=flight(carrier='UA',dep=9200,arr=18000,dd=20)
        airline_other=flight(origin='LAX',dep=9300,arr=18000,dd=40)
        h=Histories([known,future,boundary,airport_other,airline_other])
        x=h.features(target,10000)
        self.assertEqual(x['origin_own_dep_1h_count'],1)
        self.assertEqual(x['origin_own_dep_1h_mean_delay'],12)
        self.assertEqual(x['origin_airport_others_dep_1h_mean_delay'],20)
        self.assertEqual(x['origin_airline_others_dep_1h_mean_delay'],40)
        self.assertEqual(x['dest_own_arr_1h_mean_delay'],30)
        self.assertEqual(x['origin_own_arr_1h_observed'],0)
        # Changing outcomes of a future event must not change observed delays.
        future['dep_delay']=600; future['arr_delay']=1000
        y=Histories([known,future,boundary,airport_other,airline_other]).features(target,10000)
        for key in x:
            if 'mean_delay' in key: self.assertEqual(x[key],y[key])
    def test_target_self_exclusion(self):
        target=flight(dep=8000,arr=9000)
        x=Histories([target]).features(target,10000)
        self.assertEqual(x['origin_own_dep_1h_count'],0)
        self.assertEqual(x['dest_own_arr_1h_count'],0)
        self.assertEqual(x['origin_airport_others_dep_1h_count'],0)

    def test_overdue_stock(self):
        f=flight(dep=11000,dd=20)
        h=Histories([f]); target=flight()
        self.assertEqual(h.features(target,10000)['origin_own_overdue'],1)
        self.assertEqual(h.features(target,12000)['origin_own_overdue'],0)
    def test_overnight_normalization(self):
        row=dict(ORIGIN='JFK',DEST='ORD',FL_DATE='2022-01-01 00:00:00',
                 CRS_DEP_TIME='2022-01-01 23:30:00',CRS_ARR_TIME='2022-01-01 00:30:00',
                 CRS_ELAPSED_TIME='120',DEP_DELAY='30',ARR_DELAY='60',
                 ACTUAL_ELAPSED_TIME='150',DEP_TIME='2022-01-02 00:00:00',ARR_TIME='2022-01-02 01:30:00',OP_CARRIER='AA',OP_CARRIER_FL_NUM='1')
        f=normalize(row,{'JFK':'America/New_York','ORD':'America/Chicago'})
        self.assertEqual(f['scheduled_arr']-f['scheduled_dep'],7200)
        self.assertEqual(f['actual_arr']-f['actual_dep'],9000)
        row['CRS_ARR_TIME']='2022-01-01 01:30:00'
        with self.assertRaisesRegex(ValueError,'scheduled arrival clock mismatch'):
            normalize(row,{'JFK':'America/New_York','ORD':'America/Chicago'})

    def test_actual_clock_mismatch(self):
        row=dict(ORIGIN='JFK',DEST='ORD',FL_DATE='2022-01-01 00:00:00',
                 CRS_DEP_TIME='2022-01-01 23:30:00',CRS_ARR_TIME='2022-01-01 00:30:00',
                 CRS_ELAPSED_TIME='120',DEP_DELAY='30',ARR_DELAY='60',
                 ACTUAL_ELAPSED_TIME='150',DEP_TIME='2022-01-02 00:00:00',
                 ARR_TIME='2022-01-02 01:47:00',OP_CARRIER='AA',OP_CARRIER_FL_NUM='1')
        with self.assertRaisesRegex(ValueError,'actual arrival clock mismatch'):
            normalize(row,{'JFK':'America/New_York','ORD':'America/Chicago'})

    def test_dst_and_local_time(self):
        winter=local_to_utc('2022-01-01','2022-01-01 12:00:00','America/New_York')
        summer=local_to_utc('2022-07-01','2022-07-01 12:00:00','America/New_York')
        self.assertEqual(winter.hour,17); self.assertEqual(summer.hour,16)
        with self.assertRaises(ValueError):
            local_to_utc('2022-11-06','2022-11-06 01:30:00','America/New_York')
        with self.assertRaises(ValueError):
            local_to_utc('2022-03-13','2022-03-13 02:30:00','America/New_York')

if __name__=='__main__': unittest.main()
