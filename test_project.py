"""Small reproducible synthetic tests; not real F1 data or evidence."""
import numpy as np
import pandas as pd
from final_data import prepare, historical_one_stops
from data_pipeline import prepare_laps, compare_pit_windows
from modeling import fit_evaluate, strategy_table

def test_pipeline():
    l=pd.DataFrame({'session_key':[1]*6,'driver_number':[44]*6,'lap_number':list(range(1,7)),'lap_duration':[100,82,85,105,100,83],'is_pit_out_lap':[False,False,False,False,True,False]})
    s=pd.DataFrame({'session_key':[1,1],'driver_number':[44,44],'lap_start':[1,5],'lap_end':[4,6],'tyre_age_at_start':[2,0],'stint_number':[1,2],'compound':['MEDIUM','HARD']})
    p=pd.DataFrame({'session_key':[1],'driver_number':[44],'lap_number':[4],'pit_duration':[22.]})
    track=pd.DataFrame({'DriverNumber':[44,44,44],'LapNumber':[2,3,6],'TrackStatus':[1,4,1]})
    out,pits,audit=prepare(l,s,p,2023,1,track)
    assert out.lap_number.tolist()==[2,3,6]
    assert out.tyre_age.tolist()==[4,5,2]
    assert out.track_status.tolist()==['1','4','1']
    assert audit['eligible_laps']==3 and pits.lane_duration_seconds.iloc[0]==22
    historical=historical_one_stops(l,s,p,2023)
    assert historical.pit_lap.tolist()==[4] and historical.first_age.tolist()==[2]
    original,_,report=prepare_laps(l,s,p)
    assert original.loc[original.lap_number.eq(2),'tyre_age'].iloc[0]==4
    assert report['pit_affected_laps']==2
    assert historical_one_stops(l,s,p.assign(lap_number=3),2023).empty

def test_models():
    rng=np.random.default_rng(34); rows=[]
    for year in [2023,2024,2025]:
        for driver in range(1,9):
            pit=20+driver
            for lap in range(2,54):
                c='MEDIUM' if lap<=pit else 'HARD'; age=lap if lap<=pit else lap-pit
                rows.append({'year':year,'driver_number':driver,'lap_number':lap,'race_laps':53,'race_progress':lap/53,'compound':c,'tyre_age':age,'lap_duration':80+(c=='HARD')+.035*age+.0015*age**2-2*lap/53+rng.normal(0,.4)})
    df=pd.DataFrame(rows)
    scores,pred,best,model,dev,test,threshold=fit_evaluate(df)
    assert set(dev.year)=={2023,2024} and set(test.year)=={2025}
    assert len(scores)==12 and set(pred.year)=={2025}
    t=strategy_table(model,dev,53,'MEDIUM','HARD',22)
    t2=strategy_table(model,dev,53,'MEDIUM','HARD',25)
    assert not t.empty and np.allclose(t2.total_seconds-t.total_seconds,3)
    assert t.loc[t.total_seconds.idxmin(),'pit_lap']==t2.loc[t2.total_seconds.idxmin(),'pit_lap']
    print('Synthetic test: model selection and simulator passed.')
if __name__=='__main__':
    test_pipeline();test_models();print('All synthetic checks passed.')
