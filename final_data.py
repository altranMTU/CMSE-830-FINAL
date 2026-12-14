"""Collect historical Monza data, cache raw responses, and construct one row per lap."""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
CACHE = DATA / 'cache'
DRY = ['SOFT', 'MEDIUM', 'HARD']
KEY = ['session_key', 'driver_number', 'lap_number']
API = 'https://api.openf1.org/v1'

def fetch(endpoint, **params):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / (endpoint + '_' + '_'.join(f'{k}-{v}' for k,v in sorted(params.items())).replace(' ', '_') + '.json')
    if path.exists():
        return pd.DataFrame(json.loads(path.read_text(encoding='utf-8')))
    s = requests.Session()
    s.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1, status_forcelist=[429,500,502,503,504], allowed_methods=['GET'])))
    print(f'Downloading {endpoint}: {params}', flush=True)
    r = s.get(f'{API}/{endpoint}', params=params, timeout=60)
    r.raise_for_status()
    records = r.json()
    if not isinstance(records, list) or not records:
        raise ValueError(f'No data: {endpoint} {params}')
    path.write_text(json.dumps(records), encoding='utf-8')
    time.sleep(0.4)
    return pd.DataFrame(records)

def numeric(df, columns):
    for c in columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df

def prepare(laps, stints, pits, year, key, track=None):
    l = numeric(laps.copy(), KEY + ['lap_duration'])
    s = numeric(stints.copy(), ['session_key','driver_number','lap_start','lap_end','tyre_age_at_start','stint_number'])
    p = numeric(pits.copy(), KEY)
    audit = {'year':year, 'session_key':key, 'raw_laps':len(l), 'duplicate_lap_rows':int(l.duplicated(KEY, keep=False).sum()), 'missing_lap_time':int(l.lap_duration.isna().sum())}
    l = l.dropna(subset=KEY).drop_duplicates(KEY, keep=False)
    s = s.dropna(subset=['session_key','driver_number','lap_start','lap_end','tyre_age_at_start']).drop_duplicates()
    s['compound'] = s['compound'].astype(str).str.strip().str.upper()
    l = l.merge(s[['session_key','driver_number','stint_number','lap_start','lap_end','tyre_age_at_start','compound']], on=KEY[:2], how='left')
    l = l[l.lap_number.between(l.lap_start,l.lap_end)].copy()
    audit['ambiguous_stint_rows'] = int(l.duplicated(KEY, keep=False).sum())
    l = l.drop_duplicates(KEY, keep=False)
    audit['matched_unique_laps'] = len(l)
    l['tyre_age'] = l.lap_number-l.lap_start+l.tyre_age_at_start+1
    l['year'] = year
    l['race_laps'] = int(pd.to_numeric(laps.lap_number,errors='coerce').max())
    l['race_progress'] = l.lap_number/l.race_laps
    l['is_pit_in_lap'] = l.set_index(KEY).index.isin(p.dropna(subset=KEY).set_index(KEY).index)
    out = l['is_pit_out_lap'].astype(str).str.lower()
    valid = l.lap_duration.gt(0) & np.isfinite(l.lap_duration) & l.tyre_age.ge(1) & l.compound.isin(DRY)
    audit['invalid_or_non_dry'] = int((~valid).sum())
    eligible = valid & l.lap_number.gt(1) & ~l.is_pit_in_lap & out.eq('false')
    audit['first_or_pit_or_unknown_out_flag'] = int((valid & ~eligible).sum())
    l = l[eligible].copy()
    l['track_status'] = 'unknown'
    if track is not None:
        t = track.rename(columns={'DriverNumber':'driver_number','LapNumber':'lap_number','TrackStatus':'track_status'}).copy()
        numeric(t,['driver_number','lap_number'])
        t = t.dropna(subset=['driver_number','lap_number']).drop_duplicates(['driver_number','lap_number'],keep=False)
        t['track_status'] = t.track_status.astype(str).str.replace(r'\.0$','',regex=True)
        l = l.drop(columns='track_status').merge(t[['driver_number','lap_number','track_status']], on=['driver_number','lap_number'],how='left',validate='one_to_one')
        l['track_status'] = l.track_status.fillna('unknown')
    audit['track_status_known'] = int((~l.track_status.isin(['unknown','nan','None',''])).sum())
    audit['eligible_laps'] = len(l)
    p['year'] = year
    p['lane_duration_seconds'] = pd.to_numeric(p.get('lane_duration',pd.Series(np.nan,index=p.index)),errors='coerce').fillna(pd.to_numeric(p.get('pit_duration',pd.Series(np.nan,index=p.index)),errors='coerce'))
    return l[KEY+['year','race_laps','race_progress','stint_number','compound','tyre_age','lap_duration','track_status']], p[KEY+['year','lane_duration_seconds']], audit

STRATEGY_COLUMNS = ['year','driver_number','race_laps','pit_lap','first','second','first_age','second_age']

def historical_one_stops(laps, stints, pits, year):
    """Only compare full-distance, two-stint, one-stop dry races with consistent boundaries."""
    l = numeric(laps.copy(), ['driver_number','lap_number'])
    s = numeric(stints.copy(), ['driver_number','lap_start','lap_end','tyre_age_at_start'])
    p = numeric(pits.copy(), ['driver_number','lap_number'])
    distance = l.lap_number.max()
    records = []
    for driver, rows in l.groupby('driver_number'):
        if not np.isfinite(distance) or set(rows.lap_number.dropna()) != set(range(1,int(distance)+1)):
            continue
        st = s[s.driver_number.eq(driver)].sort_values('lap_start')
        stops = p[p.driver_number.eq(driver)]
        if len(st) != 2 or len(stops) != 1:
            continue
        a,b = st.iloc[0],st.iloc[1]
        pit = stops.iloc[0].lap_number
        first,second = str(a.compound).upper(),str(b.compound).upper()
        if (not np.isfinite(pit) or a.lap_start != 1 or a.lap_end != pit or
            b.lap_start != pit+1 or b.lap_end != distance or first == second or
            first not in DRY or second not in DRY):
            continue
        ages = [a.tyre_age_at_start,b.tyre_age_at_start]
        if not all(np.isfinite(x) and x >= 0 and x == int(x) for x in ages):
            continue
        records.append([year,int(driver),int(distance),int(pit),first,second,*map(int,ages)])
    return pd.DataFrame(records,columns=STRATEGY_COLUMNS)

def collect(years):
    DATA.mkdir(exist_ok=True)
    tables, pit_tables, audits, strategies = [], [], [], []
    for year in years:
        sessions = fetch('sessions',year=year,session_name='Race')
        # Avoid choosing Imola when filtering country=Italy.
        sessions = sessions[sessions.circuit_short_name.astype(str).str.contains('monza',case=False,na=False)]
        if len(sessions)!=1:
            raise ValueError(f'Expected one Monza race for {year}; found {len(sessions)}')
        key = int(sessions.iloc[0].session_key)
        archive = DATA / f'track_status_{year}.csv'
        track = pd.read_csv(archive) if archive.exists() else None
        raw_laps, raw_stints, raw_pits = (fetch(endpoint, session_key=key) for endpoint in ('laps','stints','pit'))
        l,p,a = prepare(raw_laps,raw_stints,raw_pits,year,key,track)
        strategies.append(historical_one_stops(raw_laps,raw_stints,raw_pits,year))
        tables.append(l); pit_tables.append(p); audits.append(a)
        print(a,flush=True)
    pd.concat(tables,ignore_index=True).to_csv(DATA/'laps.csv',index=False)
    pd.concat(pit_tables,ignore_index=True).to_csv(DATA/'pits.csv',index=False)
    pd.DataFrame(audits).to_csv(DATA/'audit.csv',index=False)
    pd.concat(strategies,ignore_index=True).to_csv(DATA/'historical_strategies.csv',index=False)
    print('Saved processed datasets in data/.')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--years',nargs='+',type=int,default=[2023,2024,2025])
    args=parser.parse_args()
    collect(sorted(set(args.years)))

if __name__ == '__main__':
    main()
