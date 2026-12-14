"""Streamlit interface for the F1 pit-stop strategy extension."""
from pathlib import Path
import pandas as pd
import altair as alt
import streamlit as st
from modeling import fit_evaluate, strategy_table

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
@st.cache_data
def load(path, modified):
    return pd.read_csv(path)

def get(name):
    path=DATA/name
    return load(path,path.stat().st_mtime)

@st.cache_resource
def analyze(df, typical_only):
    return fit_evaluate(df,typical_only)

def render():
    st.title('F1 Pit Strategy Lab')
    st.caption('Monza · Historical lap analysis, out-of-race prediction and one-stop scenarios')
    st.write('Explore how tire age and compound relate to lap time, assess predictions on an unseen race, and compare hypothetical pit laps. This is a historical what-if tool, not live race advice.')

    if not (DATA/'laps.csv').exists():
        st.info('First collect the historical data using the terminal command below. The app does not repeatedly call the API.')
        st.code('python data_pipeline.py\nstreamlit run app.py',language='bash')
        st.stop()
    try:
        df=get('laps.csv'); pits=get('pits.csv'); audit=get('audit.csv')
    except Exception as exc:
        st.error(f'Could not read processed data: {exc}'); st.stop()
    if df.empty:
        st.error('No eligible lap data. Inspect data/audit.csv.'); st.stop()
    with st.sidebar:
        st.header('Analysis settings')
        years=sorted(df.year.unique())
        st.write('Available years:', ', '.join(map(str,years)))
        known=(~df.track_status.astype(str).isin(['unknown','nan','None',''])).sum()
        green_only=st.checkbox('Only confirmed green laps',value=False,disabled=bool(known==0),help='Requires optional archive track-status data. Missing statuses are excluded when enabled.')
        typical_only=st.checkbox('Fit only typical-pace laps',value=False,help='Sensitivity check: Omit unusually slow laps when fitting models. Validation and test metrics still use all eligible laps.')
        st.caption('A slow lap is not necessarily a safety-car lap. Filtering by pace is a sensitivity analysis, not a track-status classification.')
    if green_only:
        df=df[df.track_status.astype(str).eq('1')].copy()
        if df.empty:
            st.warning('No confirmed green laps. Disable the filter.'); st.stop()

    m1,m2,m3=st.columns(3)
    m1.metric('Eligible laps',f'{len(df):,}'); m2.metric('Race years',df.year.nunique()); m3.metric('Median lap time',f'{df.lap_duration.median():.2f} s')
    explore,quality,validation,strategy=st.tabs(['Race explorer','Data quality','Model validation','Pit-stop simulator'])
    with explore:
        year=st.selectbox('Explore race year',sorted(df.year.unique()),index=len(df.year.unique())-1)
        race=df[df.year.eq(year)]
        drivers=sorted(race.driver_number.unique()); selected=st.multiselect('Driver numbers',drivers,default=drivers[:min(4,len(drivers))])
        view=race[race.driver_number.isin(selected)]
        colors=alt.Scale(domain=['SOFT','MEDIUM','HARD'],range=['#e05252','#e2b62e','#b3b8c0'])
        if view.empty:
            st.info('Select at least one driver.')
        else:
            st.subheader('Lap times throughout the race')
            chart=alt.Chart(view).mark_point(filled=True,size=45).encode(x=alt.X('lap_number:Q',title='Race lap'),y=alt.Y('lap_duration:Q',title='Lap time (s)',scale=alt.Scale(zero=False)),color=alt.Color('compound:N',scale=colors),shape='driver_number:N',tooltip=['driver_number','lap_number','compound','tyre_age','lap_duration'])
            st.altair_chart(chart.interactive(),use_container_width=True)
            st.subheader('Tire age and lap time')
            scatter=alt.Chart(view).mark_circle(opacity=.4).encode(x=alt.X('tyre_age:Q',title='Tire age (laps)'),y=alt.Y('lap_duration:Q',title='Lap time (s)',scale=alt.Scale(zero=False)),color=alt.Color('compound:N',scale=colors),tooltip=['driver_number','compound','tyre_age','lap_duration'])
            trend=alt.Chart(view).mark_line().encode(x='tyre_age:Q',y='median(lap_duration):Q',color=alt.Color('compound:N',scale=colors))
            st.altair_chart((scatter+trend).interactive(),use_container_width=True)
            st.caption('Lines show observed median lap times at each age, not isolated causal effects of wear.')
            st.dataframe(view.groupby('compound').lap_duration.agg(['count','mean','median','std']).round(3),use_container_width=True)
        st.subheader('Recorded pit stops')
        p=pits[pits.year.eq(year) & pits.driver_number.isin(selected)]
        st.dataframe(p[['driver_number','lap_number','lane_duration_seconds']],hide_index=True,use_container_width=True)
        st.caption('Pit-lane duration is not identical to net time lost relative to staying on track.')
    with quality:
        st.subheader('Data preparation audit')
        st.dataframe(audit,use_container_width=True,hide_index=True)
        st.write('Remove ambiguous lap/stint matches, missing or invalid lap times, wet compounds, first laps, pit-in laps and pit-out laps. Tire age includes any age at the start of the stint.')
        st.dataframe(df.groupby(['year','compound']).size().rename('laps').reset_index(),hide_index=True,use_container_width=True)
        st.write('Track status (unknown if no supplementary CSV is provided):')
        st.dataframe(df.groupby(['year','track_status'],dropna=False).size().rename('laps').reset_index(),hide_index=True,use_container_width=True)
        st.download_button('Download analyzed laps CSV',df.to_csv(index=False),'analyzed_laps.csv','text/csv')
    try:
        scores,preds,best,model,dev,test,threshold=analyze(df,typical_only)
    except Exception as exc:
        with validation: st.warning(f'Models unavailable: {exc}')
        with strategy: st.warning('Model training is required before simulating strategies.')
        st.stop()
    with validation:
        st.subheader('Prediction on a held-out race')
        model_years=sorted(df.year.unique())
        st.write(f'Training: {model_years[:-2]} · validation: {model_years[-2]} · test: {model_years[-1]}. Select lowest validation RMSE; refit on development years before test evaluation.')
        if typical_only: st.caption(f'Training-derived typical-pace cutoff: {threshold:.2f} seconds. Test metrics for all eligible laps remain visible.')
        test_scores = scores[scores.Split.eq('Test (all eligible)')]
        selected_score = test_scores.loc[test_scores.Model.eq(best)].iloc[0]
        baseline_score = test_scores.loc[test_scores.Model.eq('Compound mean')].iloc[0]
        improvement = float(baseline_score.RMSE - selected_score.RMSE)
        st.subheader('Final project results')
        r1, r2, r3 = st.columns(3)
        r1.metric('Selected model', best)
        r2.metric('Held-out test RMSE', f'{selected_score.RMSE:.3f} s')
        r3.metric('Baseline test RMSE', f'{baseline_score.RMSE:.3f} s')
        r4, r5, r6 = st.columns(3)
        r4.metric('RMSE reduction vs baseline', f'{improvement:+.3f} s')
        r5.metric('Selected model test MAE', f'{selected_score.MAE:.3f} s')
        r6.metric('Selected model test R²', f'{selected_score.R2:.3f}')
        st.caption('Model selected using validation RMSE, not test RMSE. A negative reduction means the selected model underperformed the baseline on the held-out race.')
        st.dataframe(scores.round(3),hide_index=True,use_container_width=True)
        st.download_button('Download model scores',scores.to_csv(index=False),'model_scores.csv','text/csv')
        st.altair_chart(alt.Chart(scores[scores.Split.eq('Test (all eligible)')]).mark_bar().encode(x=alt.X('RMSE:Q',title='Test RMSE (seconds)'),y=alt.Y('Model:N',sort='-x'),tooltip=['Model','MAE','RMSE','R2','N']),use_container_width=True)
        choice=st.selectbox('Inspect test predictions',list(preds.Model.unique()),index=list(preds.Model.unique()).index(best))
        pp=preds[preds.Model.eq(choice)].copy()
        lo=min(pp.lap_duration.min(),pp.prediction.min()); hi=max(pp.lap_duration.max(),pp.prediction.max())
        ideal=pd.DataFrame({'x':[lo,hi],'y':[lo,hi]})
        a=alt.Chart(pp).mark_circle(opacity=.5).encode(x=alt.X('lap_duration:Q',title='Actual (s)',scale=alt.Scale(domain=[lo,hi])),y=alt.Y('prediction:Q',title='Predicted (s)',scale=alt.Scale(domain=[lo,hi])),color=alt.Color('compound:N',scale=colors),tooltip=['driver_number','lap_number','lap_duration','prediction'])
        b=alt.Chart(ideal).mark_line(strokeDash=[5,5],color='gray').encode(x='x:Q',y='y:Q')
        st.altair_chart(a+b,use_container_width=True)
        st.write('Largest absolute errors on the held-out race:')
        pp['absolute_error']=(pp.prediction-pp.lap_duration).abs()
        st.dataframe(pp.nlargest(10,'absolute_error').round(3),hide_index=True,use_container_width=True)
        st.caption('A higher R² or lower RMSE does not prove that the model predicts the effect of a pit stop causally. Differences across seasons, drivers, traffic and tire allocations remain.')
    with strategy:
        st.subheader('Compare one-stop strategies')
        st.write(f'Using {best}, selected on validation data. Estimates represent modeled race pace, not observed race totals.')
        race_laps=int(test.race_laps.max())
        compounds=sorted(dev.compound.unique())
        if len(compounds)<2:
            st.warning('At least two tire compounds are required.'); st.stop()
        recorded = None
        hist_path = DATA/'historical_strategies.csv'
        if hist_path.exists():
            hist = get('historical_strategies.csv')
            hist = hist[hist.year.eq(test.year.max()) & hist['first'].isin(compounds) & hist['second'].isin(compounds)]
            if not hist.empty:
                labels = ['Custom scenario'] + [f"Driver {int(r.driver_number)}: {r['first']} → {r['second']}, pit lap {int(r.pit_lap)}" for _,r in hist.iterrows()]
                scenario = st.selectbox('Compare against a recorded one-stop strategy',labels)
                if scenario != labels[0]:
                    recorded = hist.iloc[labels.index(scenario)-1]
            else:
                st.caption('No full-distance one-stop record has consistent stint boundaries and supported compounds. Use a custom scenario.')
        if recorded is None:
            c1,c2=st.columns(2)
            first=c1.selectbox('Starting compound',compounds,index=compounds.index('MEDIUM') if 'MEDIUM' in compounds else 0)
            remaining=[c for c in compounds if c!=first]
            second=c2.selectbox('Second compound',remaining,index=remaining.index('HARD') if 'HARD' in remaining else 0)
            c3,c4=st.columns(2)
            start_age=c3.number_input('Starting tire age before race',0,10,0)
            new_age=c4.number_input('Second tire age before stint',0,10,0)
        else:
            first,second=recorded['first'],recorded['second']
            start_age,new_age=int(recorded.first_age),int(recorded.second_age)
            race_laps=int(recorded.race_laps)
            st.write(f'Recorded tire ages before stints: {start_age}, {new_age} laps.')
        loss=st.slider('Assumed net pit-stop time loss (seconds)',10.0,40.0,22.0,.5)
        table=strategy_table(model,dev,race_laps,first,second,loss,start_age,new_age)
        if table.empty:
            st.warning('No feasible one-stop candidate within the observed tire-age support. Choose another compound combination or initial tire age.'); st.stop()
        bestrow=table.loc[table.total_seconds.idxmin()]
        options=table.pit_lap.astype(int).tolist()
        reference = int(recorded.pit_lap) if recorded is not None else None
        chosen=st.select_slider('Compare with pit lap',options,value=reference if reference in options else options[len(options)//2],key=f'compare_{reference}_{first}_{second}_{start_age}_{new_age}_{options[0]}_{options[-1]}')
        if reference is not None:
            if reference in options:
                ref_loss=table.loc[table.pit_lap.eq(reference),'loss_vs_best'].iloc[0]
                st.metric('Estimated savings vs recorded pit lap', f'{ref_loss:.2f} s')
                st.caption('Both totals are model estimates under identical assumptions, not measured causal savings.')
            else:
                st.warning('Recorded pit lap is outside model age support. No historical savings estimate is reported.')
        row=table[table.pit_lap.eq(chosen)].iloc[0]
        k1,k2,k3=st.columns(3)
        ties=table.loc[(table.total_seconds-bestrow.total_seconds).abs()<1e-6,'pit_lap'].astype(int).tolist()
        if len(ties)>1: st.caption(f'{len(ties)} equally best candidate laps: {ties}. No unique optimum.')
        k1.metric('Best modeled pit lap',int(bestrow.pit_lap)); k2.metric('Modeled best total',f'{bestrow.total_seconds/60:.2f} min'); k3.metric('Chosen vs best',f'+{row.loss_vs_best:.2f} s')
        st.altair_chart(alt.Chart(table).mark_line(point=True).encode(x=alt.X('pit_lap:Q',title='Pit at end of lap'),y=alt.Y('loss_vs_best:Q',title='Estimated seconds lost vs best'),tooltip=['pit_lap','total_seconds','loss_vs_best']),use_container_width=True)
        st.dataframe(table.sort_values('total_seconds').head(10).round(3),hide_index=True,use_container_width=True)
        st.download_button('Download strategy scenarios',table.to_csv(index=False),'strategy_scenarios.csv','text/csv')
        st.subheader('Final results for notebook and presentation')
        pit_text = ', '.join(map(str, ties))
        summary = (
            f'Using {model_years[:-2]} for training, {model_years[-2]} for validation, '
            f'and {model_years[-1]} for testing, {best} was selected by validation RMSE. '
            f'Its held-out test RMSE was {selected_score.RMSE:.3f} seconds, compared with '
            f'{baseline_score.RMSE:.3f} seconds for the compound mean baseline. '
            f'The RMSE reduction was {improvement:+.3f} seconds. '
            f'Test MAE was {selected_score.MAE:.3f} seconds and R² was {selected_score.R2:.3f}. '
            f'For a {race_laps}-lap {first} to {second} one-stop scenario, starting tire ages '
            f'{start_age} and {new_age}, and an assumed {loss:.1f}-second pit loss, '
            f'the optimal modeled pit lap(s) were {pit_text}, with an estimated total '
            f'of {bestrow.total_seconds/60:.2f} minutes. '
            f'Confirmed-green filter: {green_only}; typical-pace fitting: {typical_only}. '
            'These estimates depend on model assumptions and are not measured causal savings.'
        )
        st.write(summary)
        st.download_button('Download final results summary', summary, 'final_results.txt', 'text/plain')
        st.info('Assumptions: one stop, two distinct dry compounds, no safety car, traffic or position changes; fixed net pit loss. The same fixed penalty changes totals but not the best lap. First/out-lap pace is approximated using nearby supported tire ages. Tire-age bounds restrict extrapolation but do not guarantee every feature combination was observed. Baseline selection can produce ties; this is not evidence for a unique optimum.')
        st.caption('Sources: OpenF1 historical API; optional TracingInsights/FastF1 track-status CSV. See README for reproduction and limitations.')
