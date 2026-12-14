"""Chronological holdouts and a bounded one-stop scenario model."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES = ['compound','tyre_age','race_progress']
TARGET = 'lap_duration'
SEED = 34

class CompoundMean:
    def fit(self,X,y):
        self.means = pd.DataFrame({'compound':X.compound.to_numpy(),'y':np.asarray(y)}).groupby('compound').y.mean()
        self.mean=float(np.mean(y)); return self
    def predict(self,X):
        return X.compound.map(self.means).fillna(self.mean).to_numpy()

def models():
    # Include compound-specific degradation interactions via polynomial expansion.
    def encoder():
        return ColumnTransformer([('compound',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['compound']),('numeric',StandardScaler(),['tyre_age','race_progress'])])
    return {
        'Compound mean':CompoundMean(),
        'Linear ridge':make_pipeline(encoder(),Ridge(alpha=1)),
        'Quadratic ridge':make_pipeline(encoder(),PolynomialFeatures(degree=2,include_bias=False),Ridge(alpha=5)),
        'Random forest':make_pipeline(encoder(),RandomForestRegressor(n_estimators=120,min_samples_leaf=8,random_state=SEED,n_jobs=2))
    }

def metrics(y,p):
    return {'MAE':mean_absolute_error(y,p),'RMSE':np.sqrt(mean_squared_error(y,p)),'R2':r2_score(y,p) if len(y)>1 else np.nan,'N':len(y)}

def fit_evaluate(df,typical_only=False):
    df=df.copy()
    years=sorted(df.year.unique())
    if len(years)<3: raise ValueError('At least three distinct race years are needed for training, validation and test.')
    train=df[df.year.isin(years[:-2])].copy()
    val=df[df.year.eq(years[-2])].copy()
    test=df[df.year.eq(years[-1])].copy()
    # Optional sensitivity analysis, threshold learned from training outcomes only.
    threshold=float(train[TARGET].median()+3*1.4826*np.median(np.abs(train[TARGET]-train[TARGET].median())))
    if typical_only:
        train=train[train[TARGET].le(threshold)]
    if min(len(train),len(val),len(test))<10: raise ValueError('Insufficient eligible laps in one split.')
    rows=[]
    candidates=models()
    for name,model in candidates.items():
        model.fit(train[FEATURES],train[TARGET]); p=model.predict(val[FEATURES]); rows.append({'Model':name,'Split':'Validation (all eligible)',**metrics(val[TARGET],p)})
    ranking=pd.DataFrame(rows)
    best=ranking.sort_values('RMSE').iloc[0].Model
    # Refit on training + validation. Keep test completely separate from selection.
    dev=pd.concat([train,val[val[TARGET].le(threshold)] if typical_only else val],ignore_index=True)
    final=models()
    predictions=[]
    for name,model in final.items():
        model.fit(dev[FEATURES],dev[TARGET]); p=model.predict(test[FEATURES])
        rows.append({'Model':name,'Split':'Test (all eligible)',**metrics(test[TARGET],p)})
        typical=test[TARGET].le(threshold).to_numpy()
        if typical.sum()>1: rows.append({'Model':name,'Split':'Test (typical pace subset)',**metrics(test.loc[typical,TARGET],p[typical])})
        pred=test[['year','driver_number','lap_number','compound','tyre_age',TARGET]].copy(); pred['prediction']=p;pred['Model']=name;predictions.append(pred)
    return pd.DataFrame(rows),pd.concat(predictions,ignore_index=True),best,final[best],dev,test,threshold

def strategy_table(model,dev,race_laps,first,second,pit_loss,first_age=0,second_age=0):
    if first==second: raise ValueError('Choose two different compounds for this dry one-stop scenario.')
    support=dev.groupby('compound').tyre_age.agg(['min','max'])
    if first not in support.index or second not in support.index: return pd.DataFrame(columns=['pit_lap','total_seconds'])
    records=[]
    for pit in range(2,race_laps-1):
        ages=np.r_[np.arange(1,pit+1)+first_age,np.arange(1,race_laps-pit+1)+second_age]
        # Allow a lap-one proxy if the first available age is 2 (out-laps removed).
        if (ages[:pit].min()<support.loc[first,'min']-1 or ages[:pit].max()>support.loc[first,'max'] or ages[pit:].min()<support.loc[second,'min']-1 or ages[pit:].max()>support.loc[second,'max']): continue
        ages[:pit]=np.maximum(ages[:pit],support.loc[first,'min'])
        ages[pit:]=np.maximum(ages[pit:],support.loc[second,'min'])
        X=pd.DataFrame({'compound':[first]*pit+[second]*(race_laps-pit),'tyre_age':ages,'race_progress':np.arange(1,race_laps+1)/race_laps})
        # Opening lap is excluded from training. Use lap 2 pace as a common opening-lap proxy.
        X.loc[0,'race_progress']=2/race_laps
        pace=model.predict(X)
        if not np.isfinite(pace).all() or (pace<=0).any(): continue
        records.append({'pit_lap':pit,'total_seconds':float(pace.sum()+pit_loss)})
    result=pd.DataFrame(records,columns=['pit_lap','total_seconds'])
    if not result.empty: result['loss_vs_best']=result.total_seconds-result.total_seconds.min()
    return result
